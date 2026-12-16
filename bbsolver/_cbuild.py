"""Build optional native engines on demand from the packaged sources.

Finding a compiler on PATH tells us which driver to try. To check that
the toolchain works here, the probes in docs/native.md build and run
small examples with the same flags as the Python adapters.
"""
from contextlib import contextmanager, nullcontext
import errno
from threading import Lock
from functools import lru_cache
import hashlib
from importlib.resources import files
import os
from pathlib import Path
import platform
import shutil
import stat
import struct
import subprocess
import sys
import tempfile

_PROGRAMS = frozenset({
    "nh_decide.c", "nh_certcheck.c", "nh_far.c", "hl_sim.c",
    "packed_check.cpp", "packed_scan.cpp", "sweep_check.cpp", "sweep_scan.cpp",
})
_CUDA = "batch_cuda.cu"
_CUDA_ENV = ("BBSOLVER_NVCC", "NVCC_CCBIN", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "CUDA_PATH")
_LIBRARIES = frozenset({"tmsim.c", "batch.c", "edges.c", _CUDA})
_HEADER = "checked_alloc.h"
_serial_only = set()
_cuda_pid = None


class BuildError(RuntimeError):
    """A native engine is disabled, missing, or could not be built or loaded."""


def _off(key):
    return os.environ.get(key, "").strip().lower() in {"0", "off", "false", "no"}


def _driver(key, language, defaults):
    if _off("BBSOLVER_NATIVE"):
        raise BuildError("native engines disabled by BBSOLVER_NATIVE=0")
    selected = os.environ.get(key)
    for name in (selected,) if selected else defaults:
        if os.name == "nt" and not os.path.dirname(name):
            # Search absolute PATH entries for an executable so Windows cannot
            # silently try the current directory or a .bat or .cmd script.
            exe = name if name.lower().endswith(".exe") else name + ".exe"
            candidates = (Path(d) / exe for d in os.get_exec_path() if os.path.isabs(d))
            found = next((p for p in candidates if p.is_file()), None)
        else:
            found = shutil.which(name)
        if found and (os.name != "nt" or str(found).lower().endswith(".exe")):
            # Preserve the driver name (clang++ can be a symlink to clang).
            return os.path.abspath(found)
    if selected:
        raise BuildError(f"{key}={selected!r} must name one executable, without arguments")
    raise BuildError(f"no {language} compiler found. Set {key} to one of {', '.join(defaults)}")


def compiler():
    return _driver("BBSOLVER_CC", "C11", ("gcc", "cc", "clang"))


def cpp_compiler():
    return _driver("BBSOLVER_CXX", "C++17", ("g++", "c++", "clang++"))


def cuda_compiler():
    return _driver("BBSOLVER_NVCC", "CUDA", ("nvcc",))


def _find(driver):
    try:
        return driver()
    except BuildError:
        return None


def have_compiler():
    """Check for a C compiler without running it."""
    return _find(compiler) is not None


def have_cpp_compiler():
    """Check for a C++ compiler without running it."""
    return _find(cpp_compiler) is not None


def _default_cache():
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "bbsolver"
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        return (Path(local) if local else Path.home() / "AppData" / "Local") / "bbsolver" / "Cache"
    xdg = os.environ.get("XDG_CACHE_HOME", "")
    return (Path(xdg) if os.path.isabs(xdg) else Path.home() / ".cache") / "bbsolver"


def _check_owner(path, info):
    if os.name == "posix" and (info.st_uid != os.geteuid() or info.st_mode & 0o022):
        raise BuildError(f"unsafe native cache permissions on {path}. Set BBSOLVER_CACHE to a private directory")


def cache_dir():
    """Create or verify a private cache, failing if it cannot be used."""
    try:
        override = os.environ.get("BBSOLVER_CACHE")
        path = (Path(override).expanduser() if override else _default_cache()).absolute()
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = path.lstat()
    except (OSError, RuntimeError) as exc:
        raise BuildError(f"cannot create native cache ({exc}). Set BBSOLVER_CACHE to a private directory") from exc
    if not stat.S_ISDIR(info.st_mode):
        raise BuildError("BBSOLVER_CACHE must be a directory and cannot be a symlink")
    _check_owner(path, info)
    return path


def source_text(name):
    """Read a packaged source by name, including from an installed wheel or archive."""
    if name not in _PROGRAMS and name not in _LIBRARIES and name != _HEADER:
        raise BuildError(f"unknown native source {name!r}")
    try:
        return files("bbsolver.csrc").joinpath(name).read_text(encoding="utf-8")
    except (ImportError, OSError) as exc:
        raise BuildError(f"cannot read packaged source {name} ({exc})") from exc


def _target(shared, system):
    if system == "win32":
        return (".dll", ["-shared"]) if shared else (".exe", [])
    if not shared:
        return "", []
    if system == "darwin":
        return ".dylib", ["-dynamiclib", "-fPIC"]
    return ".so", ["-shared", "-fPIC"]


def _existing(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode):
        raise BuildError(f"expected a regular file in the native cache at {path}")
    _check_owner(path, info)
    return info.st_size > 0 and os.access(path, os.X_OK)


def _invoke(argv, *, input="", timeout=60):
    try:
        proc = subprocess.run(argv, input=input, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BuildError(f"cannot run {argv[0]} ({exc})") from exc
    if proc.returncode:
        detail = (proc.stderr or proc.stdout or "check the toolchain and runtime libraries").strip()
        raise BuildError(f"{argv[0]} exited with status {proc.returncode}. {detail[:800]}")
    return proc.stdout


_locks = {}


@contextmanager
def _disk_lock(out):
    """Share one cold build across workers when the filesystem supports flock."""
    try:
        import fcntl
    except ImportError:
        yield
        return
    # Leave the lock file in place. Unlinking it could split waiters across
    # two inodes. Closing the descriptor releases the lock, even on failure.
    with out.with_name(f".{out.name}.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
        except OSError as exc:
            if exc.errno not in (errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP):
                raise
        yield


def _compile(cc, sources, flags, out, use_omp):
    # A private build directory keeps concurrent callers apart. Put it
    # beside the target so the final rename stays on one filesystem.
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".build-") as tmp:
        name = next(iter(sources))
        for filename, data in sources.items():
            (Path(tmp) / filename).write_bytes(data)
        staged = Path(tmp) / out.name
        _invoke([cc, *flags, "-o", str(staged), str(Path(tmp) / name)])
        if not staged.is_file() or not staged.stat().st_size:
            raise BuildError(f"{cc} produced no output for {name}")
        staged.chmod(0o700)
        if os.name == "posix" and not os.access(staged, os.X_OK):
            raise BuildError("the cache forbids execution. Set BBSOLVER_CACHE to an executable location")
        if use_omp:
            # A successful link does not guarantee a working OpenMP runtime.
            args = ["-T", "2", "-g", "", "-w", ""] if name == "nh_decide.c" else ["-n", "1"]
            _invoke([str(staged), "-t", "1", *args], input="1RZ1RZ A\n", timeout=10)
        if not _existing(out):
            try:
                os.replace(staged, out)
            except PermissionError:
                # Another process may have loaded the file and locked it on Windows.
                if not _existing(out):
                    raise


def build(name, *, shared=False, openmp=False, opt="-O2", std=None, extra=()):
    """Return (binary path, OpenMP enabled), compiling only on a cache miss."""
    if (shared and name not in _LIBRARIES) or (not shared and name not in _PROGRAMS):
        raise BuildError(f"unknown native target {name!r} (shared={shared})")
    cuda = name == _CUDA
    cpp = name.endswith(".cpp") or cuda
    suffix, link = _target(shared, sys.platform)
    if cuda:
        cc = cuda_compiler()
        link = ["--shared", "--cudart=static"]
        if os.name != "nt":
            link.append("-Xcompiler=-fPIC")
    else:
        cc = cpp_compiler() if cpp else compiler()
    sources = {name: source_text(name).encode()}
    if b'#include "checked_alloc.h"' in sources[name]:
        sources[_HEADER] = source_text(_HEADER).encode()
    std = std or ("c++17" if cpp else "c11")
    base_flags = [opt, f"-std={std}", *link, *extra]
    cache = cache_dir()
    try:
        meta = os.stat(cc)
        identity = (cc, meta.st_size, meta.st_mtime_ns, sys.platform, platform.machine(),
                    struct.calcsize("P"), sys.byteorder, os.environ.get("SDKROOT"),
                    os.environ.get("MACOSX_DEPLOYMENT_TARGET"))
        if cuda:
            identity += tuple(os.environ.get(k) for k in (*_CUDA_ENV, "PATH"))
        recipe = hashlib.sha256(repr(identity).encode())
        for filename, data in sources.items():
            recipe.update(filename.encode() + b"\0" + data + b"\0")
        may_thread = openmp and name in {"nh_decide.c", "nh_far.c"} and not _off("BBSOLVER_OPENMP")
        for use_omp in ((True, False) if may_thread else (False,)):
            flags = base_flags + (["-fopenmp", "-DBBSOLVER_REQUIRE_OPENMP=1"] if use_omp else [])
            digest = recipe.copy()
            digest.update(repr(flags).encode())
            out = cache / f"{Path(name).stem}-{digest.hexdigest()[:32]}{suffix}"
            if _existing(out):
                return out, use_omp
            if use_omp and out in _serial_only:
                continue
            with _locks.setdefault((os.getpid(), out, openmp), Lock()), _disk_lock(out):
                if _existing(out):
                    return out, use_omp
                if use_omp and out in _serial_only:
                    continue
                try:
                    _compile(cc, sources, flags, out, use_omp)
                    return out, use_omp
                except BuildError as exc:
                    if not use_omp:
                        raise BuildError(f"cannot build {name}. {exc}") from exc
                    _serial_only.add(out)
    except OSError as exc:
        raise BuildError(f"cannot build {name} in {cache} ({exc}). Check BBSOLVER_CACHE") from exc


@lru_cache(maxsize=8)
def _cdll(name, settings):
    path, _ = build(name, shared=True, opt="-O3" if name in ("tmsim.c", _CUDA) else "-O2")
    driver = cuda_compiler() if name == _CUDA else compiler()
    # Windows restricts the default DLL search. Include the trusted compiler's
    # runtime directory only while resolving a newly built library.
    try:
        import ctypes
        directory = os.add_dll_directory(str(Path(driver).parent)) if os.name == "nt" else nullcontext()
        with directory:
            return ctypes.CDLL(str(path))
    except (ImportError, OSError, AttributeError) as exc:
        raise BuildError(f"cannot load {path.name} with ctypes ({exc})") from exc


def load_library(name):
    """Reuse a loaded library while the compiler and cache settings stay the same."""
    if name == _CUDA:
        return load_cuda()
    # A fresh process checks the source and driver metadata on first use.
    keys = ("BBSOLVER_NATIVE", "BBSOLVER_CC", "BBSOLVER_CACHE", "PATH",
            "XDG_CACHE_HOME", "LOCALAPPDATA", "HOME", "SDKROOT", "MACOSX_DEPLOYMENT_TARGET")
    return _cdll(name, tuple(os.environ.get(k) for k in keys))


def load_cuda():
    """Load the optional CUDA library lazily and keep its workspace in this process."""
    global _cuda_pid
    if _off("BBSOLVER_NATIVE"):
        raise BuildError("native engines disabled by BBSOLVER_NATIVE=0")
    # Guard before entering any cache or native lock. A fork may have
    # copied the process while another thread was initializing CUDA.
    pid = os.getpid()
    if _cuda_pid is not None and _cuda_pid != pid:
        raise BuildError("CUDA cannot be reused after fork. Start a fresh process with spawn")
    _cuda_pid = pid
    keys = (*_CUDA_ENV, "BBSOLVER_CACHE", "PATH", "XDG_CACHE_HOME", "LOCALAPPDATA", "HOME")
    return _cdll(_CUDA, tuple(os.environ.get(k) for k in keys))


def _probe(method):
    """Exercise the same sources and flags as the Python adapters."""
    pair = "1RZ1RZ A\n"
    claim = "V\t1RZ1RZ\tA\tHALT\t1\t1"
    if method == "run":
        from . import _csim
        sample = _csim.simulate_fast([[(1, 1, -1), (1, 1, -1)]], 1)
        if sample != dict(status="HALT", steps=1, state="Z", head=1, ones=1, nonblank=1):
            raise BuildError("literal simulator failed a one-step run")
        return "ok"
    if method == "batch":
        from . import Machine, RunResult, _batch_c
        sample = _batch_c.run_batch([Machine("1RZ---")], 1)
        if sample != [RunResult("HALT", 1, "Z", -1, 1, 1, 1, "explicit")]:
            raise BuildError("native batch failed a one-step run")
        return "ok"
    if method == "decide":
        decider, omp = build("nh_decide.c", openmp=True)
        far, far_omp = build("nh_far.c", openmp=True)
        checker, _ = build("nh_certcheck.c")
        verdict = _invoke([str(decider), "-t", "1", "-T", "2", "-g", "", "-w", "", "-c"],
                          input=pair, timeout=10)
        reduction = _invoke([str(far), "-t", "1", "-n", "1"], input="0RA0RA A\n", timeout=10)
        checked = _invoke([str(checker)], input=verdict + reduction, timeout=10).splitlines()
        if (len(checked) != 2 or checked[0] != "OK" + claim[1:]
                or not checked[1].startswith("OK\t0RA0RA\tA\tNH_FAR\t")):
            raise BuildError("unexpected decision or certificate replay")
        if omp == far_omp:
            return "ok (OpenMP)" if omp else "ok (serial)"
        return "ok (OpenMP on " + ("nh_decide" if omp else "nh_far") + " only)"
    if method == "accel":
        sim, _ = build("hl_sim.c")
        result = _invoke([str(sim), "-m", "16", "-T", "2", "1RZ1RZ", "A"], timeout=10)
        if not result.startswith(claim + "\n"):
            raise BuildError("accelerated simulator failed a one-step run")
        return "ok"
    extra = ("-ftrapv",) if method == "packed" else ()
    scan, check = [build(f"{method}_{role}.cpp", opt="-O3", extra=extra)[0]
                   for role in ("scan", "check")]
    if method == "sweep":
        for exe in (scan, check):
            result = _invoke([str(exe)], input="1RZ1RZ A stop 2 1\n", timeout=10)
            if result.strip() != "1 explicit A0 1 1 1":
                raise BuildError("unexpected sweep result")
    else:
        result = _invoke([str(scan), "2", "1"], input=pair, timeout=10)
        verified = _invoke([str(check)], input="1RZ1RZ A 1RZ explicit 1 1 1 1\n", timeout=10)
        if not result.startswith("explicit 1 1 1 1 ") or verified.strip() != "ACCEPT":
            raise BuildError("unexpected packed result")
    return "ok"


def native_info(probe=False):
    """Report the local toolchain and, if requested, build and run each probe."""
    info = dict(platform=sys.platform, machine=platform.machine(), bits=8 * struct.calcsize("P"),
                cc=_find(compiler), cxx=_find(cpp_compiler), disabled=_off("BBSOLVER_NATIVE"), probes={})
    if probe:
        for method in ("run", "batch", "decide", "accel", "sweep", "packed"):
            try:
                info["probes"][method] = _probe(method)
            except (BuildError, OSError, ImportError, ValueError, MemoryError) as exc:
                info["probes"][method] = f"unavailable ({exc})"
    return info
