# Optional native engines

You can try the reference interpreter without a compiler.

```sh
python3 -m bbsolver run 1RB---_1LZ--- --steps 2 --no-fast
```

You should see a halt after two steps with two ones. The
[Python API](machines.md) uses the standard library by default,
so importing `bbsolver` never invokes a compiler. When you request a
native engine, the solver builds it from the
[packaged sources](../bbsolver/csrc).

## Run in C

With a C11 compiler, try the same machine and a small batch. On first
use the solver builds the selected engine and caches it locally.

```sh
python3 -m bbsolver run 1RB---_1LZ--- --steps 2 --fast --json
python3 -m bbsolver batch examples/batch.txt --steps 6 --backend c --json
```

Both commands require C and report `"backend":"c"` on each result.
To compare with Python, replace `--fast` with `--no-fast` or
`--backend c` with `--backend python`.

## Check this computer

```sh
python3 -m bbsolver doctor
python3 -m bbsolver doctor --probe --json
```

The first command reports the host, the CPUs visible to the process
and any compilers found. The second builds and runs small examples,
reporting each engine's result in `native.probes`. The decision probe
also tests the finite automata prover and replays the resulting claims.

An explicit probe can initialize devices if JAX is installed. See
[batch simulation](batch.md) for optional device backends.

| Task | Native requirements | Compiler-free choice |
| --- | --- | --- |
| `run --fast` | C11 and Python `ctypes` | `run --no-fast` |
| `batch --backend c` | C11 and Python `ctypes` | `batch --backend python` |
| [`batch --backend cuda`](batch.md#run-a-cuda-batch) | NVIDIA GPU, driver, CUDA toolkit and C++17 | `batch --backend python` |
| `accel --native` | C11 with 128-bit integers | `accel --python` |
| `check-cert --checker c` or `both` | C11 | `check-cert --checker py` |
| `decide` | C11, optional OpenMP | Replay existing claims with the Python checker |
| `deep`, `selftest` | C tools including the accelerated engine | Use individual Python methods |
| Sweep search and replay | C++17 | Requires C++ |
| Packed search and replay | C++17 with 128-bit integers and `-ftrapv` | Requires C++ |

If a native build is unavailable, the CLI can select Python for `run`,
`batch` and `accel`. In automatic mode, `check-cert` uses both checkers
when the C checker builds and Python alone otherwise. An explicit
request for a missing engine raises an error. Once a checker rejects
evidence, the solver preserves that rejection. See
[decisions and replay](deciders.md) for the meaning of each verdict.

## Select a toolchain

Use GCC or Clang with the GNU-style command-line interface, a linker
and the standard development headers. For C++ you also need the matching
driver and standard library. Choose a compiler targeting this computer
and check that Python and the shared libraries target the same architecture.

| Host | Build configuration |
| --- | --- |
| Linux, including x86-64 and AArch64 targets | `-shared -fPIC` for `.so` libraries |
| macOS, Intel or Apple silicon | `-dynamiclib -fPIC` for `.dylib` libraries |
| Windows | MinGW-w64 with runtime DLLs on `PATH`, `-shared` and explicit exports for `.dll` libraries, `.exe` for executables |

On Windows the build driver needs a GNU-style compiler interface.
MSVC `cl.exe` is unsupported.

The native probes passed on Linux x86-64 with GCC and G++ versions 13
and 15, including checks of the serial fallback. Run the probe on your
own host, especially for Clang and other platforms where these builds
remain unverified.

The build uses no CPU-specific tuning flags. If your compiler lacks
the `__int128` extension required by the accelerated and packed methods,
as some 32-bit targets do, you can still build the other engines.

| Environment variable | Setting |
| --- | --- |
| `BBSOLVER_NATIVE` | Set to `0` to disable the C, C++ and CUDA engines, including cached binaries. |
| `BBSOLVER_NVCC` | CUDA compiler executable name or path. Defaults to `nvcc`. |
| `BBSOLVER_CC` | One executable name or path. The default search order is `gcc`, `cc`, `clang`. |
| `BBSOLVER_CXX` | One executable name or path. The default search order is `g++`, `c++`, `clang++`. |
| `BBSOLVER_OPENMP` | Set to `0` to force serial prover builds. |
| `BBSOLVER_CACHE` | A private directory where the current user can write and execute files. |

On a Unix shell with Clang installed, you can test a serial build like this.

```sh
BBSOLVER_CC=clang BBSOLVER_CXX=clang++ BBSOLVER_OPENMP=0 python3 -m bbsolver doctor --probe
```

In PowerShell, use `$env:BBSOLVER_NATIVE = "0"` to disable native builds
in the current session. Use `python` when that is the interpreter name
in your environment.

## Cache and resource limits

The cache contains executable code, so choose a trusted local directory.
On POSIX the directory and binaries must belong to the current user
and must deny write access to the group and other users. The cache
directory itself cannot be a symlink.

| Platform | Default cache location |
| --- | --- |
| Linux | `$XDG_CACHE_HOME/bbsolver` or `~/.cache/bbsolver` |
| macOS | `~/Library/Caches/bbsolver` |
| Windows | `%LOCALAPPDATA%\bbsolver\Cache` |

The cache key covers the source and headers, flags, compiler path and
file metadata, platform and machine architecture. Parallel builds stage
files in separate directories and rename them atomically on completion.
Because Python reuses loaded libraries within a process, restart Python
after changing compilers or system libraries and select a fresh cache
if needed. Keep the compiler's runtime libraries on the loader's search
path.

* The native literal simulator uses a signed 64-bit step counter and a
  signed 32-bit transition index. Normalizing missing instructions can
  require one additional state. The dense tape grows to at most 64 MiB,
  with one byte per cell and two buffers held temporarily during growth.
  The initial tape, origin and head must fit together. For large gaps
  between written cells, try the sparse Python interpreter.
* The decision provers try OpenMP and rebuild for one thread if the
  compiler, linker or initial runtime check fails. Both `--threads`
  and `deep --jobs` default to one. Since each extra worker needs its
  own workspace, start with `decide --effort quick` on a small sample.
* `accel --mem-mib` sets a budget for the main tables. Allow extra
  memory for temporary buffers, compaction and independent replay.
  A tape limit, allocation failure or exhausted search budget leaves
  the halting question open.

The native decider and accelerated simulator use Brent's cycle detection
and the MurmurHash3 finalizer for indexing. The decider also uses
SplitMix64 to generate Zobrist keys. Candidate matches require exact
checks before they can establish a result.
