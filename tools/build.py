"""Build a wheel, source archive, portable launcher and checksums offline."""

import argparse
import base64
from email.parser import BytesParser
import gzip
import hashlib
from importlib.metadata import PackageNotFoundError, version
import io
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).absolute().parents[1]


def read_sources(root):
    """Read the files listed in MANIFEST.in without following symbolic links."""
    source = root / "release"
    if (root / "MANIFEST.in").is_file() or not (source / "MANIFEST.in").is_file():
        source = root
    overrides = {"MANIFEST.in", "pyproject.toml",
                 "tools/launcher.py.in", "tests/test_distribution.py"}

    def read(name):
        path = source if name in overrides else root
        for part in name.split("/"):
            path /= part
            if path.is_symlink():
                raise ValueError(f"symlink in release path {name}")
        if not path.is_file():
            raise ValueError(f"missing or non-regular release file {name}")
        return path.read_bytes()

    if root.is_symlink() or source.is_symlink():
        raise ValueError("expected a real source directory")
    manifest = read("MANIFEST.in")
    files = {}
    reserved = {"pkg-info"}
    for line in manifest.decode("utf-8").splitlines():
        match = re.fullmatch(r"include ([.\w-]+(?:/[.\w-]+)*)", line, re.ASCII)
        if not match or {".", ".."}.intersection(match[1].split("/")):
            raise ValueError(f"expected one literal relative path in {line!r}")
        name = match[1]
        if name.lower() in reserved:
            raise ValueError(f"duplicate or reserved release path {name}")
        reserved.add(name.lower())
        files[name] = manifest if name == "MANIFEST.in" else read(name)
    if "MANIFEST.in" not in files:
        raise ValueError("include MANIFEST.in in the release")
    return files


def build_wheel(files):
    """Run setuptools in a temporary copy of the source tree."""
    try:
        ready = int(version("setuptools").split(".")[0]) >= 77
    except PackageNotFoundError:
        ready = False
    if not ready:
        raise ValueError("building a release requires setuptools >= 77")

    with TemporaryDirectory() as work:
        stage = Path(work)
        for name, data in files.items():
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

        result = subprocess.run(
            [sys.executable, "-B", "-c",
             "from setuptools.build_meta import build_wheel\nbuild_wheel('dist')"],
            cwd=stage, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env={**os.environ, "SOURCE_DATE_EPOCH": "315532800", "PYTHONHASHSEED": "0"},
        )
        if result.returncode:
            raise ValueError(result.stdout)
        (path,) = (stage / "dist").glob("*.whl")
        filename = path.name
        with ZipFile(path) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
            if len(members) != len(archive.infolist()):
                raise ValueError("duplicate wheel entry")

    return normalize_wheel(filename, members, files)


def normalize_wheel(filename, members, files):
    """Validate the built files, then normalize timestamps and permissions."""
    suffix = "-py3-none-any.whl"
    if not filename.startswith("bb_certsat-") or not filename.endswith(suffix):
        raise ValueError(f"unexpected wheel name {filename}")
    stem = filename.removesuffix(suffix)
    info = f"{stem}.dist-info/"
    metadata = {"METADATA", "WHEEL", "entry_points.txt", "top_level.txt", "RECORD", "licenses/LICENSE"}
    package = {k: v for k, v in files.items() if k.startswith("bbsolver/")}
    if set(members) != set(package) | {info + name for name in metadata}:
        raise ValueError("wheel contents differ from MANIFEST.in")
    headers = BytesParser().parsebytes(members[info + "METADATA"], headersonly=True)
    if headers["License-Expression"] != "MIT" or headers.get_all("License-File") != ["LICENSE"]:
        raise ValueError("incorrect wheel license metadata")
    if members[info + "licenses/LICENSE"] != files["LICENSE"]:
        raise ValueError("wheel license differs from LICENSE")
    for name, data in package.items():
        if members[name] != data:
            raise ValueError(f"wheel changed {name}")

    # RECORD hashes the contents of each file. Preserve those bytes when
    # rewriting ZIP headers so every recorded digest stays valid.
    buf = io.BytesIO()
    with ZipFile(buf, "w") as archive:
        for name in sorted(members, key=lambda n: (n.startswith(info), n)):
            item = ZipInfo(name)
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, members[name], compress_type=ZIP_DEFLATED, compresslevel=9)
    return stem, buf.getvalue(), members[info + "METADATA"]


def source_archive(stem, files, metadata):
    """Create a reproducible source distribution from the same snapshot."""
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=9, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as archive:
            directories = {p for name in files for p in PurePosixPath(name).parents}
            for directory in sorted(directories, key=str):
                entry = tarfile.TarInfo(str(PurePosixPath(stem) / directory))
                entry.type = tarfile.DIRTYPE
                entry.mode = 0o755
                archive.addfile(entry)
            for name, data in sorted({**files, "PKG-INFO": metadata}.items()):
                entry = tarfile.TarInfo(f"{stem}/{name}")
                entry.mode = 0o644
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
    return buf.getvalue()


def launcher(template, wheel, license_text):
    encoded = base64.b64encode(wheel).decode("ascii")
    lines = "\n".join(f'    "{encoded[i:i+96]}"' for i in range(0, len(encoded), 96))
    return (
        template.replace(b"@LICENSE@", license_text)
        .replace(b"@SHA256@", hashlib.sha256(wheel).hexdigest().encode())
        .replace(b"@PAYLOAD@", lines.encode("ascii"))
    )


def build(root, output):
    files = read_sources(root)
    stem, wheel, metadata = build_wheel(files)
    artifacts = {
        f"{stem}-py3-none-any.whl": wheel,
        f"{stem}.tar.gz": source_archive(stem, files, metadata),
        "bbsolver_standalone.py": launcher(files["tools/launcher.py.in"], wheel, files["LICENSE"]),
    }
    artifacts["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in sorted(artifacts.items())
    ).encode("ascii")

    write_artifacts(output, artifacts)
    return artifacts["SHA256SUMS"].decode("ascii")


def write_artifacts(output, artifacts):
    """Replace only the expected outputs in a dedicated release directory."""
    if output.is_symlink():
        raise ValueError("expected a real output directory")
    output.mkdir(parents=True, exist_ok=True)
    for path in output.iterdir():
        if path.is_symlink() or not path.is_file() or path.name not in artifacts:
            raise ValueError(f"unexpected output entry {path.name}. Use a fresh directory")
    # Stage on the same filesystem for atomic replacement. Write SHA256SUMS
    # last so a reader can detect files from different builds.
    with TemporaryDirectory(dir=output) as tmp:
        for name, data in artifacts.items():
            (Path(tmp) / name).write_bytes(data)
        for name in artifacts:
            os.replace(Path(tmp) / name, output / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT.parent / "community-build",
                        help="destination directory (default ../community-build)")
    try:
        print(build(ROOT, parser.parse_args().out), end="")
    except (OSError, ValueError) as error:
        parser.error(str(error))
