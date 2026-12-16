"""Check offline builds, installation metadata and the portable launcher."""

import base64
import csv
from email.parser import BytesParser
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path, PurePosixPath
import runpy
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "MANIFEST.in").is_file()
if SOURCE:
    builder = runpy.run_path(str(ROOT / "tools" / "build.py"))


@unittest.skipUnless(SOURCE, "requires the source tree")
class ManifestTests(unittest.TestCase):
    def test_literal_filenames_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "MANIFEST.in"
            for line in ("include ../x", "include *.py", "include a//b", "include MANIFEST.in"):
                with self.subTest(line=line):
                    manifest.write_text(f"include MANIFEST.in\n{line}\n", encoding="ascii")
                    with self.assertRaises(ValueError):
                        builder["read_sources"](root)

    def test_foreign_output_left_intact(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "SHA256SUMS").write_bytes(b"original")
            (root / "extra.txt").write_bytes(b"keep me")
            with self.assertRaises(ValueError):
                builder["write_artifacts"](root, {"SHA256SUMS": b"replacement"})
            self.assertEqual((root / "SHA256SUMS").read_bytes(), b"original")
            self.assertEqual((root / "extra.txt").read_bytes(), b"keep me")

    def test_unlisted_file_excluded_and_missing_file_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "extra.py").touch()
            manifest = root / "MANIFEST.in"
            manifest.write_bytes(b"include MANIFEST.in\r\n")
            self.assertEqual(set(builder["read_sources"](root)), {"MANIFEST.in"})
            manifest.write_bytes(b"include MANIFEST.in\ninclude missing.py\n")
            with self.assertRaises(ValueError):
                builder["read_sources"](root)


@unittest.skipUnless(SOURCE, "requires the source tree")
class DistributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            if int(version("setuptools").split(".")[0]) < 77:
                raise unittest.SkipTest("requires setuptools >= 77")
        except PackageNotFoundError:
            raise unittest.SkipTest("requires setuptools >= 77") from None

        work = TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.work = Path(work.name)
        cls.output = cls.work / "dist"
        cls.source = builder["read_sources"](ROOT)
        builder["build"](ROOT, cls.output)
        (cls.wheel,) = cls.output.glob("*.whl")
        cls.stem = cls.wheel.name.removesuffix("-py3-none-any.whl")
        cls.script = cls.output / "bbsolver_standalone.py"
        cls.sdist = cls.output / f"{cls.stem}.tar.gz"
        cls.sums = cls.output / "SHA256SUMS"

    def test_wheel_files_metadata_and_record(self):
        info = self.stem + ".dist-info/"
        with ZipFile(self.wheel) as z:
            files = {name: z.read(name) for name in z.namelist()}
            self.assertEqual(len(files), len(z.infolist()))
        self.assertEqual({n: d for n, d in files.items() if n.startswith("bbsolver/")},
                         {n: d for n, d in self.source.items() if n.startswith("bbsolver/")})
        self.assertIn("bbsolver/_batch_cuda.py", files.keys())
        self.assertIn("bbsolver/csrc/batch_cuda.cu", files.keys())
        metadata = BytesParser().parsebytes(files[info + "METADATA"])
        self.assertEqual(metadata["Name"], "bb-certsat")
        self.assertEqual(self.stem, "bb_certsat-" + metadata["Version"])
        self.assertEqual(metadata["License-Expression"], "MIT")
        self.assertEqual(metadata.get_all("License-File"), ["LICENSE"])
        self.assertEqual(files[info + "licenses/LICENSE"], self.source["LICENSE"])
        self.assertEqual(metadata["Requires-Python"], ">=3.10")
        self.assertEqual(metadata.get_all("Provides-Extra"), ["jax"])
        self.assertEqual(metadata.get_all("Requires-Dist"), ['jax>=0.4.35; extra == "jax"'])
        self.assertIn(b"bbsolver = bbsolver.cli:main", files[info + "entry_points.txt"])
        record = info + "RECORD"
        rows = list(csv.reader(files[record].decode("utf-8").splitlines()))
        self.assertCountEqual([row[0] for row in rows], files.keys())
        for name, digest, size in rows:
            if name == record:
                self.assertEqual((digest, size), ("", ""))
            else:
                sha = hashlib.sha256(files[name]).digest()
                expected = base64.urlsafe_b64encode(sha).decode("ascii").rstrip("=")
                self.assertEqual(digest, "sha256=" + expected)
                self.assertEqual(int(size), len(files[name]))

    def test_archive_rebuild_and_checksums(self):
        expected = {path.name: path.read_bytes() for path in (self.script, self.wheel, self.sdist)}
        self.assertEqual(self.sums.read_bytes(), "".join(
            f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(expected.items())
        ).encode("ascii"))
        with ZipFile(self.wheel) as z:
            metadata = z.read(self.stem + ".dist-info/METADATA")
        originals = {**self.source, "PKG-INFO": metadata}
        root = self.work / "source copy"
        with tarfile.open(self.sdist) as tar:
            names = [f"{self.stem}/{n}" for n in originals]
            directories = {str(p) for n in names for p in PurePosixPath(n).parents} - {"."}
            self.assertCountEqual(tar.getnames(), [*names, *directories])
            for directory in directories:
                entry = tar.getmember(directory)
                self.assertTrue(entry.isdir())
                self.assertEqual(entry.mode, 0o755)
            for name, expected_data in originals.items():
                entry = tar.getmember(f"{self.stem}/{name}")
                self.assertTrue(entry.isfile())
                self.assertEqual(entry.mode, 0o644)
                with tar.extractfile(entry) as f:
                    data = f.read()
                self.assertEqual(data, expected_data, name)
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(data)
        (root / "bbsolver" / "unlisted.py").touch()
        rebuilt = self.work / "rebuilt"
        result = subprocess.run(
            [sys.executable, "-B", "tools/build.py", "--out", str(rebuilt)],
            cwd=root, text=True, capture_output=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual({p.name: p.read_bytes() for p in rebuilt.iterdir()},
                         {**expected, "SHA256SUMS": self.sums.read_bytes()})

    def invoke(self, *args, script=None):
        return subprocess.run(
            [sys.executable, "-ISB", str(script or self.script), *args],
            cwd=self.work, text=True, capture_output=True, timeout=30,
            env={**os.environ, "BBSOLVER_NATIVE": "0"},
        )

    def test_offline_launcher_help_and_formats(self):
        topic = ("packed", "check")
        direct = self.invoke(*topic, "--help")
        guided = self.invoke("help", *topic)
        self.assertEqual(direct.returncode, 0, direct.stderr)
        self.assertEqual(guided.returncode, 0, guided.stderr)
        self.assertEqual(direct.stdout, guided.stdout)
        self.assertIn("bbsolver packed check", direct.stdout)
        self.assertIn("--certificate", direct.stdout)
        command = ("run", "1RB---_1LZ---", "--steps", "2")
        readable = self.invoke(*command, "--human")
        self.assertEqual(readable.returncode, 0, readable.stderr)
        self.assertIn("HALT", readable.stdout)
        record = self.invoke(*command, "--json")
        self.assertEqual(record.returncode, 0, record.stderr)
        self.assertEqual(json.loads(record.stdout)["steps"], 2)

    def test_offline_cuda_fallback(self):
        data = self.work / "tables.txt"
        data.write_text("1RB1LB_1LA1RZ\n", encoding="ascii")
        result = self.invoke("batch", str(data), "--steps", "6", "--backend", "cuda-auto", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(result.stdout)
        self.assertEqual((row["backend"], row["status"], row["steps"], row["ones"]),
                         ("python", "HALT", 6, 4))

    def test_offline_launcher_and_corruption(self):
        launcher = runpy.run_path(str(self.script))
        self.assertIn(self.source["LICENSE"], self.script.read_bytes().split(b"import base64", 1)[0])
        self.assertEqual(base64.b64decode(launcher["WHEEL"], validate=True), self.wheel.read_bytes())
        version = self.invoke("--version")
        self.assertEqual(version.returncode, 0, version.stderr)
        self.assertEqual(version.stdout.strip(), "bbsolver " + self.stem.removeprefix("bb_certsat-"))
        result = self.invoke("run", "1RB---_1LZ---", "--steps", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["status"], "HALT")
        damaged = self.work / "damaged.py"
        digest = hashlib.sha256(self.wheel.read_bytes()).hexdigest().encode("ascii")
        damaged.write_bytes(self.script.read_bytes().replace(digest, b"0" * 64, 1))
        result = self.invoke("--version", script=damaged)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("checksum mismatch", result.stderr)
