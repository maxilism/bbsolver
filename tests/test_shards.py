"""Exercise the opt-in batch example in a private, disposable work directory."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "shards.py"
SAMPLE = b'1RA---\r\n------\n1RA---\n[[[1,"R","Z"],null]]\n------'


@unittest.skipUnless(SCRIPT.is_file(), "requires the source tree")
class ShardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.work = self.directory / "batch pieces"
        self.output = self.directory / "merged.jsonl"

    def invoke(self, *args, data=None, fail=False):
        proc = subprocess.run([sys.executable, "-B", SCRIPT, *map(str, args)],
                              cwd=ROOT, input=data, capture_output=True, timeout=20)
        self.assertEqual(proc.returncode, 2 if fail else 0, proc.stderr.decode())
        self.assertNotIn(b"Traceback", proc.stderr)
        return proc.stdout if not fail else proc.stderr

    def split(self, data=SAMPLE, rows=2):
        self.invoke("split", "-", self.work, "--steps", 3, "--rows", rows,
                    "--undefined", "1RZ", data=data)

    def compute(self, i, *extra):
        return self.invoke("run", self.work, i, "--backend", "python", *extra)

    def merge_fails(self):
        self.invoke("merge", self.work, self.output, fail=True)
        self.assertFalse(self.output.exists())

    def test_out_of_order_matches_batch_and_retry_preserves_backend(self):
        source = self.directory / "input.txt"
        source.write_bytes(SAMPLE)
        opts = ["--steps", "3", "--undefined", "1RZ"]
        self.invoke("split", source, self.work, "--rows", 2, *opts)
        expected = subprocess.check_output(
            [sys.executable, "-B", "-m", "bbsolver", "batch", str(source), *opts,
             "--backend", "python", "--json"], cwd=ROOT, timeout=20)
        source.unlink()
        self.assertEqual(b"".join((self.work / f"{i}.txt").read_bytes() for i in range(3)), SAMPLE)
        for i in (2, 0, 1):
            self.compute(i, "--batch-size", 1)
        retry = self.invoke("run", self.work, 0, "--backend", "jax-gpu")
        self.assertIn(b"already complete (python)", retry)
        self.invoke("merge", self.work, self.output)
        self.assertEqual(self.output.read_bytes().splitlines(), expected.splitlines())
        self.invoke("merge", self.work, self.output, fail=True)
        self.invoke("split", "-", self.work, "--steps", 1, data=b"------", fail=True)
        self.assertEqual(self.output.read_bytes().splitlines(), expected.splitlines())

    def test_input_limits_and_empty_file(self):
        for bad in (b"1RA---\n\n", b"1RA---\n\xff", b"1RA---\nwrong", b"1" * 65537):
            self.invoke("split", "-", self.work, "--steps", 1, "--rows", 1, data=bad, fail=True)
            self.assertFalse(self.work.exists())
        for options in (("--steps", -1), ("--steps", 1000001), ("--steps", 0, "--rows", 0)):
            self.invoke("split", "-", self.work, *options, data=SAMPLE, fail=True)
        self.split(b"")
        self.invoke("run", self.work, 0, fail=True)
        self.invoke("merge", self.work, self.output)
        self.assertEqual(self.output.read_bytes(), b"")

    def worker_with_hook(self, code):
        code += """
import runpy
import sys
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        return subprocess.run(
            [sys.executable, "-B", "-c", code, SCRIPT, "run", self.work, "0", "--backend", "python"],
            cwd=ROOT, capture_output=True, timeout=20)

    def test_worker_interruption_and_retry(self):
        self.split(b"1RA---\n" * 180, rows=200)
        # Stop the interpreter mid-stream without running any cleanup handlers.
        p = self.worker_with_hook("""
import os
from bbsolver import batch
original = batch._runs
def interrupt(*args, **kwargs):
    for i, pair in enumerate(original(*args, **kwargs)):
        if i == 140:
            os._exit(27)
        yield pair
batch._runs = interrupt
""")
        self.assertEqual(p.returncode, 27)
        self.assertFalse((self.work / "done-0").exists())
        self.assertEqual(len(list(self.work.glob("*/results.jsonl"))), 1)
        self.merge_fails()
        self.compute(0)
        self.invoke("merge", self.work, self.output)
        self.assertEqual(len(self.output.read_bytes().splitlines()), 180)

    def test_another_worker_publishes_first(self):
        self.split(b"1RA---")
        # Introduce the competing result precisely at publication, without timing assumptions.
        p = self.worker_with_hook("""
from pathlib import Path
import shutil
rename = Path.rename
def race(stage, target):
    shutil.copytree(stage, target)
    return rename(stage, target)
Path.rename = race
""")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(b"already complete (python)", p.stdout)
        self.invoke("merge", self.work, self.output)

    def test_manifest_input_and_id_mismatches(self):
        self.split(b"1RA---\n------\n")
        for args in ((-1,), (1,), ("x",), (0, "--batch-size", 0)):
            self.invoke("run", self.work, *args, fail=True)
        for name in ("inputs.sha256", "manifest.json", "manifest.sha256", "0.txt"):
            path = self.work / name
            original = path.read_bytes()
            path.write_bytes(original + b"0")
            self.invoke("run", self.work, 0, fail=True)
            self.assertFalse((self.work / "done-0").exists())
            path.write_bytes(original)
        self.compute(0)
        (self.work / "0.txt").write_bytes(b"1LA---\n------\n")
        self.invoke("run", self.work, 0, fail=True)
        self.merge_fails()

    def test_missing_extra_and_conflicting_shards(self):
        self.split(b"------\n" * 4)
        self.compute(0)
        self.merge_fails()
        shutil.copytree(self.work / "done-0", self.work / "done-1")
        self.merge_fails()
        self.invoke("run", self.work, 1, fail=True)
        (self.work / "done-1").rename(self.work / "done-00")
        self.compute(1)
        self.merge_fails()

    def test_missing_duplicate_reordered_and_damaged_results(self):
        self.split(b"------\n1RA---\n")
        self.compute(0)
        path = self.work / "done-0" / "results.jsonl"
        first, second = path.read_bytes().splitlines(keepends=True)
        stamp = (self.work / "manifest.sha256").read_bytes()
        for bad in (first, first * 2, second + first, first + second * 2):
            path.write_bytes(bad)
            # Force a matching digest so the count and position checks are exercised.
            digest = sha256(stamp + b"0\n" + bad).hexdigest()
            path.with_name("result.sha256").write_bytes((digest + "\n").encode())
            self.merge_fails()
        path.write_bytes(first + second)
        self.invoke("run", self.work, 0, fail=True)
        self.merge_fails()

    def test_other_version_and_whole_input_digest(self):
        self.split(b"1RA---")
        manifest = self.work / "manifest.json"
        spec = json.loads(manifest.read_bytes())
        for update in ({"version": "other"}, {"input_sha256": "0" * 64}):
            manifest.write_text(json.dumps(spec | update), encoding="utf-8")
            digest = sha256(manifest.read_bytes() + (self.work / "inputs.sha256").read_bytes())
            (self.work / "manifest.sha256").write_bytes((digest.hexdigest() + "\n").encode())
            if "version" in update:
                self.invoke("run", self.work, 0, fail=True)
            else:
                self.compute(0)
                self.merge_fails()
