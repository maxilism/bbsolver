"""Exercise plug-in discovery and the separation between proposal and replay workers."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bbsolver import block_trace, proposers, trace_cli

TABLE = "1RZ---"
NAME = "test_one_step"
PLUGIN = r'''
import os
from pathlib import Path

Path(os.environ["IMPORT_LOG"]).write_text(str(os.getpid()))

def propose(table, start):
    action = os.environ["TEST_ACTION"]
    if action == "miss":
        return None
    if action == "error":
        raise RuntimeError("fixture failed")
    if action == "binary":
        return b"BBTRACE1"
    if action == "unicode":
        return "\u2603"
    if action == "dict":
        return {"verdict": "HALT"}
    if action == "forged":
        from bbsolver import block_trace
        block_trace.verify = lambda *a, **k: ("9", "8")
        return f"BBTRACE1 {table} {start} 1 1 9 8\n"
    if action == "wrong":
        table = "1RZ1RZ"
    print("diagnostic from plugin")
    return f"BBTRACE1 {table} {start} 1 1 1 1\n"
'''


class ProposerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "imports.txt"
        self.path = self.root / "output.trace"
        self.install("sample", NAME)
        (self.root / "test_one_step.py").write_text(PLUGIN, encoding="utf-8")

    def install(self, package, name):
        metadata = self.root / f"{package}-1.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text(f"Name: {package}\nVersion: 1\n", encoding="utf-8")
        (metadata / "entry_points.txt").write_text(
            f"[{proposers.GROUP}]\n{name} = test_one_step:propose\n", encoding="utf-8")

    def cli(self, *args, action="success", expected=0):
        paths = [str(self.root), *filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep))]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths),
                   IMPORT_LOG=str(self.log), TEST_ACTION=action)
        p = subprocess.run([sys.executable, "-B", "-m", "bbsolver", *args], env=env,
                           capture_output=True, text=True, timeout=30)
        self.assertEqual(p.returncode, expected, (p.stderr, p.stdout))
        self.assertNotIn("Traceback", p.stderr)
        self.assertNotIn("diagnostic from plugin", p.stdout)
        return json.loads(p.stdout) if p.stdout else None

    def propose(self, name=NAME, **options):
        return self.cli("propose", name, TABLE, "--out", self.path, **options)

    def test_listing_and_normal_commands_never_import_plugins(self):
        listing = self.cli("plugins")
        self.assertIn(NAME, listing["proposers"])
        self.assertEqual(listing["group"], proposers.GROUP)
        self.cli("run", TABLE, "--steps", "1")
        self.cli("commands", "--json")
        self.assertFalse(self.log.exists())

    def test_ambiguous_unregistered_and_import_strings(self):
        self.install("duplicate", NAME)
        self.assertIn(NAME, self.cli("plugins")["duplicates"])
        for name in (NAME, "test_unlisted", "test_one_step:propose", "builtin:missing", "a.b"):
            with self.subTest(name=name):
                self.propose(name, expected=2)
        self.assertFalse(self.log.exists())
        self.assertFalse(self.path.exists())

    def test_verified_result_and_no_overwrite(self):
        result = self.propose()
        self.assertTrue(self.log.exists())
        self.assertEqual((result["verdict"], result["check"], result["args"]),
                         ("HALT", "block-trace", ["1", "1"]))
        data = self.path.read_bytes()
        self.assertEqual(result["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(block_trace.verify(data.decode("ascii"), TABLE), ("1", "1"))
        self.propose(expected=2)
        self.assertEqual(self.path.read_bytes(), data)

    def test_bad_proposals_cannot_publish(self):
        for action, verdict in (("miss", "UNKNOWN"), ("error", "ERROR"), ("dict", "REJECTED"),
                                ("wrong", "REJECTED"), ("forged", "REJECTED"),
                                ("unicode", "REJECTED"), ("binary", "REJECTED")):
            with self.subTest(action=action):
                result = self.propose(action=action, expected=3 if verdict == "UNKNOWN" else 1)
                self.assertEqual(result["verdict"], verdict)
                self.assertFalse(self.path.exists())

    def test_builtins_never_consult_entry_points_and_always_replay(self):
        for name in ("builtin:bulk", "builtin:tails"):
            with patch.object(proposers, "_entries", side_effect=AssertionError):
                self.assertEqual(proposers._resolve(name).name, name)
            path = self.root / (name.split(":")[1] + ".trace")
            table = "1RB1LB_1LA1RZ"
            found = self.cli("propose", name, table, "--out", path)
            checked = self.cli("check-trace", table, path)
            self.assertEqual(checked["args"], ["6", "4"])
            self.assertEqual(checked["sha256"], found["sha256"])
            self.assertFalse(self.log.exists())

    def test_digest_mismatch_stops_publication(self):
        args = SimpleNamespace(table=TABLE, start="A", mem_mib=128, out=self.path)
        text = f"BBTRACE1 {TABLE} A 1 1 1 1\n".encode("ascii")
        fake = dict(verdict="HALT", check="block-trace", args=["1", "1"], sha256="0"*64)
        with patch.object(proposers, "_proposal", return_value=(0, text)), \
                patch.object(trace_cli, "isolated_worker", return_value=fake):
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                proposers._attempt(args, "fingerprint", float("inf"))
        self.assertFalse(self.path.exists())
