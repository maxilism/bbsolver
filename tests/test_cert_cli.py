"""Exercise saved proofs through the public command dispatcher."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bbsolver import _cbuild
from bbsolver.cli import main

HALT = "1RB---_1LZ---"
WALK = "1RA---"
JOIN = "1RB---_1RB---"
COUNTER = "2LB1RA2RA2LB_1LC1LB3LB---_0RA---------"


class CertificateCommands(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def invoke(self, *args, expected=0, data=""):
        out, err = io.StringIO(), io.StringIO()
        with io.TextIOWrapper(io.BytesIO(data.encode())) as source, patch.object(sys, "stdin", source):
            with redirect_stdout(out), redirect_stderr(err):
                try:
                    main(list(map(str, args)))
                    code = 0
                except SystemExit as exc:
                    code = exc.code
        self.assertEqual(code, expected, (args, out.getvalue(), err.getvalue()))
        if expected == 2:
            self.assertTrue(err.getvalue().strip())
            self.assertEqual(out.getvalue(), "")
            return
        return json.loads(out.getvalue())

    def compare_replays(self, discovery, replay, verdict):
        path = self.root / (verdict + " " + discovery.split()[0] + ".cert")
        self.invoke(*discovery.split(), "--out", path)
        original = path.read_bytes()
        args = replay.split()
        positional = self.invoke(*args, path)
        named = self.invoke(*args, "--certificate", path)
        self.assertEqual(named, positional)
        self.assertEqual(named.get("verdict", named.get("status")), verdict)
        self.invoke(*args, path, "--certificate", path, expected=2)
        self.invoke(*args, "--certificate", path, "--certificate", path, expected=2)
        self.invoke(*args, expected=2)
        self.invoke(*discovery.split(), "--out", path, expected=2)
        self.assertEqual(path.read_bytes(), original)

    def test_replay_forms(self):
        cases = (
            ("reach discover 1LA--- --target -7", "reach check 1LA--- --target -7", "ARRIVED"),
            ("crossing prove 1LB1RA_0RA1LB --goal grow --begin 6 --end 12 --cut 1,2",
             "crossing check 1LB1RA_0RA1LB --goal grow", "NH_CROSSING"),
            (f"countdown discover {COUNTER} --start B", f"countdown check {COUNTER} --start B", "NONHALT"),
            (f"guard discover {HALT} A:[0]0 --delay 1", f"guard check {HALT} A:[0]0", "GUARD_EQUIVALENT"),
            (f"guard blank {JOIN} --event A:[0] --prefix 1", f"guard check-blank {JOIN} --event A:[0]",
             "BLANK_EVENTS"),
            (f"sync discover {WALK} {JOIN} --candidate-start B --states A:B --site right --count 4",
             f"sync check {WALK} {JOIN} --candidate-start B --states A:B --site right --count 4",
             "MATCHED_LANDMARKS"),
            (f"sync group {JOIN}", f"sync check-group {JOIN}", "JOINED_STARTS"),
            (f"nested discover {HALT}", f"nested check {HALT}", "HALT"),
            (f"paired discover {HALT}", f"paired check {HALT}", "EXPLICIT"),
            (f"discover-trace {HALT}", f"check-trace {HALT}", "HALT"),
        )
        for discovery, replay, verdict in cases:
            with self.subTest(replay=replay):
                self.compare_replays(discovery, replay, verdict)

    @unittest.skipUnless(_cbuild.have_cpp_compiler(), "needs a C++ compiler")
    def test_native_replay_forms(self):
        for method in ("packed", "sweep"):
            with self.subTest(method=method):
                self.compare_replays(f"{method} discover {HALT}", f"{method} check {HALT}", "HALT")

    def test_frontier_files_and_legacy_stdout(self):
        path = self.root / "outward shift.json"
        legacy = self.invoke("frontier", "detect", WALK)
        found = self.invoke("frontier", "discover", WALK, "--out", path)
        self.assertEqual(found, legacy)
        self.assertEqual(found["verdict"], "NH_FRONTIER")
        proof = path.read_bytes()
        self.assertEqual(json.loads(proof), found["certificate"])
        check = ("frontier", "check", WALK)
        self.assertEqual(self.invoke(*check, path), found)
        self.assertEqual(self.invoke("frontier", "check", "--certificate", path, WALK), found)
        self.assertEqual(self.invoke(*check, data=json.dumps(legacy)), found)
        self.assertEqual(self.invoke(*check, "--certificate", "-", data=proof.decode()), found)
        self.invoke(*check, path, "--certificate", path, expected=2)
        self.invoke(*check, "--certificate", path, "--certificate", path, expected=2)
        self.invoke("frontier", "discover", WALK, "--out", path, expected=2)
        self.assertEqual(path.read_bytes(), proof)
        path.write_text(json.dumps(dict(found["certificate"], shift=0)), encoding="ascii")
        self.assertEqual(self.invoke(*check, path, expected=1)["verdict"], "REJECTED")

    def test_frontier_saves_only_a_checked_blank_run(self):
        path = self.root / "proof.json"
        table = "1RZ---_1RB---"
        local = self.invoke("frontier", "local", table, "--state", "B", "--side", "R", "--period", "1")
        self.assertEqual(local["verdict"], "LOCAL_ONLY")
        self.assertIsNone(local["certificate"])
        legacy = self.invoke("frontier", "detect", table)
        self.assertEqual(legacy["verdict"], "UNKNOWN")
        for action in ("discover", "detect"):
            with self.subTest(action=action):
                self.assertEqual(self.invoke("frontier", action, table, "--out", path, expected=3), legacy)
                self.assertFalse(path.exists())
        self.invoke("frontier", "detect", table, "--start", "B", "--out", path)
        check = ("frontier", "check", table, "--certificate", path)
        self.assertEqual(self.invoke(*check, expected=1)["verdict"], "REJECTED")
        self.assertEqual(self.invoke(*check, "--start", "B")["verdict"], "NH_FRONTIER")
