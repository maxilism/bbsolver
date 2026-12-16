"""Verify first visits from blank and reject circular arguments for progress."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bbsolver import reach

CIRCULAR = "1RB------_2LC------_---1RD---_1RD0LD2LD"
PROGRESS = CIRCULAR[:-3] + "0LD"


def line(obj):
    return json.dumps(obj, separators=(",", ":")) + "\n"


def literal(code, target, t):
    return line(["BBREACH1", code, "A", target, "literal", t])


class ReachTests(unittest.TestCase):
    def test_safe_but_never_arrives(self):
        # D starts on 2 after three moves with a single 1 on its left.
        # Each return restores 2 and adds a 1 on the blank side. A circular
        # Pass(2) hypothesis would certify the target without any progress.
        def receipt(code):
            return ["BBREACH1", code, "A", 2, "rank", 3, 1, 1, "", 0,
                    [["", "1", 1, 0, 0]], [],
                    [["W0", "", 0, ["W0"]], ["W0", "0", 1, ["W0"]],
                     ["W0", "2", 2, ["W0"]]]]

        self.assertEqual(reach.check(CIRCULAR, line(receipt(CIRCULAR)), 2).verdict, "REJECTED")
        self.assertEqual(reach.discover(CIRCULAR, 2, max_steps=500).verdict, "UNKNOWN")
        # Writing 0 on the bounce lets Pass(2) use Pass(0) at a lower phase.
        self.assertEqual(reach.check(PROGRESS, line(receipt(PROGRESS)), 2).verdict, "ARRIVED")
        self.assertEqual(reach.discover(PROGRESS, 2, max_steps=50).steps, 8)
        self.assertEqual(reach.discover(PROGRESS, 2, max_steps=3).kind, "rank")

    def test_binary_walls_with_power_growth(self):
        for d, code in ((1, "1RA0LA"), (-1, "1LA0RA")):
            result = reach.discover(code, 128*d, max_steps=1)
            self.assertEqual((result.kind, result.head, result.behind), ("rank", 128*d, "1"*12))
            self.assertEqual(reach.check(code, result.certificate, 128*d), result)
            self.assertEqual(reach.discover(code, 128*d, max_steps=128).steps, 128)

    def test_first_arrival_precedes_the_next_instruction(self):
        for m, target, t, state, action in (
                ("------", 0, 0, "A", "undefined"),
                ("0RB---_------", 1, 1, "B", "undefined"),
                ("1LB---_1RZ---", -1, 1, "B", "halt"),
                ("0RB---_0LA---", 1, 1, "B", "live"),
                ("9RA" + "---"*9, 5, 5, "A", "live")):
            r = reach.discover(m, target, max_steps=t)
            self.assertEqual((r.kind, r.head, r.steps, r.state, r.next_kind),
                             ("literal", target, t, state, action))
            self.assertEqual(reach.check(m, r.certificate, target), r)
        for m, target, t in (("1RZ---", 1, 1), ("------", -1, 1), ("0RB---_0LA---", 1, 3)):
            self.assertEqual(reach.check(m, literal(m, target, t), target).verdict, "REJECTED")
        self.assertEqual(reach.discover("1RZ---", 1).verdict, "UNKNOWN")

    def test_wide_labels_active_symbol_nine(self):
        rows = ["---"*10]*52
        rows[25] = "9R[51]" + "---"*9
        rows[51] = "9R[51]" + "---"*8 + "0L[51]"
        table = "_".join(rows)
        for start in ("a", "[51]"):
            literal = reach.discover(table, 1, start)
            self.assertEqual((literal.state, literal.behind), ("[51]", "09"))
            result = reach.discover(table, 128, start, max_steps=1)
            self.assertEqual((result.kind, result.state, result.behind), ("rank", "[51]", "9"*12))
            self.assertEqual(reach.check(table, result.certificate, 128, start), result)
        for s in ("[52]", "[051]", "[25]", "Z"):
            with self.assertRaises(ValueError):
                reach.discover(table, 0, s)

    def test_bad_inputs_and_parser(self):
        for table in ("", "0RA", "0RB---", "2RA---", "_".join(["------"]*9363), "0RA"*11):
            with self.assertRaises(ValueError):
                reach.discover(table, 0)
        for target in (False, 1.0, "1", reach.MAX_STEPS+1):
            with self.assertRaises(ValueError):
                reach.discover(PROGRESS, target)
        for kwargs in (dict(max_steps=-1), dict(launch=True), dict(launch=7, max_steps=5),
                       dict(width=0), dict(width=5), dict(start="Z")):
            with self.assertRaises(ValueError):
                reach.discover(PROGRESS, 12, **kwargs)
        for data in ("", "[]\n", "[[]]\n", "["*2000, "1e30", "null", "NaN", "{}\n",
                     literal("1RA---", 1, 1) + "\n", "0"*(reach.MAX_BYTES+1), None,
                     literal("1RA---", True, 1), literal("1RA---", 1, True)):
            self.assertEqual(reach.check("1RA---", data, 1).verdict, "REJECTED")

    def test_cli_no_overwrite(self):
        def cli(*args):
            return subprocess.run([sys.executable, "-B", "-m", "bbsolver", "reach", *args],
                                  capture_output=True, text=True, timeout=10)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.json"
            self.assertEqual(cli("discover", "1RZ---", "--out", path, "--target", "1").returncode, 3)
            self.assertFalse(path.exists())
            options = ("--target", "-100", "--max-steps", "3")
            generated = cli("discover", "1LA0RA", "--out", path, *options)
            self.assertEqual(generated.returncode, 0, generated.stderr)
            expected = json.loads(generated.stdout)
            expected.pop("file")
            data = path.read_bytes()
            self.assertEqual(cli("discover", "1LA0RA", "--out", path, *options).returncode, 2)
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(json.loads(cli("check", "1LA0RA", path, *options).stdout), expected)
            path.write_bytes(b"\xff\n")
            self.assertEqual(cli("check", "1LA0RA", path, *options).returncode, 1)

    def test_rank_replay_needs_the_launch_and_every_obligation(self):
        found = reach.discover(PROGRESS, 2, max_steps=3)
        self.assertEqual((found.kind, found.head, found.steps), ("rank", 2, None))
        with patch("bbsolver._reach_search.propose", side_effect=AssertionError):
            self.assertEqual(reach.check(PROGRESS, found.certificate, 2), found)
        self.assertEqual(reach.check(PROGRESS, found.certificate, 2, max_steps=2).verdict, "UNKNOWN")
        for table, target, start in ((CIRCULAR, 2, "A"), (PROGRESS, -2, "A"), (PROGRESS, 2, "B")):
            self.assertEqual(reach.check(table, found.certificate, target, start).verdict, "REJECTED")
        proof = json.loads(found.certificate)
        for index, value in ((5, 2), (7, 0), (10, []), (12, []), (12, proof[12] * 2)):
            other = deepcopy(proof)
            other[index] = value
            with self.subTest(index=index):
                self.assertEqual(reach.check(PROGRESS, line(other), 2).verdict, "REJECTED")
