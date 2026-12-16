"""Check both terminal conventions, input binding and independent sweep replay."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import random
import subprocess
import sys
import unittest
from unittest.mock import patch

from bbsolver import _cbuild, run, sweep

BB2 = "1RB1LB_1LA1RZ"
HOLE = "1RB---_0LA1RZ"
TERNARY = "2RZ------"
DISCOVER = [sys.executable, "-B", "-m", "bbsolver", "sweep", "discover"]


class SweepBounds(unittest.TestCase):
    def test_invalid_before_build(self):
        with patch.object(_cbuild, "build", side_effect=AssertionError("tried to compile")):
            for table in ("", BB2 + "\n", "1RA1RZ1RA", TERNARY, "_".join(["------"]*9),
                          "1RB---", "1RA--- 0LA---", "0LA--X"):
                with self.assertRaises(ValueError):
                    sweep.discover(table)
                with self.assertRaises(ValueError):
                    sweep.check(table, "")
            for options in ({"start": "C"}, {"undefined": "halt"}, {"seconds": 0},
                            {"seconds": float("inf")}, {"seconds": float("nan")},
                            {"max_actions": -1}, {"max_actions": True},
                            {"max_actions": 0}, {"max_actions": 2**34+1}):
                with self.assertRaises(ValueError):
                    sweep.discover(BB2, **options)
                with self.assertRaises(ValueError):
                    sweep.check(BB2, "", **options)
            for widths in ([], "3", [0], [9], [3.0], [True], [1]*9, [10**100]):
                with self.assertRaises(ValueError):
                    sweep.discover(BB2, widths=widths)


@unittest.skipUnless(_cbuild.have_cpp_compiler(), "C++17 required")
class SweepTests(unittest.TestCase):
    def test_missing_and_explicit_terminal_moves(self):
        for table, t, n, x, slot in (("------", 0, 0, 0, "A0"), (HOLE, 2, 1, 0, "A1")):
            stop = sweep.discover(table)
            self.assertEqual((stop.verdict, stop.steps, stop.ones, stop.head, stop.slot, stop.halt_kind),
                             ("UNDEFINED", t, n, x, slot, None))
            normalized = sweep.discover(table, undefined="1RZ")
            self.assertEqual((normalized.steps, normalized.ones, normalized.head, normalized.halt_kind),
                             (t+1, 1, x+1, "normalized"))
            self.assertEqual(sweep.check(table, stop.certificate, undefined="1RZ").verdict, "REJECTED")
            self.assertEqual(sweep.check(table, normalized.certificate).verdict, "REJECTED")
        explicit = sweep.discover("1RB0LZ_0LA---", undefined="1RZ")
        self.assertEqual((explicit.halt_kind, explicit.steps, explicit.ones, explicit.head),
                         ("explicit", 3, 0, -1))

    def test_eighth_state_and_eight_bit_width(self):
        code = "_".join(["------"] * 7 + ["1LZ---"])
        result = sweep.discover(code, "H", widths=(8,))
        self.assertEqual((result.slot, result.steps, result.head, result.ones), ("H0", 1, -1, 1))
        self.assertEqual(sweep.check(code, result.certificate, "H"), result)
        self.assertEqual(sweep.check(code, result.certificate, "A").verdict, "REJECTED")

    def test_replay_only_builds_checker(self):
        with patch.object(_cbuild, "build", wraps=_cbuild.build) as build:
            r = sweep.check(BB2, "BBSWEEP1 1RB1LB_1LA1RZ A stop 2 explicit B1 6 4 0\n")
            self.assertEqual(r.verdict, "HALT")
            self.assertEqual([call.args[0] for call in build.call_args_list], ["sweep_check.cpp"])

    def test_tampering_and_binding(self):
        result = sweep.discover(BB2)
        text = result.certificate
        for i, new in enumerate(("BBPACK1", "1RB1LB_1LA0RZ", "B", "1RZ", "9", "normalized",
                                 "A1", "8", "3", "-2")):
            changed = text.split()
            self.assertNotEqual(changed[i], new)
            changed[i] = new
            self.assertEqual(sweep.check(BB2, " ".join(changed)+"\n").verdict, "REJECTED")
        self.assertEqual(sweep.check(BB2, text, "B").verdict, "REJECTED")
        self.assertEqual(sweep.check(BB2.replace("1RZ", "0RZ"), text).verdict, "REJECTED")
        for bad in (text[:-1], text + text, text+"\n", text+"é", text+"0"*256, text.replace("6", "06"),
                    text.replace("B1", "B9"), text.replace(" 0\n", " -0\n"), text.replace(" 4", " 40"),
                    text.replace(" 6", " 9999999999999999999"), text.replace(" 6", "\t6"), 6, None):
            self.assertEqual(sweep.check(BB2, bad).verdict, "REJECTED")

    def test_scan_cannot_self_certify(self):
        actual = sweep._run
        def forged(binary, request, deadline):
            if "sweep_scan" in Path(binary).name:
                return "1 explicit B1 6 3 0\n"
            return actual(binary, request, deadline)
        with patch.object(sweep, "_run", side_effect=forged):
            result = sweep.discover(BB2)
            self.assertEqual((result.verdict, result.certificate), ("UNKNOWN", None))

    def test_exhaustion_is_inconclusive(self):
        proof = sweep.discover(BB2).certificate
        for opts in (dict(max_actions=1), dict(seconds=1e-12)):
            self.assertEqual(sweep.discover(BB2, **opts).verdict, "UNKNOWN")
            self.assertEqual(sweep.check(BB2, proof, **opts).verdict, "UNKNOWN")
        for table in ("0RA---", "0RB---_0LA---"):
            self.assertEqual(sweep.discover(table, max_actions=200).verdict, "UNKNOWN")

    def test_short_literal_reference(self):
        rng = random.Random(8301)
        alphabet = ["---"] + [b+d+q for b in "01" for d in "LR" for q in "ABCZ"]
        checked = 0
        for _ in range(24):
            code = "_".join(rng.choice(alphabet)+rng.choice(alphabet) for _ in range(3))
            start = rng.choice("ABC")
            for policy in ("stop", "1RZ"):
                ref = run(code, steps=256, start=start, undefined=policy)
                if ref.status == "STEP_LIMIT":
                    continue
                result = sweep.discover(code, start, undefined=policy, max_actions=257,
                                        widths=[rng.randint(1,8)])
                self.assertEqual((result.verdict, result.steps, result.ones, result.head, result.halt_kind),
                                 (ref.status, ref.steps, ref.ones, ref.head, ref.halt_kind), code)
                checked += 1
        self.assertGreater(checked, 12)

    def test_cli_check_and_no_overwrite(self):
        def cli(*args, status=0):
            p = subprocess.run([*DISCOVER[:-1], *args], capture_output=True, text=True, timeout=20)
            self.assertEqual(p.returncode, status, p.stderr)
            self.assertNotIn("Traceback", p.stderr)
            return json.loads(p.stdout) if p.stdout else None
        with TemporaryDirectory() as d:
            path = Path(d) / "proof"
            opts = ["--start", "B", "--undefined", "1RZ"]
            call = ["discover", HOLE, *opts, "--out", path]
            cli(*call, "--widths", "9", status=2)
            cli(*call, "--max-actions", "1", status=3)
            self.assertFalse(path.exists())
            answer = cli(*call)
            self.assertEqual(answer["verdict"], "HALT")
            frozen = path.read_bytes()
            self.assertEqual(cli("check", HOLE, path, *opts)["sha256"], answer["sha256"])
            cli("check", HOLE, path, "--start", "B", status=1)
            cli(*call, status=2)
            self.assertEqual(path.read_bytes(), frozen)
            for corrupt in (b"\xff", frozen*50):
                path.write_bytes(corrupt)
                cli("check", HOLE, path, *opts, status=1)
