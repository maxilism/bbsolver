"""Replay repeated word crossings across binary and larger tape alphabets."""

import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bbsolver import _cbuild, packed, run
from bbsolver.labels import state_label

BB2 = "1RB1LB_1LA1RZ"


def boundary_table(m, width, mirror, last):
    """Write a whole word, then read each cell in reverse down to one hole."""
    out, back = ("L", "R") if mirror else ("R", "L")
    word = [last] + [1+i % (m-1) for i in range(1, width)]
    if width > 1:
        word[-1] = m-1
    rows = []
    for i, s in enumerate(word):
        rows.append(f"{s}{out}{state_label(i+1)}" + "---"*(m-1))
    rows.append(f"{m-1}{back}{state_label(width+1)}" + "---"*(m-1))
    for s in reversed(word[1:]):
        slots = ["1RZ"]*m
        slots[s] = f"{(s+1) % m}{back}{state_label(len(rows)+1)}"
        rows.append("".join(slots))
    slots = ["1RZ"]*m
    slots[last] = "---"
    rows.append("".join(slots))
    return "_".join(rows)


class PackedBounds(unittest.TestCase):
    def test_bad_arguments_fail_before_build(self):
        for kw in (
            {"widths": []},
            {"widths": [0, 2]},
            {"widths": [65]},
            {"widths": [True]},
            {"max_actions": 0},
            {"max_actions": True},
            {"max_actions": 8000001},
            {"extended": 1},
            {"seconds": float("inf")},
            {"seconds": 0},
            {"seconds": float("nan")},
            {"start": "C"},
            {"undefined": "halt"},
        ):
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError):
                    packed.discover(BB2, **kw)
        for t in ("", BB2 + "\n", "1RA1RZ3RZ", "1RZ", "1RB---", "1RA1RZ 1RA1RZ"):
            with self.subTest(table=t):
                with self.assertRaises(ValueError):
                    packed.discover(t)

    def test_invalid_widths_and_input_bound_before_build(self):
        with patch("bbsolver.packed._tool", side_effect=AssertionError("compiled")):
            for m, max_width in ((2,64), (3,32), (4,32), (5,21), (8,21), (9,16), (10,16)):
                for w in (0, max_width+1, 2**60, True):
                    with self.assertRaises(ValueError):
                        packed.discover("1RZ"*m, widths=[w])
            for invalid in ("1RZ"*11, "1RZ2RZ", "1RZ"*3+"_1RZ"*2, "1R[51]------",
                            "1RZ"*3+"\n", "_".join(["1RZ"*3]*6554)):
                with self.assertRaises(ValueError):
                    packed.discover(invalid)


@unittest.skipUnless(_cbuild.have_cpp_compiler(), "C++17 required")
class PackedMethods(unittest.TestCase):
    def test_two_endpoints_for_each_symbol(self):
        for tm, old in (("------", 0), ("1RB---_------", 1)):
            for mode in ("stop", "1RZ"):
                result = packed.discover(tm, undefined=mode, widths=[1])
                ref = run(tm, steps=16, undefined=mode)
                self.assertEqual(
                    (result.verdict, result.steps, result.ones, result.halt_kind),
                    (ref.status, ref.steps, ref.ones, ref.halt_kind),
                )
                self.assertEqual(result, packed.check(tm, result.certificate, undefined=mode))
                self.assertEqual(result.ones, old if mode == "stop" else old + 1)

    def test_hole_on_an_existing_mark(self):
        table = "1RB---_0LA1RZ"
        halt = packed.discover(table, undefined="1RZ", widths=[2])
        before = packed.discover(table, widths=[2])
        self.assertEqual((halt.steps, halt.ones, halt.halt_kind), (3, 1, "normalized"))
        self.assertEqual((before.verdict, before.steps, before.ones), ("UNDEFINED", 2, 1))

    def test_explicit_and_long_state_names(self):
        code = "_".join(["------"] * 51 + ["0LZ---"])
        result = packed.discover(code, "[51]", widths=[64])
        self.assertEqual((result.steps, result.ones, result.halt_kind), (1, 0, "explicit"))
        self.assertEqual(packed.check(code, result.certificate, "[51]"), result)
        self.assertEqual(packed.check(code, result.certificate, "B").verdict, "REJECTED")

    def test_binds_input_terminal_convention_and_full_record(self):
        result = packed.discover(BB2, widths=[1])
        text = result.certificate
        self.assertEqual((result.verdict, result.steps, result.ones), ("HALT", 6, 4))
        self.assertEqual(result.to_dict()["steps"], "6")
        self.assertEqual(packed.check(BB2, text, undefined="1RZ").verdict, "REJECTED")
        self.assertEqual(packed.check(BB2, text, start="B").verdict, "REJECTED")
        for changed in (
            text.replace(BB2, BB2[::-1]),
            text.replace("explicit", "normalized"),
            text.replace(" 6 4\n", " 6 5\n"),
            text + "\n",
            text + text,
            text[:-1],
            text + "é",
            text[:-1] + " 0,2,3\n",
            text[:-1] + " 1234567890123456789012,4,3\n",
        ):
            with self.subTest(mutation=changed[:80]):
                self.assertEqual(packed.check(BB2, changed).verdict, "REJECTED")

    def test_small_random_runs_against_reference(self):
        rng = random.Random(723491)
        choices = ["---"] + [b + d + q for b in "01" for d in "LR" for q in "ABCZ"]
        hits = 0
        for _ in range(24):
            table = "_".join(rng.choice(choices) + rng.choice(choices) for _ in range(3))
            start = rng.choice("ABC")
            for policy in ("stop", "1RZ"):
                ref = run(table, steps=256, start=start, undefined=policy)
                if ref.status == "STEP_LIMIT":
                    continue
                result = packed.discover(
                    table, start, undefined=policy, max_actions=256, widths=[1, 3, 8]
                )
                self.assertEqual(
                    (result.verdict, result.steps, result.ones, result.halt_kind),
                    (ref.status, ref.steps, ref.ones, ref.halt_kind),
                    table,
                )
                hits += 1
        self.assertGreater(hits, 12)

    def test_cli_replay_no_clobber_and_bad_policy(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "proof.txt"

            def cli(*args):
                return subprocess.run(
                    [sys.executable, "-B", "-m", "bbsolver", "packed", *args],
                    capture_output=True,
                    text=True,
                    timeout=25,
                )

            opt = ["--undefined", "1RZ"]
            r = cli("discover", BB2, "--out", str(path), *opt)
            self.assertEqual(r.returncode, 0, r.stderr)
            frozen = path.read_bytes()
            replay = cli("check", BB2, str(path), *opt)
            self.assertEqual(json.loads(replay.stdout)["sha256"], json.loads(r.stdout)["sha256"])
            self.assertEqual(cli("check", BB2, str(path)).returncode, 1)
            self.assertEqual(cli("discover", BB2, "--out", str(path), *opt).returncode, 2)
            self.assertEqual(path.read_bytes(), frozen)
            path.unlink()
            self.assertEqual(cli("discover", "0RA---", "--out", str(path)).returncode, 3)
            self.assertFalse(path.exists())

    def test_both_word_ends_and_all_stop_symbols(self):
        for m in (3, 5, 10):
            for w in (1, 64 // (m-1).bit_length()):
                for mirror in (True, False):
                    for old in (0, 1, m-1):
                        table = boundary_table(m, w, mirror, old)
                        for policy in ("stop", "1RZ"):
                            ref = run(table, 100, undefined=policy)
                            self.assertEqual(ref.steps, 2*w + (policy == "1RZ"))
                            r = packed.discover(table, widths=[w], undefined=policy)
                            self.assertEqual((r.verdict, r.steps, r.ones, r.nonblank, r.halt_kind),
                                             (ref.status, ref.steps, ref.ones, ref.nonblank,
                                              ref.halt_kind), (m, w, mirror, old, policy))
