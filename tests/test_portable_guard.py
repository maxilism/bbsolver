"""Check delayed patterns and blank-tape event times beyond the binary alphabet."""

import json
import subprocess
import sys
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from bbsolver.blank_guard import KIND, check as blank_check
from bbsolver.blank_guard_search import discover as blank_find
from bbsolver.guard import check
from bbsolver.guard_search import discover
from bbsolver.labels import state_label



def shift(m, q=0, direction="R"):
    """An injective shift to a terminal state, possibly past the letter labels."""
    dead = "---" * m
    row = "".join(f"{s}{direction}{state_label(q+1)}" for s in range(m))
    return "_".join([dead] * q + [row, dead])


class AlphabetGuardTests(unittest.TestCase):
    def test_legacy_binary_receipts_without_rediscovery(self):
        delay = dict(kind="bbsolver.guard.v1", table="0RB1RB_------", start="A",
                     target="A:[0]1", event="B:0[1]", delay=1, radius=0,
                     windows=["3", "3"], blank_steps=1, collisions=[])
        self.assertEqual(check(delay["table"], "A", delay["target"], delay)["delay"], 1)
        blank = dict(kind="bbsolver.blank-events.v1", table="0RA0RA", start="A",
                     events=["A:[1]"], prefix=0, times=[[]], radius=1,
                     left=[0], right=[0], positions=[[0, 0, 0, 0]])
        self.assertEqual(blank_check(blank["table"], "A", blank["events"], blank)["positions"], 1)

    def test_time_zero_event(self):
        code = "0RA1RA2RA"
        # On some initial tapes A already sees 0 at time zero, too early for a delayed event.
        self.assertIsNone(discover(code, "A", "A:[0]"))
        args = code, "A", ["A:[2]"]
        proof = blank_find(*args, prefix=0)
        self.assertEqual(blank_check(*args, proof)["times"], {"A:[2]": []})

    def test_full_digit_range_and_label_boundaries(self):
        for m in range(2, 11):
            for i in (24, 50, 51):
                q, dest, high = state_label(i), state_label(i+1), m-1
                args = shift(m, i), q, f"{q}:[{high}]0"
                proof = discover(*args, radius=1)
                result = check(*args, json.loads(json.dumps(proof)))
                self.assertEqual(result["event"], f"{dest}:{high}[0]")
                self.assertEqual(result["collisions"], [[-1, 1]])
                blank = args[0], q, [args[2], f"{dest}:0[0]"]
                bp = blank_find(*blank, prefix=3)
                self.assertEqual(blank_check(*blank, bp)["times"], {args[2]: [], blank[2][1]: [1]})

    def test_distinct_nonzero_values(self):
        args = "2RB1RB0RB_---------", "A", "A:[1]0"
        proof = discover(*args, radius=1)
        # On blank tape the first write leaves a 2 where the event needs a 1.
        self.assertEqual(proof["event"], "B:1[0]")
        self.assertEqual(check(*args, proof)["collisions"], [[-1, 1]])
        with self.assertRaises(ValueError):
            check(*args, dict(proof, collisions=[]))
        # A2 can also emit 1 on this new table, so the converse now fails.
        self.assertIsNone(discover("2RB1RB1RB_---------", "A", "A:[1]0"))
        blank = "2RB------_1LA------", "A", ["A:[2]1", "A:[1]1", "B:2[0]"]
        bp = blank_find(*blank, prefix=10)
        self.assertEqual(bp["times"], [[2], [], [1]])
        self.assertEqual(bp["prefix"], 3)

    def test_all_entering_digits_and_all_initial_words(self):
        for direction, target in (("R", "A:[2]0"), ("L", "A:0[2]")):
            args = shift(3, direction=direction), "A", target
            p = discover(*args, radius=1)
            self.assertEqual(p["windows"], ["7ffffff", "7ffffff"])
            for state in (0, 1):
                # Drop just 222, the last word in the ternary ordering.
                rows = p["windows"].copy()
                rows[state] = "3ffffff"
                with self.assertRaises(ValueError):
                    check(*args, dict(p, windows=rows))
            with self.assertRaises(ValueError):
                check(*args, dict(p, windows=["fffffff"] * 2))

    def test_cannot_hide_third_symbol_in_side_overlap(self):
        for move, side, row in (("R", "right", [1, 0, 2, 2]), ("L", "left", [1, 0, 2, 2])):
            args = f"2{move}B------_---------", "A", ["A:[1]"]
            p = blank_find(*args, prefix=0, radius=1)
            p[side].append(2)
            with self.assertRaisesRegex(ValueError, "compatible successor"):
                blank_check(*args, p)
            p["positions"].append(row)
            self.assertEqual(blank_check(*args, p)["times"], {"A:[1]": []})
            for bad in ([1, 3, 2, 2], [1, True, 2, 2], [1, 0, 2, 3]):
                with self.assertRaises(ValueError):
                    blank_check(*args, dict(p, positions=p["positions"][:-1] + [bad]))

    def test_nearest_units_and_far_side_coverage(self):
        for d, side in (("R", "left"), ("L", "right")):
            code = f"2{d}B------_1{d}C------_0{d}D------_---------"
            args = code, "A", ["A:[2]"]
            p = blank_find(*args, prefix=3, radius=2)
            # From the head outward, these cells read 0, 1, 2, 0, ...
            self.assertEqual(p[side], [0, 2, 3, 7])
            with self.assertRaisesRegex(ValueError, "initial side"):
                blank_check(*args, dict(p, **{side: [0, 2, 3]}))

    def test_invalid_formats_and_labels(self):
        code = shift(3, 51)
        for label in ("Z", "[0]", "[50]", "[051]", "[53]", "51", "[５１]", "AA", "[51] "):
            with self.subTest(label=label), self.assertRaises(ValueError):
                discover(code, label, "[51]:[1]0")
            with self.assertRaises(ValueError):
                blank_find(code, "A", [f"{label}:[0]"], prefix=1)
        for target in ("A:[3]", "A:3[2]", "[51]:[1]?3", "[51]:[２]", "B:[?]", 12):
            with self.assertRaises(ValueError):
                discover(code, "A", target)
        for bad in ("[[null,null]]", [[None, None]], "0RA1RA_" * 1200 + "0RA1RA",
                    "0RA1RA2RA_0RB1RB", code.replace("[52]", "[052]")):
            with self.assertRaises(ValueError):
                blank_find(bad, "A", ["A:[1]"], prefix=1)

    def test_caps_precede_window_flood_and_prefix_trace(self):
        code = "9RB" + "---" * 9 + "_" + "---" * 10
        p = discover(code, "A", "A:[0]0", radius=2)
        self.assertEqual(len(p["windows"][0]), 25000)  # 2 * 10**5 windows exactly
        self.assertLess(len(json.dumps(p)), 65536)
        args = code + "_" + "---" * 10, "A", "A:[0]0"
        p = discover(*args)
        self.assertEqual(p["radius"], 1)
        with patch("bbsolver.guard_search.deque", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "radius too large"):
                discover(*args, radius=2)
            with self.assertRaises(ValueError):
                discover(*args, max_nodes=False)
        with self.assertRaisesRegex(ValueError, "radius too large"):
            check(*args, dict(p, radius=2))
        blank = code, "A", ["A:[9]"]
        p = blank_find(*blank, prefix=0)
        self.assertEqual(p["radius"], 2)
        with patch("bbsolver.blank_guard._trace", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "radius too large"):
                blank_check(*blank, dict(p, radius=3))
            with self.assertRaises(ValueError):
                blank_check(*blank, dict(p, radius=None))
        with patch("bbsolver.blank_guard_search._trace", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "radius too large"):
                blank_find(*blank, prefix=0, radius=3)

    def test_exhaustive_one_move_converse(self):
        # Fix A1 to enter B from the left and vary A0 and A2 over both
        # directions into B and both ways to stop. Since B has no successor,
        # four initial cells cover every read that can affect the two tests.
        choices = [f"{w}{d}B" for w in "012" for d in "LR"] + ["---", "1RZ"]
        for a, write, c in product(choices, "012", choices):
            row = a, f"{write}RB", c
            weak = strong = True
            for before in product("012", repeat=4):  # cells -2,-1,0,1
                w, d, dst = row[int(before[2])]
                target = before[2:] == ("1", "2")
                head = 3 if d == "R" else 1
                left = w if d == "R" else before[0]
                seen = dst == "B" and before[head] == "2"
                weak &= target == seen
                strong &= target == (seen and left == write)
            args = "".join(row) + "_---------", "A", "A:[1]2"
            proof = discover(*args, delay=1, radius=1)
            expected = "B:[2]" if weak else f"B:{write}[2]" if strong else None
            self.assertEqual(None if proof is None else proof["event"], expected, row)

    def test_exhaustive_small_blank_closures(self):
        # Vary both continuations after two nonzero writes. Testing an
        # unreachable state C lets the least closed set grow to completion.
        choices = ["---", "2LZ"] + [f"{s}{d}{q}" for s, d, q in product("012", "LR", "AB")]
        for x, y in product(choices, repeat=2):
            table = (("2RB", "2LB", x), ("1LA", y, "0RA"))
            code = "_".join(map("".join, table)) + "_---------"
            p = blank_find(code, "A", ["C:[2]"], prefix=0, radius=1)
            # Recompute closure by rescanning unpacked cells after each pass.
            left, right, positions = {0}, {0}, {(0, 0, 0, 0)}
            while True:
                count = len(left) + len(right) + len(positions)
                for q, read, l, r in list(positions):
                    w, d, dest = table[q][read]
                    if dest in "AB":
                        state = "AB".index(dest)
                        if d == "R":
                            left.add(int(w))
                            positions.update((state, r, int(w), edge) for edge in right)
                        else:
                            right.add(int(w))
                            positions.update((state, l, edge, int(w)) for edge in left)
                if count == len(left) + len(right) + len(positions):
                    break
            self.assertEqual((p["left"], p["right"]), (sorted(left), sorted(right)), code)
            self.assertEqual(list(map(tuple, p["positions"])), sorted(positions), code)

    def test_high_symbols_and_indices_via_cli(self):
        def invoke(mode, *args):
            p = subprocess.run([sys.executable, "-BO", "-m", "bbsolver", "guard", mode, *args],
                               capture_output=True, text=True, timeout=10)
            self.assertEqual(p.returncode, 0, (p.stderr, p.stdout))
            return json.loads(p.stdout)

        # Keep the compact table's first row independent of option parsing.
        code = shift(10, 51).replace("---", "9RZ", 1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json"
            args = code, "[51]:[9]0", "--start", "[51]"
            invoke("discover", *args, "--radius", "1", "--out", path)
            self.assertEqual(invoke("check", *args, path)["event"], "[52]:9[0]")
            path = Path(tmp) / "blank.json"
            args = code, "--start", "[51]", "--event", "[52]:0[0]"
            invoke("blank", *args, "--prefix", "2", "--out", path)
            self.assertEqual(invoke("check-blank", *args, path)["times"], {"[52]:0[0]": [1]})



class SparseGuardTests(unittest.TestCase):
    def test_prior_bounds_and_types(self):
        args = ("9RB" + "---"*9 + "_" + "---"*10, "A", ["A:[9]"])
        p = blank_find(*args, prefix=0)
        self.assertEqual((p["radius"], p["kind"]), (2, KIND))
        self.assertEqual(blank_check(*args, p)["times"], {"A:[9]": []})
        with self.assertRaises(ValueError):
            blank_find(*args, prefix=0, radius=3)
        with self.assertRaises(ValueError):
            blank_check(*args, dict(p, radius=3))
        s = blank_find(*args, prefix=0, sparse=True)
        self.assertEqual(s["radius"], 4)
        for value in (None, "true", 1):
            with self.assertRaises(ValueError):
                blank_find(*args, prefix=0, sparse=value)
        with patch("bbsolver.blank_guard._trace", side_effect=AssertionError):
            for invalid in (0, 25, True, 1.5, "1", None):
                with self.assertRaises(ValueError):
                    blank_check(*args, dict(s, radius=invalid))
            for invalid in (None, {}, (), [0]*14098):
                with self.assertRaises(ValueError):
                    blank_check(*args, dict(s, left=invalid))

    def test_caps_and_compatible_extensions(self):
        args = "0RA1RZ", "A", ["A:[1]"]
        p = blank_find(*args, prefix=0, radius=24, sparse=True)
        blank_check(*args, dict(p, left=list(range(14097))))
        words = [i << 12 for i in range(4096)]
        pos = [[0, 0, w, 0] for w in words]
        blank_check(*args, dict(p, left=words, positions=pos))
        with self.assertRaisesRegex(ValueError, "position count"):
            blank_check(*args, dict(p, left=words, positions=pos+pos[:1]))
        with self.assertRaisesRegex(ValueError, "compatible successor"):
            blank_check(*args, dict(p, right=[0, 1 << 23]))
        with self.assertRaises(ValueError):
            blank_check(*args, dict(p, left=[0, 1 << 24]))

    def test_all_digits_long_words_and_large_states(self):
        table = "_".join("9R" + state_label((q+1) % 52) + "---"*9 for q in range(52))
        args = table, "[51]", ["[51]:" + "9"*24 + "[9]"]
        p = blank_find(*args, prefix=10000, radius=24, sparse=True)
        self.assertIn(10**24 - 1, p["left"])
        self.assertEqual(len({x[0] for x in p["positions"]}), 52)
        self.assertEqual(blank_check(*args, json.loads(json.dumps(p)))["times"], {args[2][0]: []})
        with self.assertRaises(ValueError):
            blank_check(*args, dict(p, left=p["left"]+[10**24]))
        with self.assertRaises(ValueError):
            blank_check(table.replace("9R", "8R"), *args[1:], p)
