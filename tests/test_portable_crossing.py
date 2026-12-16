"""Check that equal edge histories support insertions, growth and marker rewrites."""

from copy import deepcopy
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from bbsolver import run
from bbsolver.crossing import Run, certify, check, milestone
from bbsolver.crossing_search import discover, discover_auto, matches
from bbsolver.machine import parse_table, simulate_traced
from bbsolver.restoration import restoration

# Write one mark at the right edge, then return to the first mark.
GROW = Run("1LB1RA_0RA1LB")
COLORED = Run("2LB---2RA_0RA---2LB")
# Leave a temporary 3 at the origin, cross the nonzero word,
# swap 1 and 2 on the way back and restore the original blank.
SWAP = Run("3RB---------_0LC1RB2RB---_---2LC1LC0RZ", cells=((1, 1), (2, 2)))


class CrossingTests(unittest.TestCase):
    def test_growing_return_and_milestones(self):
        for task in (GROW, COLORED):
            self.assertIn([1, 2], matches(task, 6, 12))
            proof = certify(task, 6, 12, [[1, 2]], goal="grow")
            self.assertEqual(discover(task, 6, 12), proof)
            self.assertEqual(check(task, discover_auto(task), goal="grow")["status"], "NH_CROSSING")
            for n in (0, 1, 9, 10**50):
                result = milestone(task, proof, n)
                marks = n + 2
                expected = dict(time=marks * (marks + 1), state="A", head=0, ones=marks)
                if task == COLORED:
                    expected.update(nonblank=marks, ones=0)
                self.assertEqual(result, expected)
                if n < 10:
                    final = run(task.table, result["time"])
                    self.assertEqual((final.state, final.head, final.nonblank), ("A", 0, marks))
        for value in (True, -1, "2"):
            with self.assertRaises(ValueError):
                milestone(task, proof, value)

    def test_prepared_and_local_do_not_prove_blank_behavior(self):
        prepared = replace(GROW, ones=(0, 1))
        p = certify(prepared, 0, 6, [[1, 2]], goal="grow")
        self.assertEqual(p["status"], "NH_PREPARED")
        with self.assertRaises(ValueError):
            check(GROW, p, goal="grow")
        local = certify(GROW, 6, 12, [[1, 2]], goal="local")
        with self.assertRaises(ValueError):
            check(GROW, local, goal="grow")
        with self.assertRaises(ValueError):
            discover_auto(prepared)

    def test_forged_receipt_and_invalid_intervals(self):
        p = discover(COLORED, 6, 12)
        for field, key, value in (("first", "word", "12"), ("last", "nonblank", 2),
                                  ("last", "head", False), ("run", "start", "B")):
            bad = deepcopy(p)
            bad[field][key] = value
            with self.assertRaises(ValueError):
                check(COLORED, bad, goal="grow")
        for cuts in ([], [[0, 2]], [[1, 1]], [[1, 2], [1, 2]], [[True, 2]], [[1, 3]]):
            with self.subTest(cuts=cuts), self.assertRaises(ValueError):
                certify(GROW, 6, 12, cuts, goal="grow")
        for table in ("1RZ---", "------"):
            with self.assertRaises(ValueError):
                certify(Run(table), 0, 2, [[1, 2]], goal="local")

    def test_marker_restoration_on_arbitrary_words(self):
        p = certify(SWAP, 0, 6, [[1, 3]], goal="local")
        rule = restoration(SWAP, p)
        self.assertEqual((rule["base_steps"], rule["original"], rule["temporary"]), (3, 0, 3))
        self.assertEqual(rule["glyphs"], [dict(before="1", after="2", steps=2),
                                          dict(before="2", after="1", steps=2)])
        for n in range(5):
            for word in product("12", repeat=n):
                tape = "0" + "".join(word)
                obs = simulate_traced(parse_table(SWAP.table), 2*n + 3, word=tape)
                self.assertEqual((obs["status"], obs["tape_word"]),
                                 ("HALT", "".join("2" if d == "1" else "1" for d in word)))
        wrong = replace(SWAP, table=SWAP.table.replace("0RZ", "1RZ"))
        with self.assertRaisesRegex(ValueError, "restore"):
            restoration(wrong, certify(wrong, 0, 6, [[1, 3]], goal="local"))

    def test_cli_replay_checks_duplicate_keys(self):
        def cli(*args):
            return subprocess.run([sys.executable, "-m", "bbsolver", "crossing", *args],
                                  capture_output=True, text=True, timeout=20)

        with TemporaryDirectory() as tmp:
            path = Path(tmp, "proof.json")
            found = cli("discover", GROW.table, "--begin", "6", "--end", "12", "--out", path)
            self.assertEqual(found.returncode, 0, found.stderr)
            args = ("check", GROW.table, path, "--goal", "grow", "--iterations", "9")
            verified = cli(*args)
            self.assertEqual(verified.returncode, 0, verified.stderr)
            self.assertEqual(json.loads(verified.stdout)["milestone"]["time"], 132)
            path.write_bytes(b'{"begin": 6,' + path.read_bytes()[1:])
            self.assertEqual(cli(*args).returncode, 1)
