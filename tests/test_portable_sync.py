"""Check landmark matches and the times from which blank runs can be joined."""

from copy import deepcopy
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from bbsolver.labels import state_label
from bbsolver.sync import GROUP_KIND, Run, Task, check, check_group
from bbsolver.sync_search import discover, group

CHAIN = "0RB---_0LC---_0RA---_0LD---"


def receipt(table, labels, *links):
    return dict(kind=GROUP_KIND, table=table, starts=labels, links=list(links))


class LandmarkTests(unittest.TestCase):
    def test_variable_shift_and_partial_state_map(self):
        a, b = Run("0RB---_0RA---"), Run("0LB---_0LA---", "B")
        task = Task(a, b, "AB:BA", 5)
        proof = discover(task)
        self.assertEqual(proof["rows"][-1], [4, 4, 4, -4, "A", 0])
        self.assertEqual(proof["final"], [0, ""])
        self.assertIsNone(discover(replace(task, absolute=True)))
        wrong = replace(task, states="AB:AB")
        self.assertIsNone(discover(wrong))
        proof["task"]["states"] = wrong.states
        with self.assertRaisesRegex(ValueError, "state"):
            check(wrong, proof)
        # Only the first live label in each run is selected.
        self.assertEqual(discover(replace(task, states="A:B"))["rows"][-1][:2], [8, 8])

    def test_terminal_and_missing_read(self):
        for ending in ("1RZ", "---"):
            run = Run(f"1RB---_{ending}---")
            task = Task(run, run, "AB:AB", 2, site="zero")
            self.assertEqual(discover(task, steps=1)["rows"][1], [1, 1, 1, 1, "B", 1])
            self.assertIsNone(discover(replace(task, count=3)))
            self.assertIsNone(discover(replace(task, site="one", count=1)))
        run = Run("1RB---_0LC---_---1RZ")
        task = Task(run, run, "C:C", 1, site="one")
        self.assertEqual(discover(task)["final"], [0, "1"])
        self.assertIsNone(discover(replace(task, site="right")))

    def test_distant_difference_same_head_and_population(self):
        run = Run("0RA---", ones=(2, 8192))
        task = Task(run, run, "A:A", 2)
        proof = discover(task)
        other = replace(run, ones=(2, 8191))
        wrong = replace(task, candidate=other)
        self.assertIsNone(discover(wrong))
        proof["task"]["candidate"]["ones"][-1] -= 1
        with self.assertRaisesRegex(ValueError, "full tape"):
            check(wrong, proof)

    def test_against_different_intermediate_tapes(self):
        # The candidate leaves a mark at t=1 and erases it by t=3.
        a = Run("0RB---_0LC---_0RD---_1RZ---")
        b = Run("1RB---_0LC---_---0RD_1RZ---")
        task = Task(a, b, "AD:AD", 2, site="any")
        self.assertEqual(discover(task)["rows"][-1], [3, 3, 1, 1, "D", 0])
        self.assertIsNone(discover(replace(task, states="ABD:ABD")))

    def test_no_skips_even_after_seek(self):
        task = Task(Run("0RA---"), Run("0LA---"), "A:A", 4, seek=True)
        proof = discover(task)
        for index in (0, 1, 2):
            bad = deepcopy(proof)
            for row in bad["rows"][index:]:
                row[0] += 1
                row[2] += 1
            with self.assertRaisesRegex(ValueError, "skipped"):
                check(task, bad)
        proof["rows"][2][1] += 1
        proof["rows"][2][3] -= 1
        with self.assertRaisesRegex(ValueError, "skipped"):
            check(task, proof)


class JoinTests(unittest.TestCase):
    def test_transitive_cuts_and_reentry_into_the_same_component(self):
        p = group(CHAIN, steps=1)
        self.assertEqual(group(CHAIN, steps=4096), p)
        self.assertEqual(check_group(CHAIN, None, p)["rows"][2], ["C", "A", 2, 0, -2, 0])
        # B meets C before it meets A. Their composed join with A
        # can begin only after both equalities hold on A's clock.
        p["links"] = [[2, 0, 1, 1], [1, 3, 0, 4]]
        self.assertEqual(check_group(CHAIN, None, p)["rows"][2], ["C", "A", 4, 2, -2, 0])
        for edge in ([0, 0, 0, 0], [1, 3, 0, 4], [0, 0, 2, 1]):
            with self.assertRaisesRegex(ValueError, "cyclic"):
                check_group(CHAIN, None, dict(p, links=p["links"] + [edge]))

    def test_both_terminal_read_policies(self):
        for stop in ("---", "1RZ"):
            code = "0RC---_0LC---_" + stop + "---"
            names = ["A", "B"]
            p = group(code, names)
            self.assertEqual(check_group(code, names, p)["rows"][1], ["B", "A", 1, 1, 0, -2])
            with self.assertRaisesRegex(ValueError, "last live"):
                check_group(code, names, dict(p, links=[[0, 2, 1, 2]]))

    def test_no_mapped_states_or_different_tables(self):
        code = "0RA---_0LB---"
        task = Task(Run(code), Run("0LB---_0RA---", "B"), "A:B", 1)
        landmark = discover(task)
        self.assertEqual(check(task, landmark)["status"], "MATCHED_LANDMARKS")
        self.assertIsNone(group(code))
        with self.assertRaises(ValueError):
            check_group(code, None, landmark)
        with self.assertRaises(ValueError):
            check_group(code, None, receipt(code, ["A", "B"], [0, 0, 1, 0]))
        with self.assertRaises(ValueError):
            check(task, group(CHAIN))

    def test_high_digits_states_and_distant_difference(self):
        names = ["[128]", "a", "[51]"]
        for m in range(2, 11):
            z = "---" * (m-1)
            code = "_".join(f"{m-1}R[128]" + z for _ in range(129))
            p = group(code, names)
            self.assertEqual(check_group(code, names, p)["rows"][-1], ["[51]", "[128]", 1, 1, 0, 0])
            if m > 2:
                # Even with matching states, heads and occupied cells, the
                # symbols 4096 cells behind the heads differ.
                other = f"1RC{z}_{m-1}RC{z}_0RC{z}"
                with self.assertRaisesRegex(ValueError, "full tape"):
                    check_group(other, ["A", "B"], receipt(other, ["A", "B"], [0, 4096, 1, 4096]))

    def test_invalid_inputs_and_malformed_evidence(self):
        p = group(CHAIN)
        for starts in ("AB", [], ["A", "A"], ["A", True], ["[0]"], ["Z"], ["E"]):
            with self.assertRaises(ValueError):
                group(CHAIN, starts)
        for steps in (-1, False, "1", 4097):
            with self.assertRaises(ValueError):
                group(CHAIN, steps=steps)
        for bad in (None, {}, dict(p, starts=list("ABDC")), dict(p, table="0RA1RA"),
                    dict(p, kind="bbsolver.sync.v2"), dict(p, rows=[]), dict(p, links=[]),
                    dict(p, links=None), dict(p, links=[[0, 1, 1]])):
            with self.assertRaises(ValueError):
                check_group(CHAIN, None, bad)
        for i in range(4):
            for value in (-1, True, None, 1.0, "0", [], 4097):
                edge = [0, 1, 1, 0]
                edge[i] = value
                with self.assertRaises(ValueError):
                    check_group(CHAIN, None, dict(p, links=[edge]))

    def test_cap_exhaustion_and_partial_proof(self):
        with patch("bbsolver.sync_search._MAX_SITES", 1):
            self.assertIsNone(group(CHAIN))
        with patch("bbsolver.sync_search._MAX_TAPE_BYTES", 0):
            self.assertIsNone(group("1RC---_1RC---_------"))
        with patch("bbsolver.sync_search.MAX_JOIN_REPLAY", 1):
            p = group(CHAIN)
            self.assertEqual(p["links"], [[0, 1, 1, 0]])
            self.assertEqual(check_group(CHAIN, None, p)["rows"][2], ["C", "C", 0, 0, 0, 0])
        code = "_".join(["0R[51]---"] + ["0RA---"]*9361)
        self.assertEqual(len(code), 65536)
        p = group(code, steps=1)
        self.assertEqual(check_group(code, None, p)["rows"][-1], ["[9361]", "A", 0, 1, 1, 1])
        self.assertLess(len(json.dumps(p)), 1 << 20)
        with self.assertRaises(ValueError):
            group(code + " ")
        names = [state_label(i) for i in range(125)]
        p = receipt(code, names, *[[i, 4096, 0, 4096] for i in range(1, len(names))])
        with patch("bbsolver.sync._visits", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "too many replay"):
                check_group(code, names, p)
