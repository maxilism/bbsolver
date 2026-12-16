"""Independent literal checks of translated frontiers on larger alphabets."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from dataclasses import replace
from itertools import product

from bbsolver import Machine, run
from bbsolver.frontier import Bounds, check, check_local, detect
from bbsolver.machine import simulate_traced

TERNARY = "1LB------_------1RC_---2RA---_2RA------"
SMALL = Bounds(width=1, max_actions=2, max_marker=4, max_period=24, max_work=10_000)


def counter(symbols, *, mirror=False, relabel=False):
    # D writes the highest digit as a marker. A writes 1, then B and C
    # shuttle between the old marker and the new cell until C has
    # raised the new digit to the marker value.
    digit = [0, *range(1, symbols)]
    if relabel:
        digit[1:] = reversed(digit[1:])
    outward, inward = ("L", "R") if mirror else ("R", "L")
    a, b, c, d = [[None] * symbols for _ in range(4)]
    a[0] = [digit[1], inward, 1]
    b[digit[-1]] = [digit[1], outward, 2]
    if symbols > 3:
        b[digit[1]] = [digit[1], outward, 2]
    for value in range(1, symbols - 2):
        c[digit[value]] = [digit[value + 1], inward, 1]
    c[digit[-2]] = [digit[-1], outward, 0]
    d[0] = [digit[-1], outward, 0]
    return Machine([a, b, c, d])


def double_scan(k):
    # Write k twos and change them to ones on the leftward pass.
    # The rightward pass restores the twos. With one extra 2 at
    # each end, state k+3 begins the repeating part of the run.
    rows = [[[2, "R", q + 1], None, None] for q in range(k)]
    rows += [
        [[0, "L", k + 1], None, None],
        [[2, "R", k + 2], None, [1, "L", k + 1]],
        [[2, "R", k + 3], [2, "R", k + 2], None],
        [[1, "L", k + 4], None, None],
        [None, None, [1, "R", k + 5]],
        [None, [2, "R", k + 3], None],
    ]
    return Machine(rows)


class FrontierMultisymbolTests(unittest.TestCase):
    def test_each_symbol_is_read_and_the_period_repeats(self):
        flags = (False, True)
        for symbols, mirror, relabel, width in product(range(3, 11), flags, flags, (1, 64)):
            with self.subTest(symbols=symbols, mirror=mirror, relabel=relabel, width=width):
                machine = counter(symbols, mirror=mirror, relabel=relabel)
                period = 2 * symbols - 3
                log = simulate_traced(machine.table, period + 1, start=3)
                self.assertEqual({s for _, s in log["visited"]}, set(range(symbols)))
                limits = replace(SMALL, width=width)
                result = detect(machine, "D", bounds=limits)
                self.assertEqual(result.verdict, "NH_FRONTIER")
                proof = result.certificate
                self.assertEqual(check(machine, "D", proof).verdict, "NH_FRONTIER")
                marker = "1" if relabel else str(symbols - 1)
                self.assertEqual((proof["side"], proof["marker"]), ("L" if mirror else "R", marker))
                self.assertEqual((proof["period"], proof["shift"], proof["gain"]), (period, 1, 1))
                self.assertEqual(proof["population"], 1 if mirror else width)
                for n in (0, 1, 13):
                    obs = run(machine, proof["time"] + n * period, start="D")
                    self.assertEqual((obs.status, obs.state), ("STEP_LIMIT", "A"))
                    self.assertEqual(obs.nonblank, proof["population"] + n)
                    self.assertEqual(obs.head, -obs.nonblank if mirror else obs.nonblank)

    def test_nonblank_gain_and_erasure(self):
        self.assertEqual(counter(3).to_text(), TERNARY)
        for write, gain in (("0", 0), ("1", 1), ("2", 1)):
            table = TERNARY.replace("1RC", write + "RC")
            proof = detect(table, "D", bounds=SMALL).certificate
            self.assertEqual((proof["population"], proof["gain"]), (1, gain))
            obs = run(table, 1 + 10 * 3, start="D")
            self.assertEqual(obs.nonblank, 1 + 10 * gain)
            self.assertEqual(obs.ones, 10 if write == "1" else 0)
            for change in (dict(population=0), dict(gain=1-gain), dict(marker="1"), dict(marker="3")):
                self.assertEqual(check(table, "D", dict(proof, **change)).verdict, "REJECTED")

    def test_front_is_blank_only_if_every_cell_is_zero(self):
        # The state returns after three steps with a shift of one cell,
        # but the 2 ahead breaks the proposed period on the fifth move.
        table = "1RB------_0RC---1RZ_2LA------"
        self.assertEqual(run(table, 5).status, "HALT")
        self.assertEqual(detect(table, bounds=SMALL).verdict, "UNKNOWN")
        self.assertEqual(check_local(table, "A", "R", "", 3).reason, "exterior_changed")
        forged = dict(detect("1RA------").certificate, table=table, period=3)
        self.assertEqual(check(table, "A", forged).reason, "exterior_changed")

    def test_compressed_scans_and_exact_work_limit(self):
        k = 48
        machine = double_scan(k)
        limits = replace(SMALL, max_actions=k+20, max_marker=3)
        c = detect(machine, bounds=limits).certificate
        self.assertEqual(c["state"], "[51]")
        # Two runs of k equal words need just one action each.
        c = dict(c, actions=k+5, time=3*k+3, population=k+2)
        obs = run(machine, c["time"])
        self.assertEqual((obs.state, obs.head, obs.ones, obs.nonblank), ("[51]", k+1, 0, k+2))
        exact = replace(limits, max_actions=k+5, max_work=k+8, max_crossing=1)
        self.assertEqual(check(machine, "A", c, bounds=exact).verdict, "NH_FRONTIER")
        for cut in (dict(max_actions=k+4), dict(max_work=k+7)):
            self.assertEqual(check(machine, "A", c, bounds=replace(exact, **cut)).verdict, "REJECTED")

    def test_live_labels_and_exact_text_identity(self):
        for q, label in ((8, "I"), (24, "Y"), (25, "a"), (50, "z"), (51, "[51]"), (100, "[100]")):
            compact = "_".join(["---------"] * q + ["2R" + label + "------"])
            machine = Machine(compact)
            other = machine.to_text(compact=False)
            for source in (compact, other, machine):
                result = detect(source, label)
                self.assertEqual(result.verdict, "NH_FRONTIER")
                c = result.certificate
                self.assertEqual((c["state"], c["start"], c["gain"]), (label, label, 1))
                self.assertEqual(check(source, label, c).verdict, "NH_FRONTIER")
                alternate = compact if c["table"] == other else other
                self.assertEqual(check(alternate, label, c).reason, "identity")
                self.assertEqual(check(source, "A", c).reason, "identity")
                self.assertEqual(check_local(source, label, "R", "", 1).verdict, "LOCAL_ONLY")

    def test_missing_and_halting_high_symbol_slots(self):
        for token, expected in (("---", "prefix_undefined"), ("1RZ", "prefix_halts")):
            table = "2RB------_2LC------_------" + token
            result = detect(table, bounds=replace(SMALL, max_actions=3))
            self.assertEqual((result.verdict, result.reason), ("UNKNOWN", expected))
            self.assertIsNone(result.certificate)

    def test_discovery_and_replay_cutoffs(self):
        limits = replace(SMALL, width=64)
        c = detect(TERNARY, "D", bounds=limits).certificate
        self.assertEqual(c["time"], 190)
        for cut in (dict(max_marker=0), dict(max_actions=0), dict(max_work=2),
                    dict(max_crossing=189), dict(max_period=2)):
            bounds = replace(limits, **cut)
            self.assertEqual(detect(TERNARY, "D", bounds=bounds).verdict, "UNKNOWN")
            self.assertEqual(check(TERNARY, "D", c, bounds=bounds).verdict, "REJECTED")
        self.assertEqual(detect(TERNARY, "D", bounds=replace(limits, max_crossing=190)).verdict,
                         "NH_FRONTIER")

    def test_invalid_alphabet_state_and_json_syntax(self):
        c = detect(TERNARY, "D", bounds=SMALL).certificate
        for bad in ("0RA", "0RA" * 11, "1RA------_0RA---", "3RA------", "٢RA------",
                    "2R[51]------", "2R[051]------", "[[null]]", "[[" + "null," * 10 + "null]]",
                    '[[[true,"R",0],null]]', '[[[0,"R",false],null]]', "[" * 2000):
            with self.subTest(bad=bad[:40]):
                self.assertRaises(ValueError, detect, bad)
                self.assertEqual(check(bad, "D", c).reason, "table")
                self.assertEqual(check_local(bad, "A", "R", "", 1).reason, "table")
        for label in ("[0]", "[051]", "[51]", "Z", 0, False):
            self.assertRaises(ValueError, detect, TERNARY, label)
            self.assertEqual(check(TERNARY, label, c).verdict, "REJECTED")
            self.assertEqual(check_local(TERNARY, label, "R", "2", 3).verdict, "REJECTED")

    def test_text_limit_leaves_room_for_maximum_marker(self):
        table = "0RA------" + "_---------" * 5999
        c = dict(detect(table).certificate, marker="0" * 4096)
        checked = check(table, "A", c, bounds=Bounds(max_marker=4096))
        self.assertEqual(checked.verdict, "NH_FRONTIER")
        self.assertLess(len(json.dumps(checked.to_dict())), 65536)
        for too_big in (table + "_---------", TERNARY + "\t" * 31000):
            self.assertRaises(ValueError, detect, too_big)
            self.assertEqual(check(too_big, "A", c).reason, "table")

    def test_cli_with_json_rows_and_high_start(self):
        table = Machine("_".join(["---------"] * 51 + ["2L[51]------"])).to_text()

        def invoke(mode, data=""):
            return subprocess.run(
                [sys.executable, "-B", "-m", "bbsolver", "frontier", mode, table, "--start", "[51]"],
                text=True, input=data, capture_output=True,
            )

        found = invoke("detect")
        self.assertEqual(found.returncode, 0, found.stderr)
        replay = invoke("check", found.stdout)
        self.assertEqual(replay.returncode, 0, replay.stderr)
        result = json.loads(replay.stdout)
        self.assertEqual((result["verdict"], result["certificate"]["side"]), ("NH_FRONTIER", "L"))
        result["certificate"]["gain"] = 0
        self.assertEqual(invoke("check", json.dumps(result)).returncode, 1)


RIGHT = "1LB---_---1RC_---1RA_1RA---"
LEFT = "1RB---_---1LC_---1LA_1LA---"


def literal(table, start, until):
    # Simulate the two-way binary tape literally as an independent check.
    rules = {
        ("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[n], b): row[3 * b : 3 * b + 3]
        for n, row in enumerate(table.split("_"))
        for b in (0, 1)
    }
    tape, x, q = set(), 0, start
    for _ in range(until):
        b, move, q = rules[q, int(x in tape)]
        if q in "Z-":
            return None
        (tape.add if b == "1" else tape.discard)(x)
        x += 1 if move == "R" else -1
    return q, x, len(tape)


class BinaryFrontierTests(unittest.TestCase):
    def test_empty_marker_self_scans(self):
        for table, side, gain in [("1LA---", "L", 1), ("0RA---", "R", 0)]:
            c = detect(table).certificate
            self.assertEqual((c["time"], c["side"], c["marker"], c["gain"]), (0, side, "", gain))

    def test_two_orientations_against_literal_oracle(self):
        for table, side in [(RIGHT, "R"), (LEFT, "L")]:
            result = detect(table, "D", bounds=SMALL)
            self.assertEqual(result.verdict, "NH_FRONTIER")
            c = result.certificate
            self.assertEqual((c["start"], c["actions"], c["time"], c["population"]), ("D", 1, 1, 1))
            self.assertEqual((c["marker"], c["side"], c["period"]), ("1", side, 3))
            for n in (0, 1, 9, 51):
                q, pos, pop = literal(table, "D", c["time"] + n * c["period"])
                self.assertEqual((q, abs(pos), pop), (c["state"], 1 + n * c["shift"], 1 + n * c["gain"]))
            self.assertEqual(check(table, "D", json.loads(json.dumps(c))).verdict, "NH_FRONTIER")

    def test_unreachable_local_period(self):
        table = "1RZ---_1RB---"
        local = check_local(table, "B", "R", "", 1)
        self.assertEqual(local.verdict, "LOCAL_ONLY")
        self.assertIsNone(local.certificate)
        self.assertRaises(TypeError, bool, local)
        self.assertEqual(detect(table, "A").verdict, "UNKNOWN")
        proof = detect(table, "B").certificate
        self.assertEqual(check(table, "A", proof).verdict, "REJECTED")
        self.assertEqual(check(table, "A", dict(proof, start="A")).verdict, "REJECTED")

    def test_locally_valid_but_wrong_prefix_marker(self):
        c = detect(RIGHT, "D", bounds=SMALL).certificate
        # At A on blank the required marker is absent.
        self.assertEqual(check_local(RIGHT, "A", "R", "1", 3).verdict, "LOCAL_ONLY")
        forged = dict(c, start="A", actions=0, time=0, population=0)
        self.assertEqual(check(RIGHT, "A", forged).reason, "prefix_marker")
        self.assertEqual(detect(RIGHT, "A", bounds=SMALL).reason, "prefix_undefined")

    def test_local_boundaries(self):
        for marker, side, period in [
            ("", "R", 3),
            ("1", "L", 3),
            ("1", "R", 2),
            ("0", "R", 3),
            ("2", "R", 3),
        ]:
            self.assertEqual(check_local(RIGHT, "A", side, marker, period).verdict, "REJECTED")
        self.assertEqual(check_local(RIGHT, "A", "R", "1", 6).verdict, "LOCAL_ONLY")
        self.assertEqual(check_local("1RZ---", "A", "R", "", 1).verdict, "REJECTED")

    def test_corrupted_witness_fields(self):
        c = detect(RIGHT, "D", bounds=SMALL).certificate
        for field, altered in dict(
            version="v0",
            start="A",
            table=LEFT,
            width=0,
            actions=0,
            time=2,
            population=0,
            state="B",
            side="L",
            marker="0",
            period=2,
            shift=2,
            gain=0,
        ).items():
            with self.subTest(field=field):
                self.assertEqual(check(RIGHT, "D", dict(c, **{field: altered})).verdict, "REJECTED")
        for bad in [
            None,
            [],
            {},
            dict(c, extra=1),
            dict(c, gain=True),
            dict(c, time="1"),
            dict(c, marker=1),
            dict(c, period=1.0),
            dict(c, state=[]),
            dict(c, actions=10**99),
        ]:
            self.assertEqual(check(RIGHT, "D", bad).verdict, "REJECTED")

    def test_limits_and_stops_are_not_proofs(self):
        for table in ["------", "1RB1LB_1LA1RZ", "0RB0RB_0LA0LA"]:
            result = detect(table, bounds=SMALL)
            self.assertEqual(result.verdict, "UNKNOWN")
            self.assertIsNone(result.certificate)
        c = detect(RIGHT, "D", bounds=SMALL).certificate
        for key, value in [("max_actions", 0), ("max_period", 2), ("max_marker", 0), ("max_work", 2)]:
            limits = Bounds(**{key: value})
            self.assertEqual(check(RIGHT, "D", c, bounds=limits).verdict, "REJECTED")
        for kw in [dict(max_actions=0), dict(max_trials=1), dict(max_work=1)]:
            result = detect(RIGHT, "D", bounds=Bounds(width=1, **kw))
            self.assertEqual(result.verdict, "UNKNOWN")

    def test_partial_table_and_substitutions(self):
        for fill in ("---", "1RZ", "0LB", "1RA"):
            table = RIGHT.replace("---", fill)
            self.assertEqual(detect(table, "D", bounds=SMALL).verdict, "NH_FRONTIER")

    def test_input_contract(self):
        for table in ["", "0RA", "1RB---", "2RA---", "1XA---", "1RA---_", None]:
            self.assertRaises(ValueError, detect, table)
        for start in ["", "Z", "E", "AA", 0, None]:
            self.assertRaises(ValueError, detect, RIGHT, start)
        for kw in [dict(width=True), dict(width=65), dict(max_work=0), dict(max_marker=-1)]:
            self.assertRaises(ValueError, Bounds, **kw)
        table = "_".join(["------"] * 25 + ["1Ra---"])
        self.assertEqual(detect(table, "a", bounds=SMALL).verdict, "NH_FRONTIER")
