"""Check carry costs, first terminal reads and periods that repeat after a shift."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from bbsolver import paired, run
from bbsolver.labels import state_label


def encode(row):
    return json.dumps(row, separators=(",", ":")) + "\n"


def counter(bits):
    """Place a stop marker at +bits, rewind, then increment two binary registers."""
    rows = ["1LB2RA0RA---", "3RA---0LB2LB"]
    # Each launch state touches one blank and has no other instructions.
    for i in range(2 * bits):
        move = "0R" if i < bits else "3L" if i == bits else "0L"
        target = "A" if i + 1 == 2 * bits else state_label(len(rows) + 1)
        rows.append(move + target + "---" * 3)
    return "_".join(rows)


class PairedTests(unittest.TestCase):
    def test_large_clock_and_exact_budget(self):
        # Across 2^n - 1 increments each register flips 2^(n+1) - 2 - n
        # bits. On the way back each carry revisits every flipped bit
        # except the highest one it reached.
        for bits in (3, 6, 9, 130):
            table = counter(bits)
            result = paired.discover(table, start="C")
            steps = 6 * (1 << bits) - bits - 6
            self.assertEqual((result.verdict, result.slot, result.steps, result.head,
                              result.nonblank, result.batches),
                             ("MISSING", "A3", steps, bits, 2 * bits + 1, 1))
            self.assertEqual(result.to_dict()["steps"], str(steps))
            if bits < 10:
                ref = run(table, steps + 1, start="C")
                self.assertEqual((ref.status, ref.head, ref.steps, ref.ones, ref.nonblank),
                                 ("UNDEFINED", bits, steps, result.ones, result.nonblank))
            self.assertEqual(paired.check(table, result.certificate, start="C", max_work=result.work), result)
            capped = paired.check(table, result.certificate, start="C", max_work=result.work - 1)
            self.assertEqual(capped.verdict, "UNKNOWN")

    def test_explicit_observation_precedes_the_write(self):
        for table in ("2RZ------", "1LZ---"):
            result = paired.discover(table)
            self.assertEqual((result.verdict, result.steps, result.head, result.nonblank),
                             ("EXPLICIT", 0, 0, 0))
            self.assertEqual(paired.check(table, result.certificate), result)

    def test_register_and_claim_mutations(self):
        table = counter(4)
        result = paired.discover(table, start="C")
        source = json.loads(result.certificate)
        for index, value in enumerate(source[-1]):
            row = deepcopy(source)
            row[-1][index] = value + 1 if type(value) is int else "X"
            self.assertEqual(paired.check(table, encode(row), start="C").verdict, "REJECTED")
        for field, pos, value in ((3, 0, "Z"), (3, 1, True), (3, 4, "0"*17),
                                  (4, 0, -1), (4, 1, -1), (4, 2, True), (4, 2, 0)):
            row = deepcopy(source)
            row[field][0][pos] = value
            self.assertEqual(paired.check(table, encode(row), start="C").verdict, "REJECTED")
        for text in (None, b"bad", "NaN", "[{}]", "[" * 5000, "x" * (paired.MAX_BYTES + 1),
                     result.certificate[:-1], result.certificate + "\n"):
            self.assertEqual(paired.check(table, text, start="C").verdict, "REJECTED")
        self.assertEqual(paired.check(table, result.certificate, start="A").verdict, "REJECTED")
        with patch("bbsolver._paired_search.propose", return_value=result.certificate):
            self.assertEqual(paired.discover("1RZ---").verdict, "UNKNOWN")

    def test_drift_with_and_without_exterior_reads(self):
        for move, sign in (("R", 1), ("L", -1)):
            table = f"1{move}A1{move}A"
            result = paired.discover(table)
            self.assertEqual((result.verdict, result.period, result.shift, result.gain),
                             ("NH_DRIFT", 1, sign, 1))
            self.assertEqual(paired.check(table, result.certificate), result)
        # A returns one cell to the right. Repeating the segment would
        # need a blank behind A, where the first pass has left a mark.
        table = "1LB---_1RC---_---1RA"
        fields = ["NH_DRIFT", 0, "A", 0, 3, 1, -1, 0, 1]
        forged = encode(["PAIR1", table, "A", [], [[0]], [[3]], fields])
        self.assertEqual(paired.check(table, forged).verdict, "REJECTED")
        self.assertEqual(paired.discover(table).verdict, "MISSING")
