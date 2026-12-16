"""Block traces bind the machine and start and must reach the first halt."""

import hashlib
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bbsolver import block_trace, run, trace_search

BB2 = "1RB1LB_1LA1RZ"
WITNESS = f"BBTRACE1 {BB2} A 2 2 6 4\n"


class TraceTests(unittest.TestCase):
    def test_learned_body_at_larger_counts(self):
        table = "1RB1LC_1RC1RB_1RD0LE_1LA1LD_1RZ0LA"
        for width, bound in ((3, 325), (6, 575)):
            with self.subTest(width=width):
                proof = trace_search.propose(table, widths=(width,), max_actions=bound)
                self.assertIsNotNone(proof)
                self.assertEqual(block_trace.verify(proof, table), ("47176870", "4098"))
                event = proof.splitlines()[2]
                with self.assertRaises(block_trace.InvalidTrace):
                    block_trace.verify(proof.replace(event, event + "0", 1), table)

    def test_search_and_replay_at_different_widths(self):
        for table in (BB2, BB2[:-3] + "---"):
            for start, expected in (("A", ("6", "4")), ("B", ("3", "2"))):
                for width in (1, 2, 4, 8):
                    with self.subTest(start=start, table=table, width=width):
                        proof = trace_search.propose(table, start, widths=(width,), max_actions=64)
                        self.assertEqual(block_trace.verify(proof, table, start), expected)
        with patch.object(trace_search, "propose", side_effect=AssertionError):
            self.assertEqual(block_trace.verify(WITNESS, BB2), ("6", "4"))

    def test_header_identity_and_program_integrity(self):
        for i, change in enumerate(("BBTRACE2", BB2[:-3] + "---", "B", "0", "3", "7", "5")):
            fields = WITNESS.split()
            fields[i] = change
            with self.subTest(field=i), self.assertRaises(block_trace.InvalidTrace):
                block_trace.verify(" ".join(fields), BB2)
        for text in ("", "BBTRACE1", WITNESS.replace("6", "06"), WITNESS.replace("4", "+4"),
                     WITNESS + "I 1 0 2\n", WITNESS + "O 1 4 1\n", WITNESS + "R 0 1\n",
                     WITNESS + "D 0 3\n", WITNESS + "unknown\n", WITNESS * 2, WITNESS + "é"):
            with self.subTest(text=text), self.assertRaises(block_trace.InvalidTrace):
                block_trace.verify(text, BB2)

    def test_width_changes_keep_both_tape_halves_in_physical_order(self):
        narrow = ("A", 1, [("01", 1), ("10", 1)], [("10", 1), ("11", 1)])
        wide = ("A", 1, [("1001", 1)], [("1011", 1)])
        self.assertEqual(block_trace.widen(narrow, 2), wide)
        self.assertEqual(block_trace.decrease(wide, 4, 2), narrow)
        # Regrouping before or after the turn must give the same first halt.
        for actions, events in ((2, "R 1 4"), (6, "D 0 1"), (4, "D 1 1"), (2, "R 0 8\nD 1 2")):
            trace = f"BBTRACE1 {BB2} A 2 {actions} 6 4\n{events}\n"
            self.assertEqual(block_trace.verify(trace, BB2), ("6", "4"))

    def test_pop_decisions_and_protected_suffix(self):
        states = [("A", 1, [], [("1", size)]) for size in (1, 2)]
        with self.assertRaisesRegex(block_trace.InvalidTrace, "pop"):
            block_trace.blocksim("1RB1RB_1RZ1RZ", 1)(states, 1)
        with self.assertRaisesRegex(block_trace.InvalidTrace, "protected"):
            block_trace.blocksim("0LA1LA", 1, 1)(states[:1], 1)

    def test_short_traces_against_literal_simulation(self):
        rng = Random(10271)
        rules = ["---"] + [w + move + q for w in "01" for move in "LR" for q in "ABCZ"]
        tested = 0
        for _ in range(96):
            table = "_".join(rng.choice(rules) + rng.choice(rules) for _ in range(3))
            start = rng.choice("ABC")
            ref = run(table, 150, start=start, undefined="1RZ")
            proof = trace_search.propose(table, start, widths=(1, 2, 3), max_actions=150)
            if ref.status == "HALT":
                tested += 1
                self.assertEqual(block_trace.verify(proof, table, start),
                                 (str(ref.steps), str(ref.ones)))
            elif proof:
                steps, _ = block_trace.verify(proof, table, start)
                self.assertGreater(int(steps), 150)
        self.assertGreater(tested, 35)

    def test_budget_exhaustion_is_inconclusive(self):
        with self.assertRaises(block_trace.Limit):
            block_trace.verify(WITNESS, BB2, max_work=1)
        with self.assertRaises(block_trace.Limit):
            block_trace.verify(WITNESS.replace(" 2 2 ", " 4097 2 "), BB2)
        with self.assertRaises(block_trace.Limit):
            block_trace.verify(WITNESS.replace("6", "1" * 8193), BB2)
        for budget in (False, 0, -1):
            with self.assertRaises(block_trace.InvalidTrace):
                block_trace.verify(WITNESS, BB2, max_work=budget)
        self.assertIsNone(trace_search.propose(BB2, max_actions=1))

    def test_cli_independent_replay_and_failure_modes(self):
        def cli(*args, expected=0):
            p = subprocess.run([sys.executable, "-BO", "-m", "bbsolver", *args],
                               capture_output=True, text=True, timeout=30)
            self.assertEqual(p.returncode, expected, (p.stdout, p.stderr))
            self.assertNotIn("Traceback", p.stderr)
            return json.loads(p.stdout) if p.stdout else None

        with TemporaryDirectory() as tmp:
            path = Path(tmp, "proof with spaces.trace")
            discover = ("discover-trace", BB2, "--out", path)
            replay = ("check-trace", BB2, path)
            cli(*discover, "--max-actions", "1", expected=3)
            self.assertFalse(path.exists())
            result = cli(*discover)
            original = path.read_bytes()
            self.assertEqual(result["args"], ["6", "4"])
            self.assertEqual(result["sha256"], hashlib.sha256(original).hexdigest())
            self.assertEqual(cli(*replay)["sha256"], result["sha256"])
            self.assertEqual(cli(*replay, "--max-work", "1", expected=3)["verdict"], "UNKNOWN")
            cli(*discover, expected=2)
            self.assertEqual(path.read_bytes(), original)
            cli(*replay, "--start", "B", expected=1)
            for broken in (b"\xff", original.replace(b" 6 4", b" 7 4")):
                path.write_bytes(broken)
                self.assertEqual(cli(*replay, expected=1)["verdict"], "REJECTED")
