"""Terminal formatting, explicit overrides and the meaning of bounded results."""

import argparse
from contextlib import redirect_stderr
import io
import unittest

from bbsolver import accel, run
from bbsolver.cli import emit
from bbsolver.cli.batch import _row
from bbsolver.cli.display import add_format_flags, step_count, use_human
from bbsolver.cli.literal import _summary


class Terminal(io.StringIO):
    def isatty(self):
        return True


class OutputChoice(unittest.TestCase):
    def test_destination_and_overrides(self):
        for redirected in ("JSON", "JSON Lines", "TSV"):
            parser = argparse.ArgumentParser()
            add_format_flags(parser, redirected=redirected)
            defaults = parser.parse_args([])
            self.assertTrue(use_human(defaults, Terminal(), emit=emit))
            self.assertFalse(use_human(defaults, io.StringIO()))
            self.assertFalse(use_human(defaults, Terminal(), emit=[].append))
            self.assertTrue(use_human(parser.parse_args(["--human"]), io.StringIO()))
            self.assertFalse(use_human(parser.parse_args(["--json"]), Terminal()))
            if redirected == "TSV":
                self.assertFalse(use_human(parser.parse_args(["--tsv"]), Terminal()))
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ex:
                parser.parse_args(["--human", "--json"])
            self.assertEqual(ex.exception.code, 2)

    def test_step_count(self):
        self.assertEqual(step_count(0), "0 steps")
        self.assertEqual(step_count(1), "1 step")
        self.assertEqual(step_count(10**9 + 3), "1,000,000,003 steps")


class Observations(unittest.TestCase):
    def test_start_and_final_coordinates(self):
        args = argparse.Namespace(tape="12", start="B", head=-1, undefined="stop")
        end = run("---------_2LZ------", 1, **vars(args))
        text = _summary(args, end, "python")
        self.assertIn("explicit halt", text)
        self.assertIn("head -2", text)
        self.assertIn("ones 1", text)
        self.assertIn("nonblank 3", text)
        self.assertIn("state B", text)
        self.assertIn("head -1", text)
        self.assertIn("tape 12", text)

    def test_one_line_per_batch_record(self):
        machine = "1LB---_------"
        for steps, policy, detail in [(0, "stop", "open"), (1, "stop", "UNDEFINED"),
                                      (2, "1RZ", "normalized 1RZ")]:
            end = run(machine, steps, undefined=policy)
            text = _row(9, "python", end)
            self.assertEqual(text.splitlines(), [text])
            for field in ("9", end.status, detail, "python", f"head {end.head}"):
                self.assertIn(field, text)

    def test_exceeding_a_crossing_threshold(self):
        args = argparse.Namespace(start="A", max_steps=1, seconds=30)
        table = "1RA1RA"
        result = accel.PyAccel(table, "A", block=4, offset=2).run(max_steps=1)
        checked = accel.verify(table, "A", result, checker="py")
        text = accel._accel_summary(args, result, checked, "python", 0)
        for phrase in ("UNKNOWN", "2 steps", "1-step threshold", "block crossing", "open"):
            self.assertIn(phrase, text)

    def test_agreement_beyond_the_cap_is_a_lead(self):
        args = argparse.Namespace(start="A", max_steps=None, replay_cap=1)
        table = "1RB---_1LZ---"
        result = accel.PyAccel(table, "A").run()
        claim = accel.verify(table, "A", result, checker="py", replay_cap=1, xcheck_seconds=2)
        text = accel._accel_summary(args, result, claim, "c", 0.01)
        for phrase in ("HALT_UNVERIFIED", "replay cap of 1 step", "agrees", "Lead only"):
            self.assertIn(phrase, text)
        self.assertNotIn("confirmed", text)

    def test_unknown_distinguishes_the_budget_that_ran_out(self):
        args = argparse.Namespace(start="A", max_steps=None, seconds=2, mem_mib=16)
        for reason, detail in (("time", "--seconds"), ("memory", "16 MiB"), ("depth", "block depth")):
            result = {"verdict": "UNKNOWN", "steps": 900, "reason": reason}
            claim = accel.verify("1RA1RA", "A", result)
            text = accel._accel_summary(args, result, claim, "c", 2)
            self.assertIn(detail, text)
            self.assertIn("open", text)


if __name__ == "__main__":
    unittest.main()
