"""Compare the accelerators, literal execution and independent replay."""

import argparse
import unittest
from unittest.mock import patch

from bbsolver import accel, run

BB2 = "1RB1LB_1LA1RZ"
WALK = "1RA1RA"
BOUNCE = "0RB---_0LA---"


class AcceleratedTests(unittest.TestCase):
    def cli(self, table, engine, block, steps):
        parser = argparse.ArgumentParser()
        accel.add_subparser(parser.add_subparsers())
        args = parser.parse_args(["accel", table, engine, "--block", str(block),
                                  "--max-steps", str(steps), "--mem-mib", "16"])
        output = []
        accel.run_cli(args, output.append)
        return output[0]

    def test_first_halt_and_undefined_normalization(self):
        for block, offset in ((1, 0), (4, 3), (9, 0)):
            for table in (BB2, BB2[:-3] + "---"):
                for start in ("A", "B"):
                    with self.subTest(block=block, table=table, start=start):
                        ref = run(table, 6, start=start, undefined="1RZ")
                        sim = accel.PyAccel(table, start, block=block, offset=offset)
                        self.assertEqual(sim.run(max_steps=20),
                                         dict(verdict="HALT", steps=ref.steps, ones=ref.ones))

    def test_cycle_and_cutoff(self):
        # The same loop alternates across two leaves at width 1 and stays
        # entirely inside the initial leaf at width 3.
        for block in (1, 3):
            cycle = self.cli(BOUNCE, "--python", block, 100)
            self.assertEqual((cycle["verdict"], cycle["check"]), ("NH_CYCLER", "replay"))
            self.assertLess(*map(int, cycle["args"]))
            self.assertEqual(cycle["steps_simulated"], cycle["args"][1])
        unfinished = accel.PyAccel(WALK, "A").run(max_steps=1000)
        checked = accel.verify(WALK, "A", unfinished)
        self.assertEqual((checked["verdict"], checked["note"]), ("UNKNOWN", "steps"))

    def test_threshold_between_crossings(self):
        with self.assertRaises(ValueError):
            self.cli(WALK, "--python", 1, 0)
        with self.assertRaises(ValueError):
            accel.PyAccel(WALK, "A").run(max_steps=0)
        with self.assertRaises(ValueError):
            accel.run_accel(WALK, "A", max_steps=0)
        # At width 4 the first crossing takes two steps. At width 1 the
        # third step ends in the middle of a pair of cached crossings.
        for block, limit, end in ((1, 1, 1), (4, 1, 2), (1, 3, 3)):
            result = self.cli(WALK, "--python", block, limit)
            self.assertEqual((result["verdict"], result["steps_simulated"], result["note"]),
                             ("UNKNOWN", str(end), "steps"))

    def test_deadline_on_cached_crossing(self):
        sim = accel.PyAccel(WALK, "A", block=1, offset=0)
        sim.run(max_steps=3)
        with patch.object(accel.time, "monotonic", side_effect=[0, 2]):
            self.assertEqual(sim.run(max_steps=3, seconds=1),
                             dict(verdict="UNKNOWN", steps=1, reason="time"))

    def test_independent_replay_and_unverified_leads(self):
        result = accel.PyAccel(BB2, "A").run(max_steps=20)
        verified = accel.verify(BB2, "A", result, replay_cap=6)
        self.assertEqual((verified["verdict"], verified["check"]), ("HALT", "replay"))
        for seconds, expected in ((0, "none"), (2, "xcheck:agree")):
            lead = accel.verify(BB2, "A", result, replay_cap=5, xcheck_seconds=seconds)
            self.assertEqual((lead["verdict"], lead["check"]), ("HALT_UNVERIFIED", expected))
        with self.assertRaises(RuntimeError):
            accel.verify(BB2, "A", dict(result, steps=7))
        with self.assertRaises(RuntimeError):
            accel.verify(BB2, "A", dict(result, ones=5), replay_cap=5, xcheck_seconds=2)

    @unittest.skipUnless(accel.have_c(), "needs a C compiler")
    def test_native_threshold_and_cycle_clock(self):
        for block, stop in ((1, "1"), (4, "2")):
            result = self.cli(WALK, "--native", block, 1)
            self.assertEqual((result["verdict"], result["steps_simulated"], result["note"]),
                             ("UNKNOWN", stop, "steps"))
        for block in (1, 3):
            cycle = self.cli(BOUNCE, "--native", block, 100)
            self.assertEqual((cycle["verdict"], cycle["check"]), ("NH_CYCLER", "replay"))
            self.assertEqual(cycle["steps_simulated"], cycle["args"][1])

    @unittest.skipUnless(accel.have_c(), "needs a C compiler")
    def test_wide_clock_and_exact_position_at_depth_limit(self):
        for table, direction in ((WALK, 1), ("1LA1LA", -1)):
            for block, offset in ((8, None), (16, 15), (3, 0), (1, 0)):
                for budget, stop in ((10**30, "steps"), (accel.MAX_STEPS, "depth")):
                    with self.subTest(table=table, block=block, budget=budget):
                        res = accel.run_accel(table, "A", mem_mib=16, block=block,
                                              offset=offset, max_steps=budget)
                        self.assertEqual((res["verdict"], res["stats"]["stop"]), ("UNKNOWN", stop))
                        n = res["steps"]
                        self.assertGreater(n, 2**64)
                        self.assertEqual(res["at_stop"]["head"], direction * n)
                        self.assertEqual(res["at_stop"]["ones"], n)

    @unittest.skipUnless(accel.have_c(), "needs a C compiler")
    def test_native_labels(self):
        for table, kind in ((BB2, "HALT"), (BOUNCE, "NH_CYCLER")):
            res = accel.run_accel(table, "A", mem_mib=16, max_steps=100)
            self.assertEqual(res["verdict"], kind)
            self.assertEqual(res["stats"]["steps"], str(res["steps"]))
            for checker in ("py", "c"):
                self.assertEqual(accel.verify(table, "A", res, checker=checker)["check"], "replay")
