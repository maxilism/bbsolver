"""Public API contracts, including agreement with both literal simulators."""

from dataclasses import FrozenInstanceError
import json
import subprocess
import sys
import unittest

from bbsolver import Machine, RunResult, run
from bbsolver.machine import (
    canonicalize_tnf, fill_dead_slots, format_table, parse_table, parse_transition, simulate,
    simulate_traced, verify_strict_tnf,
)

BB2 = "1RB1LB_1LA1RZ"
TERNARY = "2RB---1LZ_---0LZ2RA"
ROWS = '[[[2,"R",1],null,[1,"L","Z"]],[null,[0,"L","Z"],[2,"R",0]]]'


class TestMachine(unittest.TestCase):
    def test_import_and_run_without_optional_dependencies(self):
        # A fresh interpreter avoids mistaking other tests' imports for ours.
        probe = """
import sys
from bbsolver import Machine, RunResult, run
assert run(Machine.from_text("1RZ---"), 1).steps == 1
print(*sorted(set(sys.modules) & {
    "bbsolver._csim", "bbsolver._cbuild", "bbsolver.accel",
    "bbsolver.decide", "bbsolver.__main__", "jax", "numpy",
}))
"""
        observed = subprocess.check_output(
            [sys.executable, "-B", "-c", probe],
            text=True,
        )
        self.assertEqual(observed.split(), [])

    def test_json_compact_and_immutable_rows(self):
        rows = json.loads(ROWS)
        m = Machine(rows)
        rows[0][0][0] = 0
        self.assertEqual(m, Machine.from_text(ROWS))
        self.assertEqual(m, Machine.from_text(TERNARY + "\n"))
        self.assertEqual((m.states, m.symbols), (2, 3))
        self.assertEqual(m.table[0], ((2, 1, 1), None, (1, -1, -1)))
        self.assertEqual(m.to_text(), TERNARY)
        self.assertEqual(m.to_text(compact=False), ROWS)
        with self.assertRaises(FrozenInstanceError):
            m.table = ()
        with self.assertRaises(TypeError):
            m.table[0][0] = None

    def test_extended_labels_and_large_table_format(self):
        compact = "_".join(["1R[51]---"] + ["------"] * 50 + ["0LZ---"])
        m = Machine.from_text(compact)
        self.assertEqual(m.states, 52)
        self.assertEqual(json.loads(m.to_text())[0][0], [1, "R", 51])
        self.assertEqual(m, Machine.from_text(m.to_text()))
        self.assertEqual(m.to_text(compact=True), compact)
        end = run(m, 1)
        self.assertEqual((end.status, end.state, end.state_index), ("STEP_LIMIT", "[51]", 51))
        self.assertEqual(run(m, 1, start="[51]"), run(m, 1, start=51))

    def test_reject_invalid_notation_and_json(self):
        for code in ("", "1RZ", "2RA---", "1RB---", "1R[0]---", "------_---------",
                     "[]", '[[[true,"L",0],null]]', '[[[1,"R",1],null]]'):
            with self.subTest(code=code), self.assertRaises(ValueError):
                Machine.from_text(code)

    def test_compact_rows_and_individual_instructions_agree(self):
        suffix = "_------" * 51
        self.assertIsNone(parse_transition("---", 52, 2))
        for token in ("---", "1LZ", "0RA", "1Lz", "0R[51]"):
            with self.subTest(token=token):
                row = parse_table("---" + token + suffix)[0]
                self.assertEqual(row, [None, parse_transition(token, 52, 2)])
        for token in ("1R[52]", "2LA", "1L[051]", "1L[5\u0661]", "\uff11LZ", "0RA!", "0RZ\n"):
            with self.subTest(token=token):
                with self.assertRaises(ValueError):
                    parse_transition(token, 52, 2)
                with self.assertRaises(ValueError):
                    parse_table("---" + token + suffix)
        for code in ("---", "---" * 11, "------_---------"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                parse_table(code)

    def test_raw_tables_require_valid_integer_transitions(self):
        for tr in ((1, 0, -1), (1, True, -1), (1, 1, -1.0), (1, 1, -2),
                   (1, 1, 1), (2, 1, 0), (False, 1, 0)):
            table = [[None, tr]]
            with self.subTest(transition=tr):
                with self.assertRaises(ValueError):
                    format_table(table)
                with self.assertRaises(ValueError):
                    simulate(table, 1)
                with self.assertRaises(ValueError):
                    fill_dead_slots("------", tr, preserve_halts=False)

    def test_first_visit_order_and_mirroring(self):
        table = Machine("2LC------_0RZ------_1LB------").table
        order = verify_strict_tnf(table)
        violation = {"step": 0, "expected": 1, "got": 2}
        self.assertEqual(order["state_order_violation"], violation)
        self.assertEqual(order["symbol_order_violation"], violation)
        canonical = canonicalize_tnf(table)
        self.assertTrue(canonical["mirrored"])
        self.assertEqual(canonical["state_order"], [0, 2, 1])
        self.assertEqual(canonical["symbol_order"], [0, 2, 1])
        self.assertEqual(canonical["table"], "1RB------_2RC------_0LZ------")
        self.assertTrue(canonical["strict_tnf"])
        prefix = verify_strict_tnf(canonical["table"], max_steps=1)
        self.assertTrue(prefix["prefix_ok"])
        self.assertFalse(prefix["ok"])
        self.assertEqual(prefix["unvisited_states"], [2])


class TestRun(unittest.TestCase):
    def test_result_and_step_limit(self):
        end = run(BB2, steps=6)
        self.assertIsInstance(end, RunResult)
        expected = dict(status="HALT", state="Z", state_index=-1, head=0,
                        steps=6, ones=4, nonblank=4, halt_kind="explicit")
        self.assertEqual(json.loads(json.dumps(end.to_dict())), expected)
        end.to_dict()["status"] = "changed"
        self.assertEqual(end.to_dict(), expected)
        with self.assertRaises(FrozenInstanceError):
            end.steps = 0
        before = run(BB2, 5)
        self.assertEqual((before.status, before.halt_kind, before.state), ("STEP_LIMIT", None, "B"))

    def test_undefined_probe_precedes_budget_check(self):
        m = Machine.from_text("1RB---_---1LA")
        self.assertEqual(run(m, 0, start="B").status, "UNDEFINED")
        self.assertEqual(run(m, 0, start="B", undefined="1RZ").status, "STEP_LIMIT")
        at = run(m, 1)
        self.assertEqual((at.status, at.steps, at.head, at.state, at.halt_kind),
                         ("UNDEFINED", 1, 1, "B", None))
        self.assertEqual(run(m, 2), at)
        self.assertEqual(run(m, 1, undefined="1RZ").status, "STEP_LIMIT")
        normalized = run(m, 2, undefined="1RZ")
        self.assertEqual(normalized, RunResult("HALT", 2, "Z", -1, 2, 2, 2, "normalized"))
        self.assertEqual(run(m, 1), at)

    def test_normalization_retains_explicit_halt_and_counts(self):
        m = Machine.from_text("---1RZ---")
        explicit = run(m, 1, tape="1", undefined="1RZ")
        normalized = run(m, 1, tape="2", undefined="1RZ")
        self.assertEqual(explicit, RunResult("HALT", 1, "Z", -1, 1, 1, 1, "explicit"))
        self.assertEqual(normalized, RunResult("HALT", 1, "Z", -1, 1, 1, 1, "normalized"))
        self.assertEqual(run("0LZ---", 1, undefined="1RZ").head, -1)

    def test_absolute_head_and_symbol_counts(self):
        self.assertEqual(run(ROWS, 2, tape="12", head=-1),
                         RunResult("HALT", 2, "Z", -1, -1, 0, 2, "explicit"))
        self.assertEqual(run(TERNARY, 1, tape="12", start="B"),
                         RunResult("HALT", 1, "Z", -1, -1, 0, 1, "explicit"))
        self.assertEqual(run(TERNARY, 1, tape="12", head=1).ones, 2)
        self.assertEqual(run("0LZ---", 1, head=10**30).head, 10**30 - 1)

    def test_invalid_run_arguments(self):
        for args in ({"steps": -1}, {"steps": True}, {"head": 0.5}, {"head": False},
                     {"start": True}, {"start": -1}, {"start": "Z"}, {"start": "[0]"},
                     {"start": "C", "undefined": "1RZ"}, {"tape": "2"}, {"tape": "1 0"},
                     {"undefined": "halt"}, {"fast": True, "steps": 2**63},
                     {"fast": True, "head": 2**64}):
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                run(BB2, **({"steps": 3} | args))
        with self.assertRaises(TypeError):
            run(parse_table(BB2), 1)
        with self.assertRaises(TypeError):
            run(BB2, 1, tape=[1, 0])
        with self.assertRaises(TypeError):
            run(BB2, 1, fast="auto")

    def test_raw_simulators_check_arguments_before_stepping(self):
        table = Machine("1RZ---").table
        for engine in (simulate, simulate_traced):
            for args in ({"steps": 0.5}, {"steps": True}, {"head": False},
                         {"head": 0.25}, {"start": False}, {"word": "2"}):
                with self.subTest(engine=engine.__name__, args=args), self.assertRaises((TypeError, ValueError)):
                    engine(table, **({"steps": 1} | args))
            with self.assertRaises(TypeError):
                engine(table, 1, word=["0"])

    def compare_reference(self, fast):
        # Use the ordinary filled table as an independent normalization control.
        cases = [
            (BB2, "", 0, 0), (TERNARY, "120", -1, 0), (TERNARY, "121", 1, 1),
            ("1RB1RZ_---1LA", "", 0, 0), ("1RB1RZ_---1LA", "1", 0, 0),
            ("---2RB1LA_---1RZ0LA", "2", 0, 1), ("---1RZ", "", 8, 0),
            ("9RZ" + "---" * 9, "0913", 3, 0),
        ]
        for code, tape, head, start in cases:
            raw = parse_table(code)
            filled = fill_dead_slots(raw, "1RZ", preserve_halts=False)
            for policy, table in (("stop", raw), ("1RZ", filled)):
                for steps in (0, 1, 2, 5, 6, 40):
                    with self.subTest(code=code, policy=policy, steps=steps, fast=fast):
                        ref = simulate(table, steps, word=tape, head=head, start=start)
                        out = run(code, steps, tape=tape, head=head, start=start,
                                  undefined=policy, fast=fast).to_dict()
                        self.assertEqual({k: out[k] for k in ref}, ref)

    def test_reference(self):
        self.compare_reference(False)

    def test_optional_compiled_backend(self):
        from bbsolver import _csim
        if not _csim.available():
            self.skipTest("optional simulator needs a C compiler")
        self.compare_reference(True)


if __name__ == "__main__":
    unittest.main()
