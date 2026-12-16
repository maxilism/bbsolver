"""Exercise symbolic windows on the full Machine alphabet and label ranges."""
import json
import subprocess
import sys
import unittest
from unittest import mock

from bbsolver import Machine, symrun


def wide_machine():
    rows = [[None] * 3 for _ in range(52)]
    rows[0][0] = [2, "R", 51]
    rows[51][2] = [1, "R", 25]
    rows[25][1] = [2, "R", 50]
    rows[50][2] = [2, "R", 51]
    return Machine(rows)


class TestSymbolicDigits(unittest.TestCase):
    def check_rule(self, source, lhs, expected, instances):
        kind, q, win, hp = symrun.sym_run(symrun.parse_tm(source), lhs)
        self.assertEqual((kind, q, symrun.show(win), hp), expected)
        self.assertEqual(symrun.replay_rule(source, lhs, max_n=3), (True, instances, None))

    def test_every_last_column_is_executed(self):
        for digit in range(1, 10):
            with self.subTest(digit=digit):
                table = f"{digit}RA" + "---" * (digit - 1) + "0RA"
                self.check_rule(table, f"[A] 0 {digit}", ("R", "A", f"{digit}^(1) 0", None), 1)

    def test_sweeping_digits_in_both_directions_and_reusing_a_length(self):
        self.check_rule("2RA0RA2RA", "[A] 0 2^N 1", ("R", "A", "2^(N+1) 0", None), 4)
        self.check_rule("2LA0LA2LA", "1 2^N [A] 0", ("L", "A", "0 2^(N+1)", None), 4)
        self.check_rule("0RA2RA2RA", "[A] 1 2^K 0^M 2^K 2",
                        ("R", "A", "2^(K+1) 0^(M) 2^(K+1)", None), 16)
        self.check_rule("0RA2RA2RA", "[A] 0 0^X 2^X", ("R", "A", "0^(X+1) 2^(X)", None), 4)
        self.check_rule("9RA" + "---" * 8 + "9RA", "[A] 0 9^N 9",
                        ("R", "A", "9^(N+2)", None), 4)

    def test_only_an_unchanged_same_state_sweep_is_allowed(self):
        for table in ("2RA1RA0RA", "2RA1RA2LA", "2RA1RA---", "2RA1RA2RB_---------"):
            with self.subTest(table=table), self.assertRaisesRegex(ValueError, "sweep"):
                symrun.sym_run(symrun.parse_tm(table), "[A] 0 2^N")

    def test_live_labels_and_json_round_trip(self):
        machine = wide_machine()
        for source in (machine, machine.to_text(compact=True), machine.to_text(), json.loads(machine.to_text())):
            with self.subTest(source_type=type(source)):
                self.check_rule(source, "[A] 0 2 1 2", ("R", "[51]", "2^(1) 1^(1) 2^(2)", None), 1)
                self.check_rule(source, "[51] 2", ("R", "a", "1^(1)", None), 1)
                self.check_rule(source, "[a] 1", ("R", "z", "2^(1)", None), 1)
                self.check_rule(source, "[z] 2", ("R", "[51]", "2^(1)", None), 1)
        self.assertEqual(symrun.parse_cfg("[51] 2^2"), ("[51]", [], 2, [[2, 1]]))

    def test_halt_preserves_the_probe_and_replay_checks_its_position(self):
        lhs = "2^K [A] 0 2^N 1 2"
        for table in ("2RA---2RA", "2RA2LZ2RA"):
            self.check_rule(table, lhs, ("HALT", "A", "2^(K+N+1) 1^(1) 2^(1)", 3), 16)
        kind, q, win, hp = symrun.sym_run(symrun.parse_tm(table), lhs)
        with mock.patch.object(symrun, "sym_run", return_value=(kind, q, win, hp + 1)):
            ok, attempts, bad = symrun.replay_rule(table, lhs)
        self.assertFalse(ok)
        self.assertEqual((attempts, bad["got"]), (1, ("HALT", "A", 1)))

    def test_replay_uses_literal_machine_rows(self):
        table = "2RA0RA2RA"
        tm = symrun.parse_tm(table)
        tm["A", 2] = (1, 1, "A")
        with mock.patch.object(symrun, "parse_tm", return_value=tm):
            ok, attempts, bad = symrun.replay_rule(table, "[A] 2")
        self.assertFalse(ok)
        self.assertEqual((attempts, bad["tape"]), (1, "2"))

    def test_concrete_simulators_preserve_nonbinary_runs(self):
        tm, cfg = symrun.parse_tm("2RA---2RA"), "[A] 0 2^3 1"
        kind, steps, q, tape, pos = symrun.plain_run(tm, cfg, lambda *_: False, 10)
        self.assertEqual((kind, steps, q, pos, tape[pos]), ("HALT", 5, "A", 4, 1))
        sim = symrun.RSim(tm, cfg)
        self.assertEqual([sim.step() for _ in range(3)], [True, True, False])
        self.assertEqual((sim.steps, sim.q, sim.cur), (steps, q, tape[pos]))
        self.assertEqual(sim.left_runs(), [[2, 4]])
        self.assertEqual(symrun.tape_runs(tape, pos), sim.left_runs())
        self.assertEqual(symrun.tape_runs({-2: 2, 0: 1}, 1), [[2, 1], [0, 1], [1, 1]])
        large = symrun.RSim(tm, f"[A] 2^{10**30} 1")
        self.assertTrue(large.step())
        self.assertEqual((large.steps, large.cur), (10**30, 1))
        self.assertIsNone(symrun.RSim(symrun.parse_tm("0RA---2RA"), "[A] 0").step())

    def test_invalid_tables_labels_and_tokens(self):
        for table in ("2RA0RA", "1RA0RA2RX", "1RA0RA_1RA0RA2RA", "1RA0RAx",
                      "0RA" * 11, "1RA0R[51]", "[[null,null],[null]]"):
            with self.subTest(table=table), self.assertRaises(ValueError):
                symrun.parse_tm(table)
        tm = symrun.parse_tm(wide_machine())
        for lhs in ("", "0", "0 [A]", "[A] [B] 1", "[Z] 1", "[25] 0", "[0] 0",
                    "[051] 0", "[52] 0", "[[51]] 0", "[A] 01", "[A] 1 3", "3^N [A] 1",
                    "[A] 2^N", "[A] 1 2^", "[A] 1 2^7", "[A] 1 2^N+1", "[A] 1 2^^N"):
            with self.subTest(lhs=lhs), self.assertRaises(ValueError):
                symrun.sym_run(tm, lhs)
        for cfg in ("[A] 2^0", "[A] 2^K", "[A] 0 [A] 1", "3^0 [A] 2", "[Z] 2"):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                symrun.RSim(tm, cfg)

    def test_limits_and_last_permitted_step(self):
        table, lhs = "2RA---2RA", "[A] 0 2^N"
        tm = symrun.parse_tm(table)
        self.assertEqual(symrun.sym_run(tm, lhs, max_steps=1)[0], "R")
        self.assertEqual(symrun.replay_rule(table, lhs, max_n=0, max_steps=1), (True, 1, None))
        # The literal budget runs out on the second assignment, so even
        # this enormous bound should require only two concrete trials.
        ok, attempts, bad = symrun.replay_rule(table, lhs, max_n=10**40, max_steps=1)
        self.assertFalse(ok)
        self.assertEqual((attempts, bad["got"], bad["values"]), (2, None, {"N": 1}))
        with self.assertRaisesRegex(ValueError, "step limit"):
            symrun.sym_run(tm, "[A] 0 2", max_steps=1)
        for value in (-1, True, 2.5):
            with self.subTest(max_n=value), self.assertRaises(ValueError):
                symrun.replay_rule(table, lhs, max_n=value)
        for value in (-1, 0, False, 2.5):
            with self.subTest(steps=value), self.assertRaises(ValueError):
                symrun.sym_run(tm, lhs, max_steps=value)

    def test_cli(self):
        cmd = [sys.executable, "-m", "bbsolver", "sym-run", wide_machine().to_text()]
        p = subprocess.run(cmd + ["[51] 2"], capture_output=True, text=True, check=True)
        result = json.loads(p.stdout)
        self.assertEqual((result["state"], result["window"], result["replay_ok"]), ("a", "1^(1)", True))
        for args in (["[A] 2 3"], ["[51] 2", "--max-n", "-1"]):
            p = subprocess.run(cmd + args, capture_output=True, text=True)
            self.assertEqual((p.returncode, p.stdout), (2, ""))
            self.assertNotIn("Traceback", p.stderr)


if __name__ == "__main__":
    unittest.main()
