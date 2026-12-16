"""Check live word boundaries, the full tape and the costs of nested repetitions."""

import json
import unittest
from unittest.mock import patch

from bbsolver import Machine, nested
from bbsolver.labels import state_index, state_label


EMPTY = "0LB---_0RZ---"
MERGE = "1RB---_1LC---_---1RZ"
MISSING = "1RB---_------"
DOUBLE_SWEEP = "1RD1RC_0RA1LB_---1RA_1LB---"


def line(row):
    return json.dumps(row, separators=(",", ":")) + "\n"


def literal(table, start, steps):
    rules = Machine(table).table
    q, head, marks = state_index(start), 0, {}
    for _ in range(steps):
        w, d, q = rules[q][marks.get(head, 0)]
        if q < 0:
            raise ValueError("terminal in reference")
        if w:
            marks[head] = w
        else:
            marks.pop(head, None)
        head += d
    return state_label(q), head, marks.get(head, 0), marks


def wide_table(m, direction):
    def move(w, d, q):
        return str(w) + ("R" if d*direction == 1 else "L") + q

    rows = [["---"] * m for _ in range(129)]
    rows[128][0] = move(m-1, 1, "[51]")
    rows[51][0] = move(1, -1, "a")
    rows[25][m-1] = move(m-2, -1, "B")
    rows[1][0] = move(m-1, 1, "[127]")
    rows[127][m-2] = move(m-1, 1, "Z")
    return "_".join("".join(row) for row in rows)


def shrinking_sweep(n, period):
    # Write 1^n 2, then convert the last 1 to a 2 on each sweep.
    # The outward scan cycles through period states. The return
    # always reaches the same fresh blank in A, regardless of phase.
    turn = state_label(period + 1)
    rows = ["0RB1LA---"]
    for i in range(period):
        successor = state_label(1 + (i + 1) % period)
        rows.append(f"---1R{successor}2L{turn}")
    rows.append("1RZ2LA---")
    start = state_label(len(rows))
    rows.extend(f"1R{state_label(i+1)}------" for i in range(len(rows), len(rows)+n))
    rows.append("2LA------")
    return "_".join(rows), start, turn


class PrefixTests(unittest.TestCase):
    def test_full_tape_at_maximum_width_and_large_states(self):
        for symbols in range(2, 11):
            for sign in (-1, 1):
                table = wide_table(symbols, sign)
                for width in (1, 2, 64 // (symbols - 1).bit_length()):
                    r = nested.discover_prefix(table, start="[128]", width=width)
                    self.assertEqual(r.verdict, "PREFIX")
                    expanded = "".join(w*n for w, n in r.runs)
                    tape = {r.origin+i: int(d) for i, d in enumerate(expanded) if d != "0"}
                    self.assertEqual((r.state, r.head, r.read, tape),
                                     literal(table, "[128]", r.steps))
                    self.assertEqual((r.ones, r.nonblank), (list(tape.values()).count(1), len(tape)))
                    self.assertEqual(nested.check_prefix(table, r.certificate, start="[128]"), r)
        r = nested.discover_prefix(wide_table(10, 1), start="[128]")
        self.assertEqual((r.state, r.read, r.next_kind, r.runs),
                         ("[127]", 8, "explicit", (("9", 1), ("8", 1), ("1", 1))))

    def test_current_read_is_distinct_from_a_terminal_observation(self):
        for table, policy, next_kind, status, kind, steps in (
            (MISSING, "stop", "undefined", "UNDEFINED", "undefined", 1),
            (MISSING, "1RZ", "undefined", "HALT", "normalized", 2),
            (MERGE, "stop", "explicit", "HALT", "explicit", 3),
        ):
            prefix = nested.discover_prefix(table, undefined=policy)
            end = nested.discover(table, undefined=policy)
            self.assertEqual((prefix.verdict, prefix.next_kind), ("PREFIX", next_kind))
            self.assertEqual((end.verdict, end.kind, end.steps), (status, kind, steps))
            self.assertEqual(nested.check_prefix(table, end.certificate,
                                                 undefined=policy).verdict, "REJECTED")
            # A changed clock or tag cannot turn the terminal action into a live one.
            forged = json.loads(prefix.certificate)
            forged[6] = json.loads(end.certificate)[6]
            self.assertEqual(nested.check_prefix(table, line(forged), undefined=policy).verdict,
                             "REJECTED")
            other = "stop" if policy == "1RZ" else "1RZ"
            self.assertEqual(nested.check_prefix(table, prefix.certificate,
                                                 undefined=other).verdict, "REJECTED")

    def test_positive_progress_and_no_trimming_in_check(self):
        for table, width in (("------", 1), ("1RZ---", 1), ("0RB---_0LA---", 2),
                             ("1RA---", 1), (MISSING, 2)):
            r = nested.discover_prefix(table, width=width, max_actions=10, max_steps=10)
            self.assertEqual((r.verdict, r.certificate), ("UNKNOWN", None))
        machine = "0RB---_0LA---"
        # The first return approaches A from the opposite direction.
        r = nested.discover_prefix(machine, max_actions=20, max_steps=3)
        self.assertEqual((r.verdict, r.steps, r.runs, r.origin), ("PREFIX", 20, (), 0))
        row = json.loads(r.certificate)
        row[6].append([1, 2])
        self.assertEqual(nested.check_prefix(machine, line(row)).verdict, "REJECTED")
        for program in ([], [[0]], [[False]], [[1, 2]], [[1]]*65537):
            row[6] = program
            self.assertEqual(nested.check_prefix(machine, line(row)).verdict, "REJECTED")
        with patch("bbsolver._nested_search.propose_prefix", return_value=[[1]]):
            self.assertEqual(nested.discover_prefix("------").verdict, "UNKNOWN")

    def test_coalescing_empty_tape_and_invalid_display(self):
        empty = nested.discover_prefix(EMPTY)
        self.assertEqual((empty.origin, empty.head, empty.runs), (0, -1, ()))
        row = json.loads(empty.certificate)
        row[5][5] = -1
        self.assertEqual(nested.check_prefix(EMPTY, line(row)).verdict, "REJECTED")
        r = nested.discover_prefix(MERGE)
        self.assertEqual((r.origin, r.runs, r.read), (0, (("1", 2),), 1))
        for runs in ([], [["1", 1], ["1", 1]], [["1", 2], ["0", 1]], [["0", 1], ["1", 1]],
                     [["2", 2]], [["11", 1]], [[1, 2]], [["1", True]], [["1", 0]],
                     [["1", 1 << 47]], ["1", 2], [["1"]]):
            row = json.loads(r.certificate)
            row[5][6] = runs
            self.assertEqual(nested.check_prefix(MERGE, line(row)).verdict, "REJECTED")

    def test_exterior_blanks_at_the_head_cut(self):
        for direction in "LR":
            for digits in ("0090000", "0000000", "0090900"):
                table = "_".join(w + direction + chr(66+i) + "---"*9
                                 for i, w in enumerate(digits)) + "_" + "---"*10
                for width in (1, 2, 3):
                    r = nested.discover_prefix(table, width=width)
                    self.assertEqual(r.verdict, "PREFIX")
                    self.assertEqual(nested.check_prefix(table, r.certificate), r)
                    state, head, read, tape = literal(table, "A", r.steps)
                    self.assertEqual((r.state, r.head, r.read), (state, head, read))
                    self.assertEqual(r.origin, min(tape, default=0) // width * width)
                    cells = "".join(w*n for w, n in r.runs)
                    self.assertEqual({r.origin+i: int(s) for i, s in enumerate(cells) if s != "0"},
                                     tape)
                    row = json.loads(r.certificate)
                    extra = ["0"*width, 1]
                    if direction == "L":
                        row[5][5] -= width
                        row[5][6].insert(0, extra)
                    else:
                        row[5][6].append(extra)
                    self.assertEqual(nested.check_prefix(table, line(row)).verdict, "REJECTED")

    def test_malformed_prefix_and_binding(self):
        r = nested.discover_prefix(MERGE)
        for bad in (None, 0, [], b"bad", r.certificate[:-1], r.certificate + "\n",
                    r.certificate.replace("NESTP1", "NEST1"), r.certificate.replace("1RB", "1ＲB"),
                    "[]\n", "{}\n", "NaN\n", "["*5000 + "]"*5000, " "*(nested.MAX_BYTES+1)):
            self.assertEqual(nested.check_prefix(MERGE, bad).verdict, "REJECTED")
        for table, options in ((MERGE, dict(start="B")), (MERGE.replace("1RZ","1LZ"), {})):
            self.assertEqual(nested.check_prefix(table, r.certificate, **options).verdict, "REJECTED")
        for j, new in ((0, 0), (0, True), (1, "Z"), (2, 5), (3, -1), (4, 3), (5, 1)):
            row = json.loads(r.certificate)
            row[5][j] = new
            self.assertEqual(nested.check_prefix(MERGE, line(row)).verdict, "REJECTED")


class NestedTests(unittest.TestCase):
    def test_discover_shrinking_sweeps_in_groups(self):
        n = 64
        # Setup costs 2n+1, each sweep over k ones costs 2k+2, then 3 to halt.
        steps = n*n + 5*n + 4
        for period in (2, 3, 4):
            with self.subTest(period=period):
                table, start, turn = shrinking_sweep(n, period)
                self.assertEqual(literal(table, start, steps-1),
                                 (turn, -1, 0, {i: 2 for i in range(n+1)}))
                r = nested.discover(table, start=start, max_actions=640)
                self.assertEqual((r.verdict, r.slot, r.steps, r.ones, r.nonblank, r.head),
                                 ("HALT", turn + "0", steps, 1, n+2, 0))
                self.assertEqual(nested.check(table, r.certificate, start=start), r)
                row = json.loads(r.certificate)
                body = next(op[2] for op in row[6] if op[0] == "N")
                inner = [term for term in body if len(term) == 3]
                self.assertEqual(len(inner), period)
                inner[1][2] += 1
                self.assertEqual(nested.check(table, line(row), start=start).verdict, "REJECTED")

    def test_group_after_flat_repeats(self):
        # Doubling passes use up the initial search at fresh blanks.
        # Four states then scan the ones, removing two per return.
        k = 30
        rows = ["0RB1LA------", "2LD1RC2LD---", "2LD1RI2LD---", "1RZ2LK------",
                "0LF1RE---1RE", "0RH3RG1RE3LF", "3LF------3RG", "2LA------1RH",
                "2LD1RJ2LD---", "2LD1RB2LD---", "---2LA------"]
        rows.extend(f"2R{state_label(i+12)}---------" for i in range(k))
        table = "_".join([*rows, "1RE---------"])
        r = nested.discover(table, start="L", max_actions=5000)
        self.assertEqual((r.verdict, r.steps, r.head, r.ones, r.nonblank),
                         ("HALT", 21521201419327810280, 0, 1, 1 << 32))
        self.assertEqual(nested.check(table, r.certificate, start="L"), r)

    def test_discover_growing_double_sweep(self):
        # At the fresh blank n returns have completed, plus 2n steps outward.
        r = nested.discover_prefix(DOUBLE_SWEEP, max_actions=128)
        self.assertEqual((r.verdict, r.nested, r.state, r.read), ("PREFIX", 1, "A", 0))
        n = r.ones // 2
        self.assertGreater(n, 128)
        self.assertEqual((r.steps, r.head, r.origin, r.runs),
                         (2*n*(n+1) + 2*n, 2*n, 0, (("1", 2*n),)))
        self.assertEqual(nested.check_prefix(DOUBLE_SWEEP, r.certificate), r)
        self.assertEqual(nested.discover(DOUBLE_SWEEP, max_actions=128).verdict, "UNKNOWN")

    def test_exact_clock_for_a_growing_double_sweep(self):
        # Each sweep adds two marks and returns to the first. States A
        # and C alternate on the way out, and B crosses the run in bulk
        # on the way back. Sweep n takes 4n steps, giving 1^(2n) at
        # time 2n(n+1) after n returns.
        table = DOUBLE_SWEEP
        for n in (6, 8, 10**10):
            steps = 2 * n * (n + 1)
            if n < 10:
                self.assertEqual(literal(table, "A", steps),
                                 ("A", 0, 1, {i: 1 for i in range(2*n)}))
            end = [steps, "A", 0, 2*n, 2*n, 0, [["1", 2*n]]]
            # After the first 18 actions cover three sweeps, each new
            # pair of marks adds one inner traversal to the next sweep.
            program = [[18], ["N", n - 3, [[2], [2, 1, 1], [6]]]]
            row = ["NESTP1", table, "A", "stop", 1, end, program]
            result = nested.check_prefix(table, line(row))
            self.assertEqual((result.verdict, result.steps, result.nested), ("PREFIX", steps, 1))
            self.assertEqual(result.to_dict()["steps"], str(steps))
            for budget in (dict(max_actions=result.actions-1), dict(max_steps=result.probes-1)):
                self.assertEqual(nested.check_prefix(table, line(row), **budget).verdict, "UNKNOWN")
            for target, idx in ((end, 0), (program[1], 1), (program[1][2][1], 2)):
                target[idx] += 1
                self.assertEqual(nested.check_prefix(table, line(row)).verdict, "REJECTED")
                target[idx] -= 1

    def test_exact_terminal_action_and_untrusted_program(self):
        for table in ("1RZ---", "------"):
            answer = nested.discover(table, max_actions=1, max_steps=1)
            self.assertEqual(answer.steps, int(table[0] == "1"))
            self.assertEqual(nested.check(table, answer.certificate), answer)
            row = json.loads(answer.certificate)
            for program in ([[2]], [[1], [1]], [[1, 2]], [["N", 3, [[1, 1, 0]]]]):
                row[6] = program
                self.assertEqual(nested.check(table, line(row)).verdict, "REJECTED")
        with patch("bbsolver._nested_search.propose", return_value=[[1]]):
            result = nested.discover(MERGE)
            self.assertEqual((result.verdict, result.certificate), ("UNKNOWN", None))
