"""Exercise active tape symbols, variable-width state labels and exact replay."""

import json
import unittest

from bbsolver import Machine, countdown, run
from bbsolver.labels import HALT, state_index, state_label
from bbsolver.machine import simulate_traced


def launch(core, word):
    """Write a nonzero word on blank tape, rewind and enter A at its left end."""
    rows = core.split("_")
    width = Machine(core).symbols
    first = state_label(len(rows))
    rewind = state_label(len(rows) + len(word))
    for i, digit in enumerate(word):
        direction = "L" if i == len(word)-1 else "R"
        rows.append(digit + direction + state_label(len(rows)+1) + "---"*(width-1))
    rows.append("0RA" + "".join(f"{s}L{rewind}" for s in range(1, width)))
    return "_".join(rows), first


def counter(stop="1RZ", wide=False):
    # With X=2, Y=1 and H=3, A reaches the 4 after six binary places turn over.
    core = ["---1RA2RA1LB"+stop, "2LC3LB2LB------", "0RA------------"]
    tail = ""
    if wide:
        core = [row + "---"*5 for row in core]
        tail = "567899"  # The rewind also reads symbol 9.
    return launch("_".join(core), "2"+"1"*6+"34"+tail)


def rename(table, start, symbols, states, mirror=False):
    """Relabel reads and writes together, leaving unused state rows empty."""
    machine = Machine(table)
    names = [states.get(q, q) for q in range(machine.states)]
    rows = [[None]*machine.symbols for _ in range(max(names)+1)]
    for q, row in enumerate(machine.table):
        for s, op in enumerate(row):
            if op is not None:
                w, d, nxt = op
                move = "L" if (d < 0) != mirror else "R"
                rows[names[q]][symbols[s]] = [symbols[w], move, "Z" if nxt == HALT else names[nxt]]
    return Machine(rows).to_text(compact=True), state_label(names[state_index(start)])


def encode(obj):
    return json.dumps(obj, separators=(",", ":")) + "\n"


class CountdownAlphabetTests(unittest.TestCase):
    def assert_frontier(self, table, start, frontier):
        tape = simulate_traced(Machine(table).table, frontier.steps, start=state_index(start))
        word = frontier.word*frontier.copies + frontier.suffix
        if frontier.direction == "L":
            word = word[::-1]
        self.assertEqual((tape["state"], tape["head"], tape["ones"], tape["nonblank"],
                          tape["tape_word"]), (frontier.state, frontier.head, frontier.ones,
                                               frontier.nonblank, word.strip("0")))
        return tape["visited"]

    def test_terminal_writes_and_missing_policy(self):
        for stop, policy in (("0LZ", "stop"), ("2RZ", "stop"),
                             ("---", "stop"), ("---", "1RZ")):
            table, start = counter(stop)
            result = countdown.discover(table, start, undefined=policy)
            literal = run(table, 5000, start=start, undefined=policy)
            self.assertEqual((result.slot, result.verdict, result.head, result.steps,
                              result.ones, result.nonblank),
                             ("A4", literal.status, literal.head, literal.steps,
                              literal.ones, literal.nonblank))
            self.assertGreater(result.depth, 0)
            self.assert_frontier(table, start, result.frontier)
            self.assertEqual(countdown.check(table, result.certificate, start, undefined=policy), result)

    def test_all_ten_symbols_and_label_boundaries(self):
        for names in ({0: 51, 1: 25, 2: 50, 3: 24}, {0: 24, 1: 25, 2: 50, 3: 51}):
            table, start = rename(*counter(wide=True), [0,9,8,7,6,5,4,3,2,1], names, mirror=True)
            result = countdown.discover(table, start)
            literal = run(table, 5000, start=start)
            self.assertEqual((result.verdict, result.steps, result.head, result.ones, result.nonblank),
                             ("HALT", literal.steps, literal.head, literal.ones, literal.nonblank))
            self.assertEqual(result.slot, state_label(names[0])+"6")
            self.assertEqual(result.frontier.direction, "L")
            visited = self.assert_frontier(table, start, result.frontier)
            self.assertEqual({s for _, s in visited}, set(range(10)))
            self.assertEqual(countdown.check(table, result.certificate, start), result)

    def test_forged_words_labels_and_budgets(self):
        table, start = rename(*counter(), range(5), {0: 51, 1: 25})
        cert = countdown.discover(table, start).certificate
        for i, j, bad in ((5,0,"[051]"), (5,0,51), (5,0,"[52]"), (5,1,"[25]"),
                          (5,2,"5"), (5,5,"3"), (6,0,"2"), (6,1,"4"), (6,4,"9")):
            row = json.loads(cert)
            row[i][j] = bad
            self.assertEqual(countdown.check(table, encode(row), start).verdict, "REJECTED")
        self.assertEqual(countdown.check(table, cert, start, max_rewrites=1).verdict, "UNKNOWN")
        self.assertEqual(countdown.discover(table, start, work=1).verdict, "UNKNOWN")
        for label in ("Z", "[0]", "[051]", "[52]", 51, None):
            with self.assertRaises(ValueError):
                countdown.discover(table, label)
        for malformed in (table.replace("[51]", "[051]"), table+" ", Machine(table).to_text(),
                          "_".join(["------"]*9363)):
            with self.assertRaises(ValueError):
                countdown.discover(malformed)
