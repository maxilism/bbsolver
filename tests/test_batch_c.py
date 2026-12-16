"""Compare C batches with literal Python runs at ordinary and limiting sizes."""

from itertools import product
import os
import random
import unittest
from unittest.mock import patch

from bbsolver import Machine, RunResult, run
from bbsolver import _batch_c, _cbuild
from bbsolver.batch import MAX_BATCH_SIZE, MAX_SLOTS, MAX_STATES, MAX_STEPS, run_batch


class NativeSelection(unittest.TestCase):
    def test_disabled_backend(self):
        with patch.dict(os.environ, BBSOLVER_NATIVE="0"):
            self.assertFalse(_batch_c.available())
            for source in ([], ["1RZ---"]):
                with self.assertRaises(_cbuild.BuildError):
                    list(run_batch(source, 1, backend="c"))
            self.assertEqual(list(run_batch(["1RZ---"], MAX_STEPS, backend="auto")),
                             [run("1RZ---", MAX_STEPS)])

    def test_bounds_before_ctypes_conversion(self):
        machine = Machine("------")
        for steps in (True, -1, MAX_STEPS + 1, 2**32, 2**100):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                _batch_c.run_batch([machine], steps)
        with self.assertRaises(ValueError):
            _batch_c.run_batch([machine] * (MAX_BATCH_SIZE + 1), 1)
        with self.assertRaises(ValueError):
            _batch_c.run_batch([machine], 1, undefined="unknown")


def _sample():
    # Include every one-state binary table, even those with missing slots.
    actions = ["---"] + ["".join(t) for t in product("01", "LR", "AZ")]
    for left, right in product(actions, repeat=2):
        yield Machine(left + right)
    # Restrict one sample to live destinations so it uses the entire
    # step budget. In the other sample allow both kinds of early stop.
    rng = random.Random(2057)
    for symbols in range(2, 11):
        for states in (2, 5, 12):
            for total in (True, False):
                choices = list(range(states))
                if not total:
                    choices.extend(["Z", None])
                rows = []
                for _ in range(states):
                    row = []
                    for _ in range(symbols):
                        q = rng.choice(choices)
                        row.append(None if q is None else [rng.randrange(symbols), rng.choice("LR"), q])
                    rows.append(row)
                yield Machine(rows)


class NativeExecution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _cbuild.have_compiler():
            raise unittest.SkipTest("requires an enabled C compiler")
        _batch_c.run_batch([], 0)

    def test_matches_literal_interpreter(self):
        machines = list(_sample())
        for policy in ("stop", "1RZ"):
            for steps in (0, 1, 2, 9, 257):
                with self.subTest(undefined=policy, steps=steps):
                    expected = [run(m, steps, undefined=policy) for m in machines]
                    actual = run_batch(iter(machines), steps, backend="c",
                                       undefined=policy, batch_size=17)
                    self.assertEqual(list(actual), expected)

    def test_last_slot_and_halt_provenance(self):
        # The second move lands in [255] on symbol 9, the largest slot.
        rows = [[None] * 10 for _ in range(256)]
        rows[0][0] = [9, "L", 1]
        rows[1][0] = [2, "R", 255]
        partial = Machine(rows)
        rows[255][9] = [1, "R", "Z"]
        explicit = Machine(rows)
        pair = [partial, explicit]
        self.assertEqual(_batch_c.run_batch(pair, 2), [
            RunResult("UNDEFINED", 2, "[255]", 255, 0, 0, 2, None),
            RunResult("STEP_LIMIT", 2, "[255]", 255, 0, 0, 2, None),
        ])
        self.assertEqual(_batch_c.run_batch(pair, 2, undefined="1RZ"),
                         [RunResult("STEP_LIMIT", 2, "[255]", 255, 0, 0, 2, None)] * 2)
        self.assertEqual(_batch_c.run_batch(pair, 3, undefined="1RZ"), [
            RunResult("HALT", 3, "Z", -1, 1, 1, 2, "normalized"),
            RunResult("HALT", 3, "Z", -1, 1, 1, 2, "explicit"),
        ])

    def test_both_tape_edges_and_reuse(self):
        n = MAX_STEPS
        tables = ["9RA" + "---" * 9, "1LA---", "------", "0RZ---"]
        self.assertEqual(list(run_batch(tables, n, backend="c")), [
            RunResult("STEP_LIMIT", n, "A", 0, n, 0, n, None),
            RunResult("STEP_LIMIT", n, "A", 0, -n, n, n, None),
            RunResult("UNDEFINED", 0, "A", 0, 0, 0, 0, None),
            RunResult("HALT", 1, "Z", -1, 1, 0, 0, "explicit"),
        ])

    def test_chunk_boundaries(self):
        small = Machine("1LZ---")
        many = [small] * MAX_BATCH_SIZE
        self.assertEqual(_batch_c.run_batch(many, 1), [run(small, 1)] * len(many))
        large = Machine([[None] * 8 for _ in range(MAX_STATES)])
        full = [large] * (MAX_SLOTS // (large.states * large.symbols))
        with patch.object(_batch_c, "run_batch", wraps=_batch_c.run_batch) as execute:
            out = run_batch(full + [small], 0, backend="c", batch_size=MAX_BATCH_SIZE)
            self.assertEqual(list(out), [run(large, 0)] * len(full) + [run(small, 0)])
            self.assertEqual([len(c.args[0]) for c in execute.call_args_list], [len(full), 1])

    def test_c_rejects_malformed_input(self):
        # Exercise the C checks independently of the Machine parser.
        import ctypes as ct

        execute, observation = _batch_c._load()
        output = (observation * 1)()
        valid = [1, 2, 1, 1, -1, 0, -1, -2]
        invalid = [[], valid[:-1], valid + [0]]
        for index, value in ((0, 0), (0, 257), (1, 11), (2, 2), (3, 0), (4, 1), (4, -3)):
            bad = valid.copy()
            bad[index] = value
            invalid.append(bad)
        for words in invalid:
            data = (ct.c_int16 * len(words))(*words)
            with self.subTest(words=words):
                self.assertEqual(execute(data, len(words), 1, 1, 0, output), 1)


if __name__ == "__main__":
    unittest.main()
