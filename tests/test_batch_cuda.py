"""Set BBSOLVER_TEST_CUDA=1 to compare native CUDA with the literal interpreter."""

import json
import os
import random
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from bbsolver import Machine, _batch_c, _batch_cuda, _cbuild, run
from bbsolver.batch import MAX_STEPS, _runs, run_batch

BB2 = "1RB1LB_1LA1RZ"
PARTIAL = "1LB---_------"
TERNARY = "2RZ------"
NINE = "_".join(["------"] * 9)


def literal(machines, steps, *, undefined):
    return [run(m, steps, undefined=undefined) for m in machines]


class CudaSelection(unittest.TestCase):
    def test_disabled_and_empty(self):
        with patch.dict(os.environ, BBSOLVER_NATIVE="0"):
            self.assertFalse(_batch_cuda.available())
            for source in ([], [BB2]):
                with self.assertRaises(_cbuild.BuildError):
                    list(run_batch(source, 6, backend="cuda"))
                self.assertEqual(list(run_batch(source, 6, backend="cuda-auto")),
                                 literal(source, 6, undefined="stop"))

    def test_mixed_chunks_and_order(self):
        machines = list(map(Machine, [BB2, TERNARY, PARTIAL, NINE, BB2]))
        with patch.object(_batch_cuda, "run_batch", side_effect=literal), \
                patch.object(_batch_c, "available", return_value=True), \
                patch.object(_batch_c, "run_batch", side_effect=literal):
            rows = list(_runs(machines, 6, backend="cuda-auto", batch_size=3, undefined="1RZ"))
        self.assertEqual([b for b, r in rows], ["cuda", "c", "cuda", "c", "cuda"])
        self.assertEqual([r for b, r in rows], literal(machines, 6, undefined="1RZ"))

    def test_large_batch_fallback(self):
        machines = [Machine(BB2)] * 65_536 + [Machine(PARTIAL)]
        result = run(BB2, 6)
        batches = [[result] * 4096] * 16 + [_cbuild.BuildError("lost C backend")]
        with patch.object(_batch_cuda, "run_batch", side_effect=MemoryError) as execute, \
                patch.object(_batch_c, "available", return_value=True), \
                patch.object(_batch_c, "run_batch", side_effect=batches) as cpu:
            actual = list(run_batch(machines, 6, backend="cuda-auto"))
        self.assertEqual([len(c.args[0]) for c in execute.call_args_list], [65_536])
        self.assertEqual([len(c.args[0]) for c in cpu.call_args_list], [4096] * 16 + [1])
        self.assertEqual(actual, [result] * 65_536 + [run(PARTIAL, 6)])

    def test_only_device_failures_allow_fallback(self):
        machines = list(map(Machine, [BB2, PARTIAL, "1LZ---"]))
        execute = Mock()
        with patch.object(_cbuild, "load_cuda") as load, \
                patch.object(_batch_c, "available", return_value=False):
            load.return_value.__getitem__.side_effect = {
                "bb_run_batch": execute, "bb_cuda_probe": Mock(return_value=0),
                "bb_cuda_error": Mock(return_value=b"device error"), "bb_cuda_device": Mock(),
            }.__getitem__
            for code, error in ((2, MemoryError), (3, _cbuild.BuildError)):
                execute.return_value = code
                with self.assertRaisesRegex(error, "device error"):
                    list(run_batch(machines, 6, backend="cuda"))
                self.assertEqual(list(run_batch(machines, 6, backend="cuda-auto")),
                                 literal(machines, 6, undefined="stop"))
            execute.return_value = 1
            with self.assertRaises(ValueError):
                list(run_batch(machines, 6, backend="cuda-auto"))
            load.reset_mock()
            list(run_batch(machines, 100_000, backend="auto"))
            load.assert_not_called()

    def test_limits_and_unsupported_shapes(self):
        with patch.object(_cbuild, "load_cuda", side_effect=AssertionError("loaded CUDA")):
            for shape in (TERNARY, NINE):
                with self.assertRaises(ValueError):
                    list(run_batch([shape], 1, backend="cuda"))
            for opts in ({"batch_size": 65_537}, {"steps": MAX_STEPS + 1}, {"undefined": "bad"}):
                with self.assertRaises(ValueError):
                    list(run_batch([], backend="cuda", **({"steps": 0} | opts)))
            with self.assertRaisesRegex(ValueError, "record 2"):
                list(run_batch([BB2, "bad"], 1, backend="cuda-auto"))

    def test_cli_reports_actual_backend(self):
        def cli(backend):
            return subprocess.run(
                [sys.executable, "-B", "-m", "bbsolver", "batch", "-", "--steps", "2",
                 "--backend", backend, "--undefined", "1RZ", "--json"],
                text=True, input=PARTIAL, capture_output=True,
                env={**os.environ, "BBSOLVER_NATIVE": "0"}, timeout=20)

        strict = cli("cuda")
        self.assertEqual(strict.returncode, 2, strict.stderr)
        self.assertNotIn("Traceback", strict.stderr)
        auto = cli("cuda-auto")
        self.assertEqual(auto.returncode, 0, auto.stderr)
        self.assertEqual(json.loads(auto.stdout), {
            "line": 1, "backend": "python", **run(PARTIAL, 2, undefined="1RZ").to_dict()})


@unittest.skipUnless(os.environ.get("BBSOLVER_TEST_CUDA") == "1", "requires BBSOLVER_TEST_CUDA=1")
class CudaParity(unittest.TestCase):
    def test_binary_tables_and_tape_reuse(self):
        # The third move reads H1, the last slot. The sweep revisits spilled words.
        last = "1RB---_0LH---_" + "------_" * 5 + "------"
        machines = [BB2, "------", PARTIAL, "1RB1LA_1LA1RB", "1LA---", "1RA---",
                    last, last[:-3] + "0LZ"]
        rng = random.Random(1729)
        for i in range(127):
            states = 1 + i % 8
            targets = [*range(states)] + (["Z", None] if i % 3 else [])
            def rule():
                q = rng.choice(targets)
                return None if q is None else [rng.randrange(2), rng.choice("LR"), q]
            machines.append(Machine([[rule(), rule()] for _ in range(states)]))

        for steps in (0, 1, 2, 3, 6, 15, 16, 17, 4096, 4097, 31):
            for policy in ("stop", "1RZ"):
                with self.subTest(steps=steps, policy=policy):
                    actual = run_batch(machines, steps, backend="cuda", batch_size=129, undefined=policy)
                    self.assertEqual(list(actual), literal(machines, steps, undefined=policy))

    def test_long_budget_and_edges(self):
        # Each three-step cycle revisits a mark and advances one cell.
        # Interleave early exits with enough drifting rows for multiple retries.
        right, left = "1RB---_0LC---_---1RA", "1LB---_0RC---_---1LA"
        tables = [right, "0RZ---", left, "------"] * 128 + [right]
        tables[1], tables[3] = "1LA---", "1RA---"
        expected = {m: run(m, MAX_STEPS) for m in set(tables)}
        self.assertEqual(list(run_batch(tables, MAX_STEPS, backend="cuda")),
                         [expected[m] for m in tables])

    def test_malformed_packed_fields(self):
        import ctypes as ct

        execute, obs = _batch_c._bind(_cbuild.load_cuda())
        valid = [1, 2, 1, 1, -1, 0, -1, -2]
        invalid = [[], valid[:-1], valid + [0]]
        for i, bad in ((0, 0), (0, 9), (1, 3), (2, 2), (3, 0), (4, 1), (4, -3)):
            invalid.append(valid[:i] + [bad] + valid[i+1:])
        for words in invalid:
            data = (ct.c_int16 * len(words))(*words)
            self.assertEqual(execute(data, len(words), 1, 1, 0, obs()), 1)
