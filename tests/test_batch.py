"""Set BBSOLVER_TEST_JAX to cpu, gpu or tpu to compare a device with Python."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
import random
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from bbsolver import Machine, RunResult, run
from bbsolver.batch import MAX_LINE, device_info, run_batch

BB2 = "1RB1LB_1LA1RZ"
PARTIAL = "1LB---_------"
TERNARY = "2RB------_1LA---1RZ"
LARGE = "9LZ" + "---" * 9


def _sample():
    """Exercise early stops, erasures and both directions across a range of table sizes."""
    yield from (
        BB2, PARTIAL, TERNARY, "------", "1LA---", "1RA---", LARGE,
        "0LZ---", "1RB0LZ_1LA---", "1RB---_0LC---_---0RZ",
        "2RB------_1LC------_------0LZ", BB2, "1RZ---", "1RA---",
    )
    rng = random.Random(1729)
    for i in range(39):
        symbols = rng.randrange(2, 11)
        states = rng.randrange(1, 9)
        rows = []
        for _ in range(states):
            row = []
            for _ in range(symbols):
                target = rng.choice([*range(states), "Z", None])
                row.append(None if target is None else [rng.randrange(symbols), rng.choice("LR"), target])
            rows.append(row)
        yield Machine(rows)


class TestBatch(unittest.TestCase):
    def test_result_json_matches_dataclass_field_order_and_types(self):
        for policy in ("stop", "1RZ"):
            for result in run_batch([BB2, PARTIAL, "1LA---", TERNARY], 6, undefined=policy):
                with self.subTest(result=result):
                    self.assertEqual(json.dumps(result.to_dict()), json.dumps(asdict(result)))

    def test_literal_results(self):
        tables = [BB2, PARTIAL, "1LA---", Machine(TERNARY).to_text(compact=False)]
        self.assertEqual(list(run_batch(tables, 6)), [
            RunResult("HALT", 6, "Z", -1, 0, 4, 4, "explicit"),
            RunResult("UNDEFINED", 1, "B", 1, -1, 1, 1, None),
            RunResult("STEP_LIMIT", 6, "A", 0, -6, 6, 6, None),
            RunResult("UNDEFINED", 2, "A", 0, 0, 1, 2, None),
        ])
        self.assertEqual(list(run_batch([PARTIAL], 2, undefined="1RZ")),
                         [RunResult("HALT", 2, "Z", -1, 0, 2, 2, "normalized")])

    def test_streaming_and_indexed_errors(self):
        self.assertEqual(list(run_batch([], 0)), [])
        stream = run_batch(iter([BB2, "not a table"]), 1)
        self.assertEqual(next(stream), run(BB2, 1))
        with self.assertRaisesRegex(ValueError, "record 2"):
            next(stream)
        for table in ["_".join(["------"] * 257), "[" * 10000, " " * (MAX_LINE + 1)]:
            with self.assertRaisesRegex(ValueError, "record 1"):
                list(run_batch([table], 0))
        for tables in [BB2, [None], [42]]:
            with self.assertRaises(TypeError):
                list(run_batch(tables, 0))

    def test_limits_before_execution(self):
        for options in [
            {"steps": -1}, {"steps": True}, {"steps": 1_000_001}, {"steps": 2**32},
            {"batch_size": 0}, {"batch_size": False}, {"batch_size": 4097},
            {"backend": "unknown"}, {"undefined": "halt"},
            {"backend": "jax-cpu", "steps": 1_000_000, "batch_size": 9},
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                list(run_batch([], **({"steps": 1} | options)))

    def test_no_implicit_jax_or_native_import(self):
        script = """
import sys
initial = set(sys.modules)
from bbsolver.batch import run_batch
assert next(run_batch(['1LZ---'], 1)).head == -1
assert next(run_batch(['1LZ---'], 99_999, backend='auto')).head == -1
assert not list(run_batch([], 1_000_000, backend='auto'))
optional = {'bbsolver._cbuild', 'bbsolver._batch_c', 'bbsolver._batch_jax', 'jax', 'numpy'}
assert not optional & (sys.modules.keys() - initial)
"""
        subprocess.run([sys.executable, "-B", "-c", script], check=True)

    def test_auto_probes_once_at_threshold_and_keeps_backend_for_tail(self):
        tables = [PARTIAL, BB2, "1LZ---"]

        def execute(chunk, steps, *, undefined):
            return [run(m, steps, undefined=undefined) for m in chunk]

        with patch("bbsolver._batch_c.available", return_value=True) as probe, \
                patch("bbsolver._batch_c.run_batch", side_effect=execute) as native:
            results = run_batch(iter(tables), 50_000, backend="auto", batch_size=2, undefined="1RZ")
            probe.assert_not_called()
            self.assertEqual(list(results), [run(m, 50_000, undefined="1RZ") for m in tables])
            probe.assert_called_once_with()
            self.assertEqual([len(call.args[0]) for call in native.call_args_list], [2, 1])

    def test_explicit_device_cannot_fall_back(self):
        with patch.dict(sys.modules, {"jax": None}):
            self.assertFalse(device_info()["available"])
            with self.assertRaisesRegex(ValueError, "JAX is unavailable"):
                list(run_batch([BB2], 1, backend="jax-cpu"))
        jax = Mock()
        jax.local_devices.return_value = [Mock(platform="cpu", device_kind="cpu")]
        with patch.dict(sys.modules, {"jax": jax}):
            self.assertEqual(device_info(), {
                "available": True, "platform": "cpu", "count": 1, "kinds": ["cpu"]
            })
            with self.assertRaisesRegex(ValueError, "no local JAX device"):
                list(run_batch([BB2], 1, backend="jax-tpu"))


class TestBatchCLI(unittest.TestCase):
    def cli(self, data, *args):
        return subprocess.run(
            [sys.executable, "-B", "-m", "bbsolver", "batch", "-", *args],
            input=data, capture_output=True, env={**os.environ, "BBSOLVER_NATIVE": "0"},
        )

    def test_pipeline(self):
        tables = [BB2, PARTIAL, TERNARY, BB2]
        result = self.cli("\r\n".join(tables).encode(), "--steps", "6", "--undefined", "1RZ")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([json.loads(line) for line in result.stdout.splitlines()], [
            {"line": n, "backend": "python", **run(t, 6, undefined="1RZ").to_dict()}
            for n, t in enumerate(tables, 1)
        ])

    def test_bad_input_is_reported_in_order(self):
        for invalid in (b"junk\n", b"\xff", b"\n", b" " * (MAX_LINE + 1)):
            result = self.cli(b"1RZ---\n" + invalid, "--steps", "1", "--backend", "python")
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(b"record 2", result.stderr)
            self.assertNotIn(b"Traceback", result.stderr)
            self.assertEqual(json.loads(result.stdout)["line"], 1)


@unittest.skipUnless(os.environ.get("BBSOLVER_TEST_JAX"), "set BBSOLVER_TEST_JAX to a local platform")
class TestJaxParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        platform = os.environ["BBSOLVER_TEST_JAX"]
        if platform not in ("cpu", "gpu", "tpu"):
            raise ValueError("BBSOLVER_TEST_JAX must be cpu, gpu or tpu")
        cls.backend = "jax-" + platform

    def check_batch(self, machines, steps, undefined, batch_size):
        reference = [run(m, steps, undefined=undefined) for m in machines]
        outputs = run_batch(iter(machines), steps, backend=self.backend, batch_size=batch_size,
                            undefined=undefined)
        self.assertEqual(list(outputs), reference)

    def test_heterogeneous_chunks_and_tail(self):
        machines = list(_sample())
        for steps in (0, 1, 2, 6, 47):
            for policy in ("stop", "1RZ"):
                with self.subTest(steps=steps, undefined=policy):
                    self.check_batch(machines, steps, policy, 13)

    def test_extended_states(self):
        wide = "_".join(["1L[255]---"] + ["------"] * 254 + ["1RZ---"])
        self.check_batch([wide, PARTIAL, "0RZ---"], 1, "stop", 5)
        self.check_batch([wide, PARTIAL, "0RZ---"], 6, "1RZ", 5)

    def test_signed_boundaries_and_early_stops(self):
        self.check_batch(["1LA---", "1RA---", "1RB---_0LC---_---0RZ"], 257, "stop", 3)
        self.check_batch(["------", "1LZ---", "0RZ---"], 257, "stop", 3)


if __name__ == "__main__":
    unittest.main()
