"""Portability, resource bounds and independent checks of the native engines."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bbsolver import _cbuild, _csim
from bbsolver.machine import parse_table, simulate, simulate_traced


class NativeDiscoveryTests(unittest.TestCase):
    def test_detect_does_not_build(self):
        with patch.object(_cbuild, "build", side_effect=AssertionError("compiled during discovery")):
            report = _cbuild.native_info()
            self.assertEqual(report["probes"], {})
            self.assertEqual(json.loads(json.dumps(report)), report)

    def test_disabled_even_if_libraries_already_loaded(self):
        with patch.dict(os.environ, BBSOLVER_NATIVE="0"), \
                patch.object(_cbuild, "_invoke", side_effect=AssertionError("ran a tool")):
            report = _cbuild.native_info(probe=True)
            self.assertTrue(report["disabled"])
            self.assertIsNone(report["cc"])
            self.assertIsNone(report["cxx"])
            self.assertEqual(set(report["probes"]), {"run", "batch", "decide", "accel", "sweep", "packed"})
            for result in report["probes"].values():
                self.assertIn("BBSOLVER_NATIVE=0", result)
            self.assertFalse(_csim.available())
            table = parse_table("1RZ---")
            self.assertEqual(simulate(table, 100_000, fast=None), simulate(table, 100_000))
            with self.assertRaisesRegex(_cbuild.BuildError, "BBSOLVER_NATIVE"):
                simulate(table, 1, fast=True)

    def test_missing_compiler_is_explicit(self):
        with TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "nonexistent compiler")
            with patch.dict(os.environ, BBSOLVER_NATIVE="1", BBSOLVER_CC=missing, BBSOLVER_CXX=missing):
                self.assertFalse(_cbuild.have_compiler())
                self.assertFalse(_cbuild.have_cpp_compiler())
                with self.assertRaisesRegex(_cbuild.BuildError, "BBSOLVER_CC"):
                    _cbuild.build("nh_decide.c")
                with self.assertRaisesRegex(_cbuild.BuildError, "BBSOLVER_CXX"):
                    _cbuild.build("sweep_scan.cpp")

    def test_build_targets(self):
        self.assertEqual(_cbuild._target(True, "win32"), (".dll", ["-shared"]))
        self.assertEqual(_cbuild._target(False, "win32"), (".exe", []))
        self.assertEqual(_cbuild._target(True, "darwin"), (".dylib", ["-dynamiclib", "-fPIC"]))
        self.assertEqual(_cbuild._target(True, "linux"), (".so", ["-shared", "-fPIC"]))
        for name, shared in (("nh_far.c", True), ("tmsim.c", False), ("../outside.c", False)):
            with self.assertRaises(_cbuild.BuildError):
                _cbuild.build(name, shared=shared)


class NativeCacheTests(unittest.TestCase):
    """Use a stand-in compiler so the cache tests also run in Python-only CI."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "cache with spaces"
        env = patch.dict(os.environ, BBSOLVER_NATIVE="1", BBSOLVER_CC=sys.executable,
                         BBSOLVER_CACHE=str(self.root), BBSOLVER_OPENMP="1")
        env.start()
        self.addCleanup(env.stop)

    @staticmethod
    def fake_compile(argv):
        output = Path(argv[argv.index("-o") + 1])
        output.write_bytes(b"complete binary")
        return ""

    def test_competing_builds_publish_complete_file(self):
        builds = []

        def race(argv):
            self.fake_compile(argv)
            builds.append(argv)

        with patch.object(_cbuild, "_invoke", side_effect=race), ThreadPoolExecutor(2) as pool:
            results = list(pool.map(_cbuild.build, ["nh_certcheck.c"] * 2))
        self.assertEqual(results[0], results[1])
        binary = results[0][0]
        self.assertEqual(len(builds), 1)
        self.assertEqual([p for p in self.root.iterdir() if p.suffix != ".lock"], [binary])
        self.assertEqual(binary.read_bytes(), b"complete binary")

    def test_hash_covers_header_flags_and_target(self):
        with patch.object(_cbuild, "_invoke", side_effect=self.fake_compile) as invoke:
            first, _ = _cbuild.build("nh_certcheck.c")
            self.assertEqual(_cbuild.build("nh_certcheck.c")[0], first)
            self.assertEqual(invoke.call_count, 1)
            second, _ = _cbuild.build("nh_certcheck.c", opt="-O3")
            original = _cbuild.source_text

            def change_header(name):
                return original(name) + ("\n" if name == "checked_alloc.h" else "")

            with patch.object(_cbuild, "source_text", side_effect=change_header):
                third, _ = _cbuild.build("nh_certcheck.c")
            with patch.object(_cbuild.platform, "machine", return_value="other-target"):
                fourth, _ = _cbuild.build("nh_certcheck.c")
            self.assertEqual(len({first, second, third, fourth}), 4)
            first.unlink()
            self.assertEqual(_cbuild.build("nh_certcheck.c")[0], first)
            self.assertTrue(first.exists())

    def test_openmp_link_or_loader_failure_retries_serial(self):
        for name, failure in (("nh_far.c", "link"), ("nh_decide.c", "loader")):
            with self.subTest(failure=failure):
                def compiler(argv, **kwargs):
                    if kwargs or ("-fopenmp" in argv and failure == "link"):
                        raise _cbuild.BuildError("OpenMP unavailable")
                    return self.fake_compile(argv)

                with patch.object(_cbuild, "_invoke", side_effect=compiler) as invoke:
                    binary, enabled = _cbuild.build(name, openmp=True)
                    self.assertFalse(enabled)
                    self.assertTrue(binary.is_file())
                    self.assertIn("-fopenmp", invoke.call_args_list[0].args[0])
                    self.assertNotIn("-fopenmp", invoke.call_args.args[0])
                    attempts = invoke.call_count
                    self.assertEqual(_cbuild.build(name, openmp=True), (binary, False))
                    self.assertEqual(invoke.call_count, attempts)

    def test_force_serial_without_trying_openmp(self):
        with patch.dict(os.environ, BBSOLVER_OPENMP="0"), \
                patch.object(_cbuild, "_invoke", side_effect=self.fake_compile) as invoke:
            self.assertFalse(_cbuild.build("nh_decide.c", openmp=True)[1])
            self.assertEqual(invoke.call_count, 1)
            self.assertNotIn("-fopenmp", invoke.call_args.args[0])

    def test_invalid_cache_is_not_redirected(self):
        self.root.write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(_cbuild.BuildError, "BBSOLVER_CACHE"):
            _cbuild.cache_dir()
        self.assertEqual(self.root.read_text(encoding="utf-8"), "keep")

    @unittest.skipUnless(os.name == "posix", "POSIX file permissions")
    def test_reject_group_writable_cache(self):
        self.root.mkdir()
        self.root.chmod(0o770)
        with self.assertRaisesRegex(_cbuild.BuildError, "permissions"):
            _cbuild.cache_dir()


@unittest.skipUnless(_cbuild.have_compiler(), "requires a C driver")
class NativeExecutionTests(unittest.TestCase):
    def test_resumed_runs_match_literal_reference(self):
        rng = random.Random(1589)
        for case in range(160):
            symbols = rng.choice([2, 3, 4, 10])
            states = rng.randrange(1, 7)

            def transition():
                if rng.randrange(10) == 0:
                    return None
                return rng.randrange(symbols), rng.choice([-1, 1]), rng.randrange(-1, states)

            table = [[transition() for _ in range(symbols)] for _ in range(states)]
            word = "".join(str(rng.randrange(symbols)) for _ in range(rng.randrange(12)))
            head, start = rng.randrange(-5, len(word) + 5), rng.randrange(states)
            steps = rng.randrange(500)
            sim = _csim.FastSim(table, word, head, start)
            sim.run(steps // 2)
            sim.run(steps - steps // 2)
            actual = sim.stats(tape_word=True)
            expected = simulate_traced(table, steps, word, head, start)
            for key in actual.keys() & expected.keys():
                self.assertEqual(actual[key], expected[key], (case, key))

    def test_dense_growth_and_limits(self):
        for code, direction in (("1LA1LA", -1), ("1RA1RA", 1)):
            table = parse_table(code)
            sim = _csim.FastSim(table)
            self.assertEqual(sim.run(10_000), "STEP_LIMIT")
            self.assertEqual(sim.stats()["head"], direction * 10_000)
            self.assertEqual(sim.read(direction * 9999, 1), [1])
            self.assertEqual(sim.read(direction * 10000, 1), [0])
            with self.assertRaises(MemoryError):
                _csim.simulate_fast(table, 10_000, max_cells=1100)
        self.assertEqual(_csim.simulate_fast(parse_table("1RB---_------"), 1)["status"], "UNDEFINED")

    def test_small_dense_tapes_use_both_sides_of_the_initial_window(self):
        for direction in ("L", "R"):
            machine = parse_table(f"1{direction}A1{direction}A")
            for capacity in (1, 3, 512, 1024, 1100):
                with self.subTest(direction=direction, capacity=capacity):
                    sim = _csim.FastSim(machine, max_cells=capacity)
                    sim.run(capacity // 2)
                    self.assertEqual(sim.run(capacity - capacity // 2), "STEP_LIMIT")
                    self.assertEqual(sim.stats(tape_word=True)["tape_word"], "1" * capacity)
                    self.assertEqual(sim.run(1), "TAPE_LIMIT")
        terminal = _csim.FastSim(parse_table("1LB---_------"), max_cells=1)
        self.assertEqual(terminal.run(1), "UNDEFINED")

    def test_never_truncate_python_integers_at_the_abi(self):
        table = parse_table("1RA1RA")
        sim = _csim.FastSim(table)
        sim.run(1)
        for steps in (-1, 1 << 64, (1 << 63) - 1):
            with self.assertRaises(ValueError):
                sim.run(steps)
        self.assertEqual(sim.stats()["steps"], 1)
        for lo, count in (((1 << 63) - 1, 2), (0, -1), (-(1 << 63) - 1, 1)):
            with self.assertRaises(ValueError):
                sim.read(lo, count)
        for options in ({"head": 1 << 64}, {"start": 1 << 32}, {"max_cells": 1 << 64}):
            with self.assertRaises(ValueError):
                _csim.FastSim(table, **options)
        for action in ((0, 1, 1 << 32), (1 << 32, 1, 0), (0, 1 + (1 << 32), 0)):
            with self.assertRaises(ValueError):
                _csim.FastSim([[action, None]])

    def test_checker_reads_large_crlf_lines_and_64_bit_fields(self):
        path, _ = _cbuild.build("nh_certcheck.c")
        header = "V\t0RA0RA\tA\tNH_NGRAM\t1\t0\t1\t1\t1"
        stream = "\r\n".join([
            "V\t0RA0RA\tA\tNH_REPWL\t1\t4294967296\t1", "W\tA>||",
            "V\t0RA0RA\tA\tNH_NGRAM\t11\t0\t2048\t1\t1",
            "L" + "".join(f"\t{i:x}" for i in range(2048)), "R\t0", "M\t0:0:0",
            header, "L\t0", "R\t0", "M\t100000000:0:0",
            header, "L\t0junk", "R\t0", "M\t0:0:0",
            header, "L\t0", "R\t0", "M\t0:0:0suffix",
            "V\t0RA0RA\tA\tNH_FAR\tL\t1", "F\t00\t1,2\t1,2\t2extra",
            "V\t1RZ---\tA\tHALT\t1\t1\x00junk", "V\t1RZ---\tA\tHALT\t1\t1\x1ajunk",
            "V\t1RZ---\tA\tHALT\t1\t1",
        ])
        proc = subprocess.run([str(path)], input=stream.encode(), capture_output=True, timeout=10)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertEqual([line.partition(b"\t")[0] for line in proc.stdout.splitlines()],
                         [b"OK", b"OK"] + [b"FAIL"] * 6 + [b"OK"])


if __name__ == "__main__":
    unittest.main()
