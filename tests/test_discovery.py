"""Check discovery against literal runs and keep scheduling separate from proof."""

import io
import json
import os
import random
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from bbsolver import Machine, _cbuild, run
from bbsolver.cli import main
from bbsolver.cli.discovery import _prefilter, _records
from bbsolver.discovery import _History, _cut, _probe, priority, scan
from bbsolver.labels import state_label
from bbsolver.neighbors import neighbors, rooted_key


def search(*args, data=""):
    output = io.StringIO()
    with patch("sys.stdin", io.StringIO(data)), redirect_stdout(output):
        main(["search", *args, "--json"])
    return [json.loads(line) for line in output.getvalue().splitlines()]


def samples():
    rng = random.Random(245)
    for n in (1, 2, 3, 8, 52, 256):
        for symbols in (2, 3, 10):
            def draw():
                if rng.randrange(12) == 0:
                    return None
                return [rng.randrange(symbols), rng.choice("LR"), rng.choice([*range(n), "Z"])]

            rows = [[draw() for _ in range(symbols)] for _ in range(n)]
            yield Machine(rows), state_label(n-1)


class ObservationTests(unittest.TestCase):
    def test_matches_reference(self):
        for machine, start in samples():
            for policy in ("stop", "1RZ"):
                expected = run(machine, 111, start=start, undefined=policy)
                row = scan(machine, steps=111, span=114, start=start, undefined=policy,
                           backend="python")
                for key in ("steps", "status", "head", "state", "ones", "nonblank"):
                    self.assertEqual(row[key], getattr(expected, key))
                self.assertEqual(Machine(row["table"]), machine)

    @unittest.skipUnless(_cbuild.have_compiler(), "needs a C compiler")
    def test_native_parity(self):
        for machine, start in samples():
            for policy in ("stop", "1RZ"):
                options = dict(start=start, steps=505, span=85, undefined=policy)
                python = scan(machine, backend="python", **options)
                native = scan(machine, backend="c", **options)
                self.assertEqual(native, dict(python, backend="c"))

    @unittest.skipUnless(_cbuild.have_compiler(), "needs a C compiler")
    def test_outward_skip_matches_literal_for_each_phase(self):
        for table in ("1RA---", "1LB---_0LC---_1LA---", "1RB---_1LA0LC_1LD---_0LC---",
                      "2RB------_0RC------_1RA------"):
            for width in (1, 7, 19):
                for steps in (20, 127, 128, 129, 5000):
                    opts = dict(steps=steps, span=211, context=width)
                    reference = scan(table, backend="python", **opts)
                    self.assertEqual(scan(table, backend="c", **opts), dict(reference, backend="c"))

    def test_terminal_priority_at_budget(self):
        self.assertEqual(scan("---1RA", steps=0)["status"], "UNDEFINED")
        for token, policy in (("---", "1RZ"), ("1RZ", "stop")):
            result = scan(token+"1RA", steps=1, span=2, context=1, undefined=policy)
            self.assertEqual((result["status"], result["steps"], result["head"]), ("HALT", 1, 1))
        self.assertEqual(scan("1RB---_------", steps=1, span=2, context=1)["status"], "UNDEFINED")
        self.assertEqual(scan("1RA---", steps=1, span=2, context=1)["status"], "SPAN_LIMIT")

    def test_no_native(self):
        with patch.dict(os.environ, BBSOLVER_NATIVE="0"):
            self.assertEqual(scan("1RA---", steps=4)["backend"], "python")
            with self.assertRaisesRegex(ValueError, "C search unavailable"):
                scan("1RA---", backend="c")

    def test_bounds(self):
        for opts in (dict(start="B"), dict(span=1), dict(context=0), dict(steps=-1),
                     dict(probe_steps=10_000_001), dict(steps=True), dict(span=4097)):
            with self.assertRaises(ValueError):
                scan("1RA---", **opts)

    def test_match_strength(self):
        def window(lengths, common):
            history = _History()
            for t, (size, run_length) in enumerate(zip(lengths, common)):
                result = history.add(t, b"1"*run_length + b"0"*(size-run_length))
            return result

        retreat = window([10, 12, 16, 24, 40], [9, 8, 7, 6, 5])
        self.assertEqual((retreat["kind"], retreat["overlaps"]), ("retreat", [8, 7, 6, 5]))
        self.assertEqual(window([10, 12, 16, 24, 40], [4]*5)["kind"], "geometric")
        self.assertEqual(window([10, 12, 16, 23, 35], [4]*5)["kind"], "accelerating")
        self.assertIsNone(window([10, 12, 14, 16, 18], [4]*5))

    def test_prepared_halt_has_its_own_scope(self):
        self.assertEqual(_cut(bytes([1, 0])*11, 22), (12, 0, 2))
        self.assertEqual(_cut(bytes(30), 30)[0], 0)
        table = Machine("1RZ1LA").table
        probe = _probe(table, (0, True, bytes([1])*16 + bytes(8)),
                       dict(overlaps=[16]*4, times=[100]), (2, 50, 8, "python"))
        self.assertEqual((probe["scope"], probe["status"], probe["removed"]),
                         ("prepared", "HALT", 12))

    def test_counts_break_ties_in_order(self):
        def row(signal, **counts):
            return dict(signal=signal, counts=dict(dict(retreat=0, geometric=0, accelerating=0),
                                                   **counts))
        first = row("retreat", retreat=1)
        second = row("geometric", geometric=100)
        self.assertGreater(priority(first), priority(second))
        self.assertGreater(priority(row("retreat", retreat=1, geometric=1)), priority(first))


class SearchTests(unittest.TestCase):
    def test_neighbors(self):
        for stop in ("---", "1RZ"):
            fixed = list(neighbors("1RA" + stop))
            self.assertEqual(len(fixed), 3)
            self.assertTrue(all(t.endswith(stop) and changed == ["A0"] for t, changed in fixed))
            moved = list(neighbors("1RA" + stop, radius=2, move_halt=True))
            self.assertEqual(len(set(t for t, _ in moved)), 7)
            self.assertEqual(sum(t.startswith(stop) for t, _ in moved), 4)
        self.assertEqual(len(list(neighbors("1RA2LA---", radius=2))), 35)
        with self.assertRaises(ValueError):
            list(neighbors("------", radius=2, move_halt=True))

    def test_start_and_symmetry(self):
        key = rooted_key(Machine("1RA---"), "A")
        self.assertEqual(key, rooted_key(Machine("1RZ1RZ_1LB---"), "B"))
        self.assertNotEqual(key, rooted_key(Machine("1RZ1RZ_0LB---"), "B"))
        rows = search("scan", "1RA---_1LB---", "--unique", "--start", "all", "--steps", "3")
        self.assertEqual([row["start"] for row in rows], ["A"])

    def test_rerun_input_and_rank_only_live_cases(self):
        data = '---1RA\n{"table":"1RZ---","status":"STEP_LIMIT"}\n1LA---\n1RA---\n'
        self.assertEqual([r["status"] for r in search("scan", "-", "--steps", "5", data=data)],
                         ["UNDEFINED", "HALT", "STEP_LIMIT", "STEP_LIMIT"])
        first, = search("rank", "-", "--steps", "5", "--top", "1", data=data)
        self.assertEqual(first["table"], "1LA---")
        self.assertEqual(search("scan", "---1RA", "--steps", "1")[0]["status"], "UNDEFINED")
        self.assertEqual(search("rank", "1LA---", "--steps", "5", "--hits-only"), [])

    def test_invalid_record(self):
        for line in ('{"table":false}', '1LA--- B C', '{"table":', "no table", "a"*65537):
            with self.assertRaisesRegex(ValueError, "line 2"):
                list(_records(io.StringIO("# header\n" + line)))

    def test_table_size_excludes_start_and_line_ending(self):
        table = "1RZ0R[51]" + "---" * 8 + ("_" + "---" * 10) * 2113
        self.assertEqual(len(table), 65536)
        for suffix, start in (("\n", "A"), (" [2113]\r\n", "[2113]")):
            with self.subTest(suffix=suffix):
                (machine, label), = _records(io.StringIO(table + suffix))
                self.assertEqual((machine.to_text(compact=True), label), (table, start))
        for line in (table.replace("[51]", "[512]"), table + "  [2113]\r\n",
                     '{"table":"1RZ---"}'.ljust(65537)):
            with self.subTest(size=len(line)), self.assertRaisesRegex(ValueError, "line 1 too long"):
                list(_records(io.StringIO(line)))

    def check_prefix(self, backend):
        data = "1RB1LB_1LA1RZ B\n1RZ---_1LB--- B\n1RA---_1RZ--- B\n---1LA\n1RA2LA---\n"
        for steps in (0, 7):
            opts = ["rank", "-", "--steps", str(steps), "--span", "5", "--context", "2"]
            self.assertEqual(search(*opts, "--prefilter", backend, data=data),
                             search(*opts, data=data))

    @unittest.skipUnless(_cbuild.have_compiler(), "needs a C compiler")
    def test_c_prefix(self):
        self.check_prefix("c")
        self.check_survivors("c")

    def check_survivors(self, backend):
        # B reaches a missing A slot in one move. Preserve duplicates and starts.
        machines = [Machine(m) for m in ("------_1LA---", "1RB---_1LB---", "0RZ---", "1RA---")]
        cases = [(m, state_label(q)) for m in machines for q in range(m.states)]
        cases *= 22  # Cross the 128-row C chunk boundary.
        if backend == "cuda-auto":
            cases.insert(1, (Machine("2RA------"), "A"))
        with patch("bbsolver._batch_c._results", side_effect=AssertionError("decoded observations")):
            for steps in (0, 1, 2, 8):
                for policy in ("stop", "1RZ"):
                    args = SimpleNamespace(steps=steps, span=5, prefilter=backend, undefined=policy)
                    keep = {(m, s) for m, s in set(cases)
                            if run(m, min(steps, 4), start=s, undefined=policy).status == "STEP_LIMIT"}
                    expected = [case for case in cases if case in keep]
                    self.assertEqual(list(_prefilter(iter(cases), args)), expected)

    @unittest.skipUnless(os.environ.get("BBSOLVER_TEST_CUDA") == "1", "optional CUDA")
    def test_cuda_prefix(self):
        self.check_survivors("cuda")
        self.check_survivors("cuda-auto")

    def test_prefix_fallback(self):
        with patch.dict(os.environ, BBSOLVER_NATIVE="0"):
            self.check_survivors("cuda-auto")
            args = SimpleNamespace(steps=0, span=5, prefilter="cuda", undefined="stop")
            with self.assertRaises(_cbuild.BuildError):
                list(_prefilter(iter(()), args))

    @unittest.skipUnless(os.environ.get("BBSOLVER_TEST_JAX") == "cpu", "optional JAX CPU")
    def test_jax_prefix(self):
        self.check_prefix("jax-cpu")
