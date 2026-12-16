"""Exact terminal counts and independent replay of score records."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bbsolver import Machine, _cbuild, analyze, load, prove, resume, save, score, verify
from bbsolver.report import _digest

# Both machines return to the first cell after writing two nonzero symbols.
HALT = "1RB2RZ---_2LA------"
MISSING = "2RB---0RZ_2LA------"
COMPRESSED = ("nested", "paired", "packed") if _cbuild.have_cpp_compiler() else ("nested", "paired")
UNKNOWN = dict(status="UNKNOWN", verdict="UNKNOWN", steps=None, ones=None, nonblank=None)


def halt(steps, ones, nonblank):
    return dict(status="VERIFIED", verdict="HALT", steps=steps, ones=ones, nonblank=nonblank)


class ScoreTests(unittest.TestCase):
    def reject(self, record, **changes):
        altered = dict(record, **changes)
        altered["sha256"] = _digest(altered)
        with self.assertRaises(ValueError):
            verify(altered)

    def test_literal_counts_and_old_formats(self):
        record = score(Machine(HALT), tape="100", head=1)
        self.assertEqual(record["format"], "bbsolver/2")
        self.assertEqual(record["options"]["method"], "auto")
        self.assertEqual(record["proof"]["kind"], "literal")
        self.assertEqual(verify(record), halt(3, 1, 3))
        self.reject(record, nonblank=1)
        for command in (analyze, prove):
            with self.subTest(command=command.__name__):
                old = command(HALT)
                self.assertEqual(old["format"], "bbsolver/1")
                self.assertNotIn("nonblank", old)
                self.assertEqual(verify(old), dict(status="VERIFIED", verdict="HALT", steps=3, ones=0))
                self.reject(old, nonblank=2)
                with self.assertRaises(ValueError):
                    command(HALT, method="nested")

    def test_step_limit_and_resume(self):
        first = score(HALT, steps=1)
        self.assertEqual(first["options"]["method"], "literal")
        self.assertEqual(first["observation"]["nonblank"], 1)
        self.assertEqual(verify(first), UNKNOWN)
        with TemporaryDirectory() as directory:
            path = Path(directory, "score.json")
            save(first, path)
            self.assertEqual(load(path), first)
            final = resume(path, steps=3)
        self.assertEqual(final["options"]["command"], "score")
        self.assertEqual(final["history"][0]["sha256"], first["sha256"])
        self.assertEqual(verify(final), halt(3, 0, 2))

    @patch.dict(os.environ, BBSOLVER_NATIVE="0")
    def test_auto_continues_after_literal_limit_without_compiler(self):
        record = score(HALT, method="auto", steps=1)
        self.assertEqual(record["observation"]["status"], "STEP_LIMIT")
        self.assertIn(record["proof"]["kind"], ("nested", "paired"))
        self.reject(record, observation=dict(record["observation"], nonblank=2))
        self.assertEqual(verify(record), halt("3", "0", "2"))
        packed = score(HALT, method="packed")
        self.assertEqual(packed["attempts"][-1]["outcome"], "UNAVAILABLE")
        self.assertEqual(verify(packed), UNKNOWN)

    def test_replay_binds_blank_start_witness_and_counts(self):
        for method in COMPRESSED:
            with self.subTest(method=method):
                record = score(HALT, method=method)
                proof = record["proof"]
                self.assertEqual(proof["kind"], method)
                with patch(f"bbsolver.{method}.discover", side_effect=AssertionError):
                    self.assertEqual(verify(record), halt("3", "0", "2"))
                self.reject(record, steps="2")
                self.reject(record, ones="1")
                self.reject(record, nonblank="1")
                self.reject(record, input=dict(record["input"], start="B"))
                self.reject(record, input=dict(record["input"], tape="1"))
                self.reject(record, proof=dict(proof, witness=proof["witness"][:-1]))
                with self.assertRaises(ValueError):
                    score(HALT, method=method, head=1)

    def test_missing_read_requires_normalization_for_a_proof(self):
        observed = dict(status="OBSERVED", verdict="UNDEFINED", steps=2, ones=0, nonblank=2)
        self.assertEqual(verify(score(MISSING, start="B", steps=2)), observed)
        for method in COMPRESSED:
            with self.subTest(method=method):
                first = score(MISSING, start="B", method=method)
                self.assertEqual(verify(first), UNKNOWN)
                self.assertEqual(verify(resume(first, steps=2)), observed)
                with self.assertRaises(ValueError):
                    resume(first, method=method, effort="standard")
                record = score(MISSING, start="B", method=method, undefined="1RZ")
                self.assertEqual(verify(record), halt("3", "1", "2"))
                self.reject(record, input=dict(record["input"], undefined="stop"))

    def test_paired_includes_the_final_write(self):
        for table, expected in (("2RZ------", halt("1", "0", "1")),
                                (HALT.replace("2RZ", "0LZ"), halt("3", "0", "1")),
                                (HALT.replace("2RZ", "1RZ"), halt("3", "1", "2"))):
            with self.subTest(table=table):
                self.assertEqual(verify(score(table, method="paired")), expected)

    def test_nonhalting_proofs_have_no_score(self):
        methods = ("paired", "frontier")
        if _cbuild.have_compiler():
            methods += ("ngram", "repwl", "far")
        for method in methods:
            with self.subTest(method=method):
                record = score("1RA1RA", method=method)
                self.assertEqual(verify(record), dict(UNKNOWN, status="VERIFIED", verdict="NONHALT"))
                self.reject(record, nonblank="0")

    def test_binary_trace_counts(self):
        record = score("1RB1LB_1LA1RZ", method="trace")
        self.assertEqual(verify(record), halt("6", "4", "4"))
        self.reject(record, nonblank="3")
