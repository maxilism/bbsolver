"""End-to-end analysis and portable replay."""

import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bbsolver import Machine, _cbuild, analyze, load, prove, resume, save, verify
from bbsolver.report import _digest

SIX = "1RB1LB_1LA1RZ"
FIVE = "1RB1LC_1RC1RB_1RD0LE_1LA1LD_1RZ0LA"


def revised(record, **changes):
    result = dict(record, **changes)
    result["sha256"] = _digest(result)
    return result


class TestAnalysis(unittest.TestCase):
    def reject(self, original, path, replacement):
        record = copy.deepcopy(original)
        node = record
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = replacement
        with self.assertRaises(ValueError):
            verify(revised(record))

    def test_literal(self):
        result = analyze(Machine(SIX), steps=6)
        self.assertEqual(verify(result), dict(status="VERIFIED", verdict="HALT", steps=6, ones=4))
        for path, value in [(("input", "start"), "B"), (("input", "table"), "0RB1LB_1LA1RZ"),
                            (("ones",), 5), (("steps",), 7), (("observation", "head"), False),
                            (("options", "steps"), 5), (("proof", "kind"), "other")]:
            with self.subTest(path=path):
                self.reject(result, path, value)
        with self.assertRaises(ValueError):
            resume(result)

    def test_initial_configuration_and_boundary(self):
        case = dict(tape="1", head=-1, start="B", steps=1)
        record = analyze("---1RA2RZ_2RA------", **case)
        self.assertEqual(verify(record)["status"], "UNKNOWN")
        record = analyze("---1RA2RZ_2RA------", **dict(case, tape="0"))
        self.assertEqual(verify(record)["verdict"], "UNDEFINED")
        self.assertEqual(record["steps"], 1)
        record = analyze("---1RA2RZ_2RA------", **dict(case, tape="2", steps=2))
        self.assertEqual(verify(record)["ones"], 0)
        self.assertEqual(record["observation"]["nonblank"], 2)
        self.reject(record, ("input", "head"), 0)
        self.reject(record, ("input", "tape"), "")
        normalized = analyze("------", undefined="1RZ", steps=1)
        self.assertEqual(verify(normalized)["steps"], 1)
        self.assertEqual(normalized["observation"]["halt_kind"], "normalized")
        self.reject(normalized, ("input", "undefined"), "stop")
        self.assertEqual(verify(analyze("------", steps=0))["status"], "OBSERVED")

    def test_frontier_binds_blank_start(self):
        result = prove("1RA---", method="frontier")
        self.assertEqual(verify(result)["verdict"], "NONHALT")
        self.reject(result, ("input", "tape"), "1")
        self.reject(result, ("proof", "witness", "period"), 0)
        for options in (dict(method="trace"), dict(method="ngram"), dict(method="frontier", head=1)):
            with self.assertRaises(ValueError):
                prove("1RA---", **options)

    def test_trace_needs_no_compiler(self):
        with patch.dict(os.environ, BBSOLVER_NATIVE="0"):
            result = analyze(FIVE)
            self.assertEqual(result["proof"]["kind"], "trace")
            self.assertEqual(verify(result), dict(status="VERIFIED", verdict="HALT",
                                                  steps="47176870", ones="4098"))
            self.reject(result, ("proof", "witness"), result["proof"]["witness"][:50])
            self.reject(result, ("input", "start"), "B")

    @unittest.skipUnless(_cbuild.have_compiler(), "requires C for discovery")
    def test_native_methods_replay_without_compilation(self):
        for method, tag in (("ngram", "NH_NGRAM"), ("repwl", "NH_REPWL"), ("far", "NH_FAR")):
            with self.subTest(method=method):
                result = prove("0RA0RA", method=method)
                witness = result["proof"]["witness"]
                self.assertIn(tag, witness)
                with patch.dict(os.environ, BBSOLVER_NATIVE="0"):
                    self.assertEqual(verify(result)["verdict"], "NONHALT")
                    self.reject(result, ("proof", "witness"), witness + witness)
                    self.reject(result, ("input", "table"), "1RZ1RZ")

    def test_save_load(self):
        with TemporaryDirectory() as folder:
            path = Path(folder, "proof.bbc")
            result = analyze(SIX)
            save(result, path)
            with self.assertRaises(FileExistsError):
                save(analyze("------"), path)
            self.assertEqual(load(path), result)
            self.assertEqual(verify(path), verify(result))
            for bad in ('{"input":1,"input":2}', 'null', '[]', '{"format":"bbsolver/2"}'):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    load(path)


class ReportTests(unittest.TestCase):
    def test_missing_observation_cannot_skip_replay(self):
        for record in (analyze(SIX, steps=2), analyze("1RA---", method="auto", steps=2)):
            with self.assertRaises(ValueError):
                verify(revised(record, observation=None))
        record = analyze(SIX, steps=2)
        altered = revised(record, input=dict(record["input"], table="1RZ1RZ"))
        with self.assertRaisesRegex(ValueError, "observation mismatch"):
            verify(altered)

    def test_open_proof_search_needs_compatible_input(self):
        record = prove("1RZ1RZ", method="frontier")
        self.assertIsNone(record["observation"])
        self.assertEqual(verify(record)["status"], "UNKNOWN")
        with self.assertRaises(ValueError):
            verify(revised(record, input=dict(record["input"], head=1)))
        with self.assertRaises(ValueError):
            verify(revised(record, options=dict(record["options"], method="trace"),
                           input=dict(record["input"], table="[[null,null]]")))

    def test_truncated_observation_with_proof(self):
        record = analyze("1RA---", method="auto", steps=2)
        self.assertEqual(verify(record)["verdict"], "NONHALT")
        longer = dict(record["options"], steps=3)
        with self.assertRaises(ValueError):
            verify(revised(record, options=longer))

    def test_replay_counts_untouched_cells(self):
        for head in (-10**40, 2, 10**40):
            record = analyze("1RZ0RZ2RZ", tape="12121", head=head, steps=1)
            self.assertEqual(verify(record)["ones"], 2 if head == 2 else 4)
            self.assertEqual(record["observation"]["nonblank"], 4 if head == 2 else 6)

    def test_malformed_summary_cannot_be_loaded(self):
        halt = analyze(SIX, steps=6)
        for change in (dict(ones=None), dict(ones="4"), dict(ones=3), dict(verdict="UNKNOWN"),
                       dict(proof={"kind": "literal", "witness": {}}),
                       dict(observation={"steps": 6}), dict(history=[None]),
                       dict(options=dict(halt["options"], method="frontier"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                load(revised(halt, **change))
        missing = analyze("------", steps=0)
        with self.assertRaises(ValueError):
            load(revised(missing, verdict="HALT"))

    def test_unchecked_growth_and_history_cannot_establish_a_verdict(self):
        # Use a partial table on blank so no binary decider runs.
        record = analyze("1RB---_1RZ---", method="auto", steps=1, effort="quick")
        with self.assertRaises(ValueError):
            verify(revised(record, status="DISCOVERED", signal={"kind": "retreat"}))
        signal = dict(kind="retreat", witness=dict(kind="retreat"))
        lead = revised(record, status="DISCOVERED", signal=signal)
        self.assertEqual(verify(lead), dict(status="UNKNOWN", verdict="UNKNOWN", steps=None, ones=None))
        completed = resume(lead, steps=2)
        self.assertEqual(verify(completed)["verdict"], "HALT")
