"""Resume open searches without repeating exhausted settings."""

import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bbsolver import analyze, prove, resume, save, verify
from bbsolver.report import _digest

SIX = "1RB1LB_1LA1RZ"
UNKNOWN = [dict(verdict="UNKNOWN", rejected=False, checked=False)]


class TestResume(unittest.TestCase):
    def test_literal_keeps_original_observation(self):
        first = analyze(SIX, steps=2)
        self.assertEqual(verify(first)["status"], "UNKNOWN")
        next_run = resume(first)
        self.assertEqual(verify(next_run)["steps"], 6)
        self.assertEqual(next_run["history"][0]["sha256"], first["sha256"])
        self.assertEqual(first["observation"]["steps"], 2)
        with self.assertRaises(ValueError):
            resume(first, steps=2)

    @patch("bbsolver.decide.decide_pairs", return_value=UNKNOWN)
    def test_far_exhausted_even_after_method_switch(self, decide):
        first = prove(SIX, method="far", effort="quick")
        for options in ({}, dict(effort="exhaustive")):
            with self.assertRaisesRegex(ValueError, "exhausted"):
                resume(first, **options)
        literal = resume(first, steps=2)
        self.assertEqual(literal["options"]["method"], "literal")
        with self.assertRaisesRegex(ValueError, "exhausted"):
            resume(literal, method="far")
        decide.assert_called_once()

    @patch("bbsolver.decide.decide_pairs", return_value=UNKNOWN)
    def test_repwl_wide_requires_larger_budget(self, decide):
        first = prove(SIX, method="repwl", effort="quick")
        with self.assertRaisesRegex(ValueError, "--effort exhaustive"):
            resume(first)
        decide.assert_called_once()
        wide = resume(first, effort="exhaustive")
        self.assertTrue(wide["attempts"])
        self.assertTrue(all("wide-repwl" in a["method"] for a in wide["attempts"]))
        with self.assertRaisesRegex(ValueError, "exhausted"):
            resume(wide)

    @patch("bbsolver.decide.decide_pairs", return_value=UNKNOWN)
    def test_ngram_uses_all_history(self, decide):
        quick = prove(SIX, method="ngram", effort="quick")
        standard = resume(quick)
        with TemporaryDirectory() as directory:
            path = Path(directory, "standard.bbc")
            save(standard, path)
            wide = resume(path)
        self.assertEqual(wide["options"]["effort"], "exhaustive")
        self.assertEqual([r["sha256"] for r in wide["history"]], [quick["sha256"], standard["sha256"]])
        names = [a["method"] for run in (quick, standard, wide) for a in run["attempts"]]
        self.assertEqual(len(set(names)), decide.call_count)
        self.assertEqual(verify(wide)["status"], "UNKNOWN")

    @patch("bbsolver.decide.decide_pairs", return_value=UNKNOWN)
    def test_changed_settings_and_versions_retry(self, _decide):
        first = prove(SIX, method="far", effort="quick")
        for change in ("parameters", "version"):
            old = deepcopy(first)
            if change == "parameters":
                old["attempts"][0]["parameters"] = dict(old["attempts"][0]["parameters"], nodes=1)
            else:
                old["version"] = "older"
            old["sha256"] = _digest(old)
            self.assertEqual(resume(old)["attempts"], first["attempts"])

    @patch("bbsolver.decide.decide_pairs", return_value=UNKNOWN)
    def test_results_do_not_share_mutable_settings_or_history(self, _decide):
        first = prove(SIX, method="far", effort="quick")
        second = resume(first, method="literal", steps=2)
        third = resume(second, steps=6)
        first["attempts"][0]["parameters"]["nodes"] = 1
        self.assertEqual(verify(second)["status"], "UNKNOWN")
        second["history"][0]["options"]["steps"] = 1
        second["observation"]["head"] = 99
        self.assertEqual(verify(third)["steps"], 6)
        self.assertEqual(prove(SIX, method="far")["attempts"], third["history"][0]["attempts"])

    @patch.dict(os.environ, BBSOLVER_NATIVE="0")
    def test_unavailable_can_retry_or_switch_to_literal(self):
        first = prove(SIX, method="far", effort="exhaustive")
        self.assertEqual(first["attempts"][0]["outcome"], "UNAVAILABLE")
        self.assertEqual(resume(first)["attempts"], first["attempts"])
        self.assertEqual(verify(resume(first, steps=6))["steps"], 6)
        with self.assertRaisesRegex(ValueError, "--steps"):
            resume(first, method="far", steps=6)

    def test_auto_needs_more_steps_when_only_literal_applies(self):
        for machine, tape in (("0RA0RA", "1"), ("_".join(["0RA0RA"] * 8600), "")):
            first = prove(machine, method="auto", tape=tape, effort="quick", steps=1)
            with self.assertRaisesRegex(ValueError, "increase the step budget"):
                resume(first, method="auto", effort="standard", steps=1)

    @patch.dict(os.environ, BBSOLVER_NATIVE="0")
    def test_literal_budget_must_grow(self):
        first = prove(SIX, steps=2)
        for options in (dict(effort="quick"), dict(effort="exhaustive", steps=2),
                        dict(effort="exhaustive", steps=1)):
            with self.assertRaises(ValueError):
                resume(first, **options)
        self.assertEqual(verify(resume(first, method="auto", steps=6))["steps"], 6)
        prepared = prove(SIX, method="auto", effort="quick", head=1, steps=2)
        with self.assertRaises(ValueError):
            resume(prepared, method="auto", effort="standard", steps=2)
