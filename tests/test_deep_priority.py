"""Saved search signals affect submission order only."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bbsolver import _cbuild, deep, discovery

BB2 = "1RB1LB_1LA1RZ"
MISSING = "1RB1LB_1LA---"


def observation(table=BB2, start="A", signal="retreat", count=1, **fields):
    counts = dict(retreat=0, geometric=0, accelerating=0)
    if signal != "none":
        counts[signal] = count
    row = dict(table=table, start=start, signal=signal, counts=counts, scope="blank",
               status="STEP_LIMIT", undefined="stop")
    row.update(fields)
    return row


class PriorityTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ranks = self.root / "signals.jsonl"
        self.source = self.root / "cases.txt"
        self.source.write_text(f"# comment\n{BB2} A\n{BB2} B\nother\t{MISSING}\tA\tfamily\n",
                               encoding="utf-8")

    def save(self, *rows):
        self.ranks.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_exact_identity_duplicate_cases_and_stable_ties(self):
        cases = deep.read_cases(self.source)
        cases.append(("copy", BB2, "B", "different family"))
        self.save(observation(MISSING, count=2, undefined="1RZ"),
                  observation(start="B", count=2, status="SPAN_LIMIT"),
                  observation(start="B", signal="accelerating", count=90),
                  observation(start="A", signal="geometric", count=50),
                  observation(MISSING, "B", count=500))
        ordered = deep.prioritize_cases(cases, self.ranks)
        self.assertEqual([c[0] for c in ordered], ["00003", "other", "copy", "00002"])
        self.assertCountEqual(ordered, cases)
        self.assertEqual(cases[0][0], "00002")

    def test_live_counts_only_and_prepared_probe_ignored(self):
        cases = deep.read_cases(self.source)
        halted = discovery.scan(BB2, backend="python")
        self.assertEqual(halted["status"], "HALT")
        self.save(halted, observation(status="UNDEFINED", count=99),
                  observation(start="B", signal="none", probe=observation(scope="prepared")),
                  observation(MISSING, count=1))
        self.assertEqual(deep.prioritize_cases(cases, self.ranks), [cases[2], *cases[:2]])
        self.save(observation(count=1), observation(start="B", count=2))
        self.assertEqual(deep.prioritize_cases(cases, self.ranks), [cases[1], cases[0], cases[2]])
        self.save()
        self.assertEqual(deep.prioritize_cases(cases, self.ranks), cases)

    def test_invalid_rows_report_the_line(self):
        for row in (None, {}, observation(scope="prepared"), observation(status="UNKNOWN"),
                    observation(signal="unexpected"), observation(count=True), observation(count=-1),
                    observation(undefined="other"), observation(start=1), observation(counts=[])):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, r"signals\.jsonl:2:"):
                self.save(observation(), row)
                deep.prioritize_cases(deep.read_cases(self.source), self.ranks)
        for text in ('{"table":"one","table":"two"}', '{"table":'):
            self.ranks.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"signals\.jsonl:1:"):
                deep.prioritize_cases([], self.ranks)

    @unittest.skipUnless(_cbuild.have_compiler(), "needs a C compiler")
    def test_resume_reorders_only_pending_work_and_preserves_proofs(self):
        parser = argparse.ArgumentParser()
        deep.add_subparser(parser.add_subparsers(dest="mode"))

        def run(directory, stages, ranked):
            out = self.root / directory
            words = ["deep", str(self.source), "--out", str(out), "--jobs", "1",
                     "--method", "raw", "--stages", *stages]
            if ranked:
                words += ["--priority-jsonl", str(self.ranks)]
            reports = []
            # Keep the real decider, checker and ledger, skipping only calibration.
            with patch.object(deep.DeepRun, "measure_raw_rate", return_value=1):
                deep.run_cli(parser.parse_args(words), reports.append)
            text = (out / "results.tsv").read_text(encoding="utf-8")
            return reports[0], [line.split("\t") for line in text.splitlines()]

        plain, baseline = run("plain", ["1", "8"], False)
        self.assertEqual([r[0] for r in baseline[:3]], ["00002", "00003", "other"])
        self.save(observation(start="B"))
        _, first = run("ranked", ["1"], True)
        self.assertEqual([r[0] for r in first], ["00003", "00002", "other"] * 2)
        self.save(observation(MISSING))
        resumed, rows = run("ranked", ["1", "8"], True)
        self.assertEqual(rows[:len(first)], first)
        self.assertEqual([r[0] for r in rows[len(first):]], ["other", "00002", "00003"])
        self.assertEqual(resumed, plain)
        self.assertEqual(resumed["certified"], 3)
        self.assertCountEqual([r[:2] + r[3:] for r in rows], [r[:2] + r[3:] for r in baseline])
        self.assertEqual(run("ranked", ["1", "8"], False)[1], rows)
