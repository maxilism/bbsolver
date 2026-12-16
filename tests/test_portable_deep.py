"""Restart safety and independent replay of staged results."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bbsolver import _cbuild, deep, trace_cli

BB2 = "1RB1LB_1LA1RZ"
LOOP = "0RB0RB_0LA0LA"
CASE = ("first", BB2, "A", "")


class CaseTests(unittest.TestCase):
    def test_case_list_preserves_metadata(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "cases.tsv")
            path.write_text(f"# header\n{BB2} A\nx\t{LOOP}\tB\tcycle\n", encoding="utf-8")
            self.assertEqual(deep.read_cases(path), [("00002", BB2, "A", ""), ("x", LOOP, "B", "cycle")])
            for bad in (BB2, f"{BB2} C", f"same {BB2} A\nsame {LOOP} B"):
                path.write_text(bad + "\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    deep.read_cases(path)

    def test_invalid_limits_before_build(self):
        with TemporaryDirectory() as tmp, patch.object(_cbuild, "build", side_effect=AssertionError):
            for options in (dict(stages=[]), dict(stages=[2, 1]), dict(stages=[0]), dict(stages=[2**63]),
                            dict(jobs=0), dict(jobs=True), dict(mem_mib=15), dict(span=0),
                            dict(replay_cap=-1), dict(probe_seconds=float("nan")),
                            dict(trace_seconds=-1), dict(trace_seconds=5, trace_max_actions=0)):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    deep.DeepRun([CASE], tmp, **({"stages": [10]} | options))


@unittest.skipUnless(_cbuild.have_compiler(), "needs a C compiler")
class DeepTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.results = self.root / "results.tsv"
        self.ledger = self.root / "trace-results.tsv"
        self.done = self.root / "DONE"
        self.logs = []

    def job(self, cases=(CASE,), stages=(1, 10), seconds=10, **kw):
        task = deep.DeepRun(list(cases), self.root, stages, jobs=1, mem_mib=16,
                            method="raw", trace_seconds=seconds, log=self.logs.append, **kw)
        # Skip throughput calibration while keeping the actual simulators and checker.
        task.measure_raw_rate = lambda: 300_000_000
        return task

    def proof(self):
        return next((self.root / "traces").glob("*.trace"))

    def test_resume_skips_completed_stages_and_binds_identity(self):
        with patch.object(trace_cli, "isolated_worker", side_effect=AssertionError):
            summary = self.job(seconds=0).run()
        self.assertEqual(summary["certified"], 1)
        self.assertNotIn("trace_certified", summary)
        self.assertFalse(self.ledger.exists())
        rows = self.results.read_text(encoding="utf-8").splitlines()
        self.assertEqual([r.split("\t")[1] for r in rows], ["0", "1", "10"])
        self.assertIn("HALT\t6\t4", rows[-1])
        original = self.results.read_bytes()
        with self.results.open("ab") as stream:
            stream.write(b"truncated\t10\tV")
        job = self.job(seconds=0)
        with patch.object(job, "run_raw", side_effect=AssertionError):
            self.assertEqual(job.run()["certified"], 1)
        self.assertEqual(self.results.read_bytes(), original)
        with self.assertRaises(ValueError):
            self.job(cases=[("first", BB2, "B", "")])

    def test_native_proof_has_priority(self):
        cases = [CASE, ("other", BB2, "B", ""), ("loop", LOOP, "A", "")]
        with patch.object(trace_cli, "isolated_worker", side_effect=AssertionError):
            summary = self.job(cases, stages=[10]).run()
        self.assertEqual(summary["final_verdicts"], {"HALT": 2, "NH_GRAPH": 1})
        self.assertEqual(summary["trace_certified"], 0)
        self.assertFalse(self.ledger.exists())

    def test_upgrade_unverified_lead_without_overwriting_history(self):
        first = self.job(stages=[10], seconds=0, replay_cap=0).run()
        self.assertEqual(first["unverified"], 1)
        original = self.results.read_bytes()
        second = self.job(stages=[10], replay_cap=0).run()
        self.assertEqual((second["unverified"], second["trace_certified"]), (0, 1))
        self.assertEqual(self.results.read_bytes(), original)
        row = self.ledger.read_text(encoding="utf-8").strip().split("\t")
        self.assertEqual(row[6:11], ["HALT", "6", "4", "m=trace", "c=block-trace"])
        self.assertEqual(row[11], "sha256=" + hashlib.sha256(self.proof().read_bytes()).hexdigest())

    def test_resume_rechecks_proof_and_recovers_torn_append(self):
        self.assertEqual(self.job().run()["trace_certified"], 1)
        before = self.ledger.read_bytes()
        with self.ledger.open("ab") as stream:
            stream.write(b"partial\t0.0\tV")
        with patch.object(trace_cli, "isolated_worker", wraps=trace_cli.isolated_worker) as worker:
            self.assertEqual(self.job().run()["trace_certified"], 1)
        self.assertEqual([call.args[0]["mode"] for call in worker.call_args_list], ["check-trace"])
        self.assertEqual(self.ledger.read_bytes(), before)

    def test_rehashed_forgery_is_rejected(self):
        self.job().run()
        proof = self.proof()
        forged = proof.read_bytes().replace(b" 6 4", b" 7 4")
        checksum = hashlib.sha256(forged).hexdigest()
        proof.with_name(checksum + ".trace").write_bytes(forged)
        text = self.ledger.read_text(encoding="utf-8").replace(proof.stem, checksum)
        self.ledger.write_text(text.replace("\t6\t4\t", "\t7\t4\t"), encoding="utf-8", newline="\r\n")
        summary = self.job().run()
        self.assertEqual((summary["failed_runs"], summary["certified"]), (1, 0))
        self.assertFalse(self.done.exists())

    def test_worker_failure_and_interrupted_commit_can_be_retried(self):
        for response in ({"verdict": "ERROR"}, {"verdict": "HALT"}):
            with patch.object(trace_cli, "isolated_worker", return_value=response):
                self.assertEqual(self.job().run()["failed_runs"], 1)
            self.assertFalse(self.ledger.exists())
            self.assertFalse(self.done.exists())
        task = self.job()
        with patch.object(task.trace, "_commit", side_effect=OSError("interrupted")):
            self.assertEqual(task.run()["failed_runs"], 1)
        self.assertTrue(self.proof().exists())
        self.assertFalse(self.ledger.exists())
        self.assertEqual(self.job().run()["trace_certified"], 1)

    def test_read_only_audit_cli(self):
        cases = self.root / "cases.tsv"
        cases.write_text("first\t" + BB2 + "\tA\n", encoding="utf-8")
        command = [sys.executable, "-BO", "-m", "bbsolver", "deep", cases,
                   "--out", self.root, "--check-traces"]

        def audit(expected):
            p = subprocess.run(command, capture_output=True, text=True, timeout=30)
            self.assertEqual(p.returncode, expected, p.stderr)
            self.assertNotIn("Traceback", p.stderr)
            return p.stdout

        self.job(stages=(1,), trace_max_actions=1).run()
        self.assertEqual(json.loads(audit(3)), {"trace_misses": 1, "trace_certified": 0})
        self.job().run()
        ledger = self.ledger.read_bytes()
        self.assertEqual(json.loads(audit(0)), {"trace_misses": 0, "trace_certified": 1})
        self.proof().unlink()
        self.assertEqual(audit(2), "")
        self.assertEqual(self.ledger.read_bytes(), ledger)
