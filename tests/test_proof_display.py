"""Check the claims a terminal summary makes about a saved proof or a partial run."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bbsolver.cli import main
from bbsolver.cli.proof_display import format_proof


class ProofDisplayTests(unittest.TestCase):
    def summary(self, mode, record, out=None):
        original = deepcopy(record)
        text = format_proof(mode, record, out=out)
        self.assertEqual(record, original)
        self.assertTrue(text.startswith(record.get("verdict") or record["status"]))
        self.assertIn("--json", text)
        return text

    def test_terminal_read_and_live_prefix(self):
        for verdict in ("EXPLICIT", "MISSING"):
            text = self.summary("paired", dict(verdict=verdict, steps="0", slot="A0", head="0"))
            self.assertIn("terminal read", text)
            self.assertIn("0 steps", text)
            self.assertNotIn("HALT", text)
        text = self.summary("nested", dict(verdict="PREFIX", state="B", head="1", steps="1",
                                           next_kind="explicit", runs=[["0110", "123456789"]]))
        self.assertIn("live prefix", text)
        self.assertIn("1 step ", text)
        self.assertNotIn("123456789", text)

    def test_exact_counts_and_normalization(self):
        for mode, field in (("sweep", "halt_kind"), ("packed", "halt_kind"), ("nested", "kind"),
                            ("countdown", "kind")):
            with self.subTest(mode=mode):
                text = self.summary(mode, dict(verdict="HALT", steps="12345", ones="0",
                                                nonblank="2", **{field: "normalized"}))
                for item in ("normalized 1RZ", "12,345 steps", "ones 0", "nonblank 2"):
                    self.assertIn(item, text)

    def test_trace_clock_beyond_python_decimal_limit(self):
        clock = "1" + "0" * 9_999
        for mode in ("discover-trace", "check-trace"):
            text = self.summary(mode, dict(verdict="HALT", check="block-trace", args=[clock, "7"]))
            self.assertIn("10,000 digits", text)
            self.assertIn("ones 7", text)
            self.assertLess(len(text), 200)

    def test_local_period_and_ranked_arrival(self):
        local = self.summary("frontier", dict(verdict="LOCAL_ONLY", details=dict(period=3, side="L")))
        self.assertIn("reachability", local)
        self.assertNotIn("forever", local)
        arrival = self.summary("reach", dict(verdict="ARRIVED", head=-70, steps=None, kind="rank",
                                             launch_steps=2, state="A", read=0, next_kind="halt"))
        self.assertIn("live arrival", arrival)
        self.assertIn("arrival time unknown", arrival)
        self.assertIn("head -70", arrival)
        self.assertNotIn("HALT", arrival)

    def test_inconclusive_search_can_still_save_a_prefix(self):
        text = self.summary("countdown", dict(verdict="UNKNOWN", reason="verified finite prefix only",
                                               frontier=dict(steps="24", head="-9"), file="prefix.txt"))
        self.assertIn("open", text)
        self.assertIn("24 steps", text)
        self.assertIn("prefix.txt", text)
        for status in ("UNKNOWN", "REJECTED", "ERROR"):
            text = self.summary("frontier", dict(verdict=status, reason="work_limit"), "unused")
            self.assertIn("work limit", text)
            self.assertNotIn("unused", text)
        error = self.summary("sweep", dict(verdict="ERROR", reason="missing my_file.txt"))
        self.assertIn("my_file.txt", error)

    def test_crossing_and_event_scope(self):
        local = self.summary("crossing", dict(status="LOCAL_CROSSING"), "one.cut")
        self.assertIn("one.cut", local)
        self.assertNotIn("forever", local)
        growth = self.summary("crossing", dict(status="NH_PREPARED", milestone=dict(time=30, ones=5)))
        self.assertIn("prepared tape", growth)
        self.assertIn("time 30", growth)
        events = self.summary("guard", dict(status="BLANK_EVENTS", times={"A:[0]": list(range(100))}))
        self.assertIn("100 total", events)
        self.assertNotIn("99", events)
        self.assertNotIn("forever", events)
        visits = self.summary("sync", dict(status="MATCHED_LANDMARKS", count=3, last=[2, 6, 0, 0, "A", 0]))
        self.assertIn("Finite match", visits)
        self.assertIn("candidate step 6", visits)

    def test_saved_frontier_path_and_json_bytes(self):
        with TemporaryDirectory() as folder:
            path = str(Path(folder, "outward shift.json"))
            with redirect_stdout(StringIO()) as display:
                main(["frontier", "discover", "1RA---", "--out", path, "--human"])
            self.assertIn(path, display.getvalue())
            command = ["frontier", "check", "1RA---", "--certificate", path]
            with redirect_stdout(StringIO()) as pipe:
                main(command)
            with redirect_stdout(StringIO()) as terminal:
                terminal.isatty = lambda: True
                main([*command, "--json"])
            self.assertEqual(terminal.getvalue(), pipe.getvalue())
            result = json.loads(pipe.getvalue())
            self.assertEqual(result["certificate"], json.loads(Path(path).read_text(encoding="ascii")))
            self.assertNotIn("file", result)

    def test_open_search_preserves_exit_code_and_creates_no_file(self):
        with TemporaryDirectory() as folder:
            path = Path(folder, "open.json")
            with redirect_stdout(StringIO()) as display, self.assertRaises(SystemExit) as stop:
                main(["frontier", "discover", "1RZ---", "--out", str(path), "--human"])
            self.assertEqual(stop.exception.code, 3)
            self.assertIn("UNKNOWN", display.getvalue())
            self.assertNotIn("Saved", display.getvalue())
            self.assertFalse(path.exists())
