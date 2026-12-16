"""Exercise command dispatch with terminal and redirected streams on any OS."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shlex
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bbsolver import analyze, load, save
from bbsolver.cli import main
from bbsolver.cli.examples import EXAMPLES
from bbsolver.cli.registry import BASE_COMMANDS, BY_NAME


class CommandCase(unittest.TestCase):
    def capture(self, *args, data="", terminal=False, expected=0):
        stdout = io.StringIO()
        stderr = io.StringIO()
        stdout.isatty = lambda: terminal
        with (
            io.TextIOWrapper(io.BytesIO(data.encode()), encoding="utf-8") as stdin,
            patch.object(sys, "stdin", stdin),
            redirect_stdout(stdout), redirect_stderr(stderr),
            patch.dict(os.environ, NO_COLOR="1", COLUMNS="100"),
        ):
            try:
                code = main(list(map(str, args)))
            except SystemExit as exc:
                code = exc.code
        self.assertEqual(0 if code is None else code, expected, (args, stdout.getvalue(), stderr.getvalue()))
        if expected == 2:
            self.assertTrue(stderr.getvalue().strip())
            self.assertNotIn("Traceback", stderr.getvalue())
        else:
            self.assertEqual(stderr.getvalue(), "")
        return stdout.getvalue(), stderr.getvalue()

    def invoke(self, *args, expected=0, **kwargs):
        out, err = self.capture(*args, expected=expected, **kwargs)
        if expected == 2:
            self.assertEqual(out, "")
            return err
        return out


class InterfaceTests(CommandCase):
    def test_help_for_every_command_and_action(self):
        pages = {("help",), ("commands",), ("doctor",), ("hardware",)}
        pages.update((c.name,) for c in BASE_COMMANDS)
        for name in ("sweep", "packed", "nested", "paired", "reach", "countdown"):
            pages.update({(name, "discover"), (name, "check")})
        for name, actions in {
            "search": ("neighbors", "scan", "rank"),
            "crossing": ("discover", "prove", "check"),
            "frontier": ("discover", "detect", "check", "local"),
            "guard": ("blank", "check-blank", "discover", "check"),
            "sync": ("discover", "check", "group", "check-group"),
        }.items():
            pages.update((name, action) for action in actions)

        self.assertEqual(self.invoke("commands", "--json"), self.invoke("methods", "--json"))
        self.assertEqual(set(EXAMPLES), pages)
        self.assertEqual(self.invoke(), self.invoke("--help"))
        formats = {"run", "score", "batch", "accel", "decide", "check-cert", "discover-trace", "check-trace"}
        for page in sorted(EXAMPLES):
            with self.subTest(page=page):
                output = self.invoke(*page, "--help")
                self.assertEqual(self.invoke("help", *page), output)
                # Both spellings share the same parser and discovery example.
                prefix = ("frontier", "discover") if page == ("frontier", "detect") else page
                self.assertIn(" ".join(("bbsolver", *prefix)), output)
                self.assertIn("Example", output)
                lines = EXAMPLES[page].splitlines()
                for line in lines:
                    self.assertIn(line, output)
                self.assertEqual(shlex.split(lines[-1])[:len(prefix) + 1], ["bbsolver", *prefix])
                if len(page) == 2 or (page and page[0] in formats):
                    self.assertIn("--json", output)
                    self.assertIn("--human", output)
                if page in (("decide",), ("check-cert",)):
                    self.assertIn("--tsv", output)

    def test_similar_commands_actions_and_options_are_suggested(self):
        for args, correction in (
            (("canoncialize",), "canonicalize"),
            (("help", "doctr"), "doctor"),
            (("nested", "dsicover"), "discover"),
            (("search", "sacn"), "scan"),
            (("help", "guard", "chek-blank"), "check-blank"),
            (("run", "1RZ---", "--stpes=1"), "--steps"),
            (("reach", "discover", "------", "--targte=-1"), "--target"),
        ):
            with self.subTest(args=args):
                error = self.invoke(*args, expected=2)
                self.assertIn(args[-1].partition("=")[0], error)
                self.assertIn(f"Did you mean '{correction}'", error)

    def test_help_rejects_extraneous_actions(self):
        for command in ("help", "doctor", "commands", "hardware", "run"):
            with self.subTest(command=command):
                error = self.invoke("help", command, "check", expected=2)
                self.assertIn(command, error)

    def test_missing_first_slot_and_negative_integers(self):
        for args in (("---1RZ", "--tape", "1"), ("--tape=1", "---1RZ")):
            with self.subTest(args=args):
                row = json.loads(self.invoke("run", *args, "--steps", "1"))
                self.assertEqual((row["status"], row["ones"]), ("HALT", 1))
        row = json.loads(self.invoke("run", "------", "--head", "-3", "--steps", "1"))
        self.assertEqual((row["status"], row["head"]), ("UNDEFINED", -3))
        row = json.loads(self.invoke("run", "---1RB_1RZ---", "--tape", "1", "--steps", "2"))
        self.assertEqual((row["status"], row["ones"]), ("HALT", 2))

        if BY_NAME["search"].sat:
            with patch("bbsolver.cli.synthesis.run_cli") as handler:
                for action in ((), ("synthesize",)):
                    self.invoke("search", *action, "double4", "--states=2", "--base", "---1RZ")
                    parsed = handler.call_args.args[0]
                    self.assertEqual((parsed.action, parsed.states, parsed.base), ("synthesize", [2], "---1RZ"))

    def test_two_tables_beginning_with_missing_slots(self):
        with TemporaryDirectory() as tmp:
            proof = Path(tmp, "matched.json")
            self.invoke("sync", "discover", "---1RZ", "------", "--states", "A:A",
                        "--site", "any", "--count", "1", "--out", str(proof))
            self.assertTrue(proof.is_file())

    def test_terminal_discovery_and_redirected_proof_replay(self):
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp, "proof.json"))
            output = self.invoke("nested", "discover", "1RZ---", "--out", path, terminal=True)
            self.assertTrue(output.startswith("HALT"))
            replay = ("nested", "check", "1RZ---")
            claim = json.loads(self.invoke(*replay, path))
            self.assertEqual((claim["verdict"], claim["steps"]), ("HALT", "1"))
            explicit = self.invoke(*replay, "--certificate", path, "--json", terminal=True)
            self.assertEqual(json.loads(explicit), claim)
            self.assertTrue(self.invoke(*replay, path, "--human").startswith("HALT"))

    def test_output_defaults_and_explicit_formats(self):
        for args, data, key, statuses in (
            (("run", "1RZ---", "--steps", "1"), "", "status", ["HALT"]),
            (("accel", "1RZ---", "--python"), "", "verdict", ["HALT"]),
            (("batch", "-", "--steps", "1", "--backend", "python"),
             "1RZ---\n------\n1RA---\n", "status", ["HALT", "UNDEFINED", "STEP_LIMIT"]),
        ):
            with self.subTest(command=args[0]):
                results = []
                for terminal, flags in ((False, ()), (True, ("--json",))):
                    records = self.invoke(*args, *flags, data=data, terminal=terminal)
                    rows = [json.loads(line) for line in records.splitlines()]
                    self.assertEqual([row[key] for row in rows], statuses)
                    for row in rows:
                        row.pop("seconds", None)
                    results.append(rows)
                self.assertEqual(results[0], results[1])
                for terminal, flags in ((True, ()), (False, ("--human",))):
                    output = self.invoke(*args, *flags, data=data, terminal=terminal)
                    self.assertFalse(output.lstrip().startswith("{"))
                    if args[0] == "batch":
                        for status, line in zip(statuses, output.splitlines(), strict=True):
                            self.assertIn(status, line)
                    else:
                        self.assertIn(statuses[0], output)
                self.invoke(*args, "--human", "--json", data=data, expected=2)


SIX = "1RB1LB_1LA1RZ"
STREAM_COMMANDS = (("analyze",), ("prove",), ("score",), ("search", "scan"), ("search", "rank"))


class ResultCommands(CommandCase):
    def test_stream_overrides(self):
        data = "1RZ---_0RB--- B\n"
        for cmd in ("analyze", "prove", "score"):
            args = (cmd, "-", "--steps", "1")
            human = self.invoke(*args, data=data, terminal=True)
            suffix = ["observed"] if cmd == "score" else []
            self.assertEqual(human.split(), ["1RZ---_0RB---", "B", "UNKNOWN", "1", "step", *suffix])
            out = self.invoke(*args, "--start", "A", data=data)
            self.assertEqual(json.loads(out)["verdict"], "HALT")
            for start in ("", "Z", "all", "C"):
                with self.subTest(cmd=cmd, start=start):
                    self.invoke(*args, "--start", start, data=data, expected=2)

    def test_empty_pipeline_validates_options(self):
        empty = "# no hits\n"
        for args in STREAM_COMMANDS:
            self.assertEqual(self.invoke(*args, "-", data=empty), "")
            for start in ("", "Z"):
                with self.subTest(args=args, start=start):
                    self.invoke(*args, "-", "--start", start, data=empty, expected=2)
            if args[0] == "search":
                self.invoke(*args, "-", "--start", "[256]", data=empty, expected=2)
            else:
                self.invoke(*args, "-", "--steps", "-1", data=empty, expected=2)
                self.invoke(*args, "-", "--steps", "1", "--method", "trace", data=empty, expected=2)

    def test_duplicate_json_start(self):
        row = '{"table":"1RZ1RZ_0RB0RB","start":"A","start":"B"}\n'
        for args in STREAM_COMMANDS:
            with self.subTest(args=args):
                err = self.invoke(*args, "-", "--steps", "2", data=row, expected=2)
                self.assertIn("duplicate JSON key", err)

    def test_partial_stream(self):
        data = "1RZ---\n# second record\n1RZ--- B\n1RZ---\n"
        for cmd in ("prove", "score"):
            with self.subTest(cmd=cmd):
                out, err = self.capture(cmd, "-", "--steps", 1, data=data, expected=2)
                self.assertEqual(json.loads(out)["status"], "VERIFIED")
                self.assertIn("record 2", err)

    def test_score_stream(self):
        data = "2RB------_1LZ------\n2RB------_1LZ------ B\n------\n1RA---\n"
        output = self.invoke("score", "-", "--steps", 2, data=data)
        rows = [json.loads(line) for line in output.splitlines()]
        self.assertEqual([(r["input"]["start"], r["verdict"], r["steps"], r["ones"], r["nonblank"])
                          for r in rows], [
            ("A", "HALT", 2, 1, 2), ("B", "HALT", 1, 1, 1),
            ("A", "UNDEFINED", 0, 0, 0), ("A", "UNKNOWN", None, None, None),
        ])
        self.assertEqual(rows[2]["status"], "OBSERVED")

    def test_terminal_counts(self):
        for cmd in ("analyze", "prove", "score"):
            with self.subTest(cmd=cmd):
                out = self.invoke(cmd, "2RZ------", "--tape", "1", "--head", -1, "--steps", 1, terminal=True)
                self.assertIn("1 step  1 one  2 nonblank", out)
        for method, note in (("literal", "normalized 1RZ"), ("paired", "missing slots use 1RZ")):
            with self.subTest(method=method):
                out = self.invoke("score", "------", "--undefined", "1RZ", "--method", method, "--human")
                self.assertIn("1 step  1 one  1 nonblank", out)
                self.assertIn(note, out)

    def test_resume_and_verify_score(self):
        with TemporaryDirectory() as tmp:
            first, final = Path(tmp, "open.bbc"), Path(tmp, "done.bbc")
            self.invoke("score", "2RB------_1LZ------", "--steps", 1, "--out", first)
            self.invoke("verify", first, expected=3)
            self.invoke("resume", first, "--method", "nested", "--out", final)
            self.assertIn("2 nonblank", self.invoke("inspect", final, "--human"))
            self.assertEqual(json.loads(self.invoke("verify", final)),
                             dict(status="VERIFIED", verdict="HALT", steps="2", ones="1", nonblank="2"))

    def test_file_errors(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "proof.bbc")
            for target in (tmp, path):
                self.assertIn(str(target), self.invoke("verify", target, expected=2))
            for cmd in ("analyze", "score"):
                with self.subTest(cmd=cmd):
                    err = self.invoke(cmd, "-", "--json", "--out", path, data="1RZ---\n", expected=2)
                    self.assertIn("--out", err)
                    self.assertFalse(path.exists())
            path.write_text("{}", encoding="ascii")
            self.assertEqual(json.loads(self.invoke("verify", path, expected=1))["status"], "REJECTED")
            self.assertTrue(self.invoke("verify", path, expected=1, terminal=True).startswith("REJECTED"))

    def test_saved_result_lifecycle(self):
        with TemporaryDirectory() as folder:
            path = Path(folder, "open.bbc")
            saved = self.invoke("analyze", SIX, "--out", path, "--human", "--steps", 2)
            self.assertIn("UNKNOWN", saved)
            self.assertEqual(json.loads(self.invoke("inspect", path)), load(path))
            self.invoke("verify", path, expected=3)
            self.assertIn("score", self.invoke("resume", path, "--method", "nested", expected=2))
            self.assertIn("VERIFIED", self.invoke("resume", path, "--human"))
            path.write_text(path.read_text().replace(SIX, "1RZ1RZ"))
            self.assertEqual(json.loads(self.invoke("verify", path, expected=1))["status"], "REJECTED")
            self.assertIn("UNDEFINED", self.invoke("analyze", "---1RZ", "--human"))

    def test_search_pipeline(self):
        with TemporaryDirectory() as folder:
            path = Path(folder, "seed.bbc")
            save(analyze(SIX, start="B"), path)
            args = ("search", "nearby", path, "--limit", 3)
            pairs = self.invoke(*args, "--pairs")
            human = self.invoke(*args, "--human")
            self.assertEqual([line.split(" changed ")[0] for line in human.splitlines()], pairs.splitlines())
            self.assertEqual(len(pairs.splitlines()), 3)
            self.assertTrue(all(p.endswith(" B") for p in pairs.splitlines()))
            rows = self.invoke("analyze", "-", "--steps", 6, "--json", data=pairs)
            self.assertEqual([json.loads(line)["input"]["start"] for line in rows.splitlines()], ["B"] * 3)
