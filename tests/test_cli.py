"""The module entry point, backend selection and command exit codes."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from bbsolver import __version__, _cbuild, run
from bbsolver.cli.registry import BASE_COMMANDS

BB2 = "1RB1LB_1LA1RZ"
HALT = f"V\t{BB2}\tA\tHALT\t6\t4\n"
METHODS = {
    "analyze", "prove", "score", "inspect", "verify", "resume",
    "run", "canonicalize", "batch", "decide", "check-cert", "deep", "selftest",
    "accel", "discover-trace", "check-trace", "sym-run", "sweep", "packed",
    "nested", "paired", "sync", "crossing", "countdown", "reach", "frontier",
    "search", "guard", "plugins", "propose",
}


class CommandTests(unittest.TestCase):
    def cli(self, *args, expected=0, data="", env=None):
        result = subprocess.run([sys.executable, "-B", "-m", "bbsolver", *args],
                                text=True, capture_output=True, input=data, env=env, timeout=40)
        self.assertEqual(result.returncode, expected, (args, result.stdout, result.stderr))
        self.assertNotIn("Traceback", result.stderr)
        return result

    def test_inventory_and_help(self):
        self.assertIn("bbsolver", self.cli("--help").stdout)
        self.assertEqual(self.cli("--version").stdout.strip(), f"bbsolver {__version__}")
        listing = self.cli("--help-all").stdout
        rows = json.loads(self.cli("commands", "--json").stdout)["commands"]
        self.assertEqual({c.name for c in BASE_COMMANDS}, METHODS)
        self.assertTrue(METHODS.issubset({row["name"] for row in rows}))
        self.assertTrue(all(row["summary"] and row["backend"] and row["group"] for row in rows))
        for name in METHODS:
            self.assertIn(name, listing)
        self.assertEqual(self.cli("help", "run").stdout, self.cli("run", "--help").stdout)

    def test_diagnostics_without_device_initialization(self):
        for mode in ("doctor", "hardware"):
            report = json.loads(self.cli(mode, "--json").stdout)
            self.assertEqual(report["version"], __version__)
            for key in ("compiler_on_path", "cpp_compiler_on_path", "jax_on_path"):
                self.assertIs(type(report[key]), bool)
            self.assertNotIn("jax", report)

    def test_bad_input(self):
        for args in (("rnu",), ("run",), ("run", "2RA---"), ("run", BB2, "--steps", "-1"),
                     ("run", BB2, "--tape", "02"), ("run", BB2, "--start", "Z"),
                     ("run", BB2, "--fast", "--no-fast"),
                     ("commands", "--group", "invalid"), ("accel", BB2, "--block", "0"),
                     ("accel", BB2, "--seconds", "nan"), ("canonicalize", "not-a-table")):
            with self.subTest(argv=args):
                error = self.cli(*args, expected=2)
                self.assertEqual(error.stdout, "")
                self.assertTrue(error.stderr.strip())

    def test_literal_and_normalized_missing_instructions(self):
        before = json.loads(self.cli("run", "--steps", "0", "--", "------").stdout)
        self.assertEqual((before["status"], before["steps"], before["head"]), ("UNDEFINED", 0, 0))
        after = json.loads(self.cli("run", "--steps", "1", "--undefined", "1RZ",
                                    "--", "------").stdout)
        self.assertEqual((after["status"], after["halt_kind"], after["ones"]), ("HALT", "normalized", 1))
        prepared = json.loads(self.cli("run", "2RB---1LZ_---0LZ2RA", "--tape", "12",
                                       "--head", "-1", "--steps", "2", "--no-fast").stdout)
        self.assertEqual((prepared["backend"], prepared["state"], prepared["head"], prepared["nonblank"]),
                         ("python", "Z", -1, 2))

    def test_unavailable_compilers(self):
        with TemporaryDirectory() as tmp:
            # Simulate an empty compiler search path even on a development host.
            env = dict(os.environ, PATH=tmp, BBSOLVER_CACHE=tmp,
                       BBSOLVER_CC="missing-compiler", BBSOLVER_CXX="missing-cxx")
            report = json.loads(self.cli("doctor", "--json", env=env).stdout)
            self.assertFalse(report["compiler_on_path"] or report["cpp_compiler_on_path"])
            for args, key in ((("run", BB2), "backend"), (("accel", BB2), "engine")):
                with self.subTest(args=args):
                    self.assertEqual(json.loads(self.cli(*args, env=env).stdout)[key], "python")
            result = self.cli("check-cert", "-", env=env, data=HALT)
            self.assertEqual(json.loads(result.stderr)["checker"], "py")
            self.assertTrue(result.stdout.startswith("OK\t"))
            for args in (("run", BB2, "--fast"), ("accel", BB2, "--native"),
                         ("decide", BB2), ("check-cert", "-", "--checker", "both"),
                         ("sweep", "discover", BB2, "--out", Path(tmp, "proof")),
                         ("packed", "discover", BB2, "--out", Path(tmp, "proof"))):
                with self.subTest(args=args):
                    self.assertTrue(self.cli(*args, env=env, data=HALT, expected=2).stderr.strip())
            self.assertFalse(Path(tmp, "proof").exists())

    def test_certificate_stdin_and_nonzero_exit_on_rejection(self):
        result = self.cli("check-cert", "-", "--checker", "py", expected=1,
                          data=HALT + HALT.replace("6\t4", "6\t5") + f"V\t{BB2}\tA\tUNKNOWN\n")
        self.assertEqual([line.split("\t")[0] for line in result.stdout.splitlines()], ["OK", "FAIL", "UNK"])
        summary = json.loads(result.stderr)
        self.assertEqual((summary["OK"], summary["FAIL"], summary["UNK"]), (1, 1, 1))

    def test_canonicalization_preserves_the_run(self):
        mirror = BB2.translate(str.maketrans("LR", "RL"))
        self.assertTrue(json.loads(self.cli("canonicalize", BB2, "--check-only").stdout)["ok"])
        self.assertFalse(json.loads(self.cli("canonicalize", mirror, "--check-only", expected=1).stdout)["ok"])
        changed = json.loads(self.cli("canonicalize", mirror).stdout)
        self.assertEqual((changed["table"], changed["strict_tnf"], changed["mirrored"]), (BB2, True, True))
        self.assertEqual(run(changed["table"], 6), run(mirror, 6))
        with TemporaryDirectory() as tmp:
            source = Path(tmp, "table.json")
            source.write_text(json.dumps({"base": "1RB---_1LA1RZ"}), encoding="utf-8")
            filled = json.loads(self.cli("canonicalize", "@" + str(source), "--fill-dead", "0LA").stdout)
            self.assertTrue(filled["dead_slots_filled"])
            self.assertTrue(filled["is_total"])
            self.assertEqual(filled["halt_count"], 1)

    def test_canonical_state_and_symbol_order(self):
        table = "2LC------_1RZ------_1RB------"
        normalized = json.loads(self.cli("canonicalize", table).stdout)
        self.assertEqual(normalized["state_order"], [0, 2, 1])
        self.assertEqual(normalized["symbol_order"], [0, 2, 1])
        self.assertEqual(normalized["table"], "1RB------_2LC------_2LZ------")
        self.assertTrue(normalized["mirrored"])
        self.assertTrue(normalized["strict_tnf"])
        before = run(table, steps=4)
        after = run(normalized["table"], steps=4)
        self.assertEqual((before.status, before.steps, before.head, before.nonblank),
                         (after.status, after.steps, -after.head, after.nonblank))

    @unittest.skipUnless(_cbuild.have_compiler(), "needs a C compiler")
    def test_native_and_reference_backends(self):
        py = json.loads(self.cli("run", BB2, "--no-fast").stdout)
        native = json.loads(self.cli("run", BB2, "--fast").stdout)
        self.assertEqual(py.pop("backend"), "python")
        self.assertEqual(native.pop("backend"), "c")
        self.assertEqual(native, py)
        for option, label in (("--python", "python"), ("--native", "c")):
            out = json.loads(self.cli("accel", BB2, option, "--mem-mib", "16").stdout)
            self.assertEqual((out["verdict"], out["args"], out["check"], out["engine"]),
                             ("HALT", ["6", "4"], "replay", label))

    @unittest.skipUnless(_cbuild.have_compiler(), "needs a C compiler")
    def test_decision_stream_round_trip(self):
        with TemporaryDirectory() as tmp:
            cert = Path(tmp, "certificates.tsv")
            result = self.cli("decide", BB2, "--effort", "quick", "--cert-out", cert)
            self.assertEqual(result.stdout.splitlines(),
                             [f"{BB2}\tA\tHALT\t6\t4", f"{BB2}\tB\tHALT\t3\t2"])
            self.assertEqual(json.loads(result.stderr)["rejected_by_checker"], 0)
            replay = self.cli("check-cert", cert)
            self.assertEqual(json.loads(replay.stderr)["checker"], "both")
            self.assertEqual([r.split("\t")[0] for r in replay.stdout.splitlines()], ["OK", "OK"])
