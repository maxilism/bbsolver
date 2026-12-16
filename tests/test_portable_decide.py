"""Exercise proof replay, decision stages and command-line reporting."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bbsolver import _cbuild, decide, nhcheck
from bbsolver.cli import main

BB2 = "1RB1LB_1LA1RZ"
WALK = "0RA0RA"
BOUNCE = "0RB---_0LA---"
HAVE_C = _cbuild.have_compiler()
CHECKERS = ("py", "c", "both") if HAVE_C else ("py",)


def record(table, claim, start="A"):
    return f"V\t{table}\t{start}\t{claim}\n"


# The walk reads and writes only zeros. One local configuration is closed
# under a step, a one-cell block exit and a one-state automaton respectively.
NGRAM = "NH_NGRAM\t1\t0\t1\t1\t1\nL\t0\nR\t0\nM\t0:0:0"
WORDS = "NH_REPWL\t1\t2\t1\nW\tA>||"
FAR = "NH_FAR\tL\t1\nF\t00\t1,2\t1,2\t2"


class CommandTests(unittest.TestCase):
    def invoke(self, *args, terminal=False, status=0):
        out, err = StringIO(), StringIO()
        out.isatty = lambda: terminal
        with redirect_stdout(out), redirect_stderr(err):
            try:
                main(args)
                code = 0
            except SystemExit as exc:
                code = exc.code
        self.assertEqual(code, status, (args, out.getvalue(), err.getvalue()))
        return out.getvalue(), err.getvalue()

    def test_decide_formats_and_all_starts(self):
        rows = [dict(table=BB2, start=start, status="HALT", verdict="HALT", args=args,
                     checked="py", stage="fixture", rejected=[])
                for start, args in (("A", ["6", "4"]), ("B", ["3", "2"]))]
        tsv = f"{BB2}\tA\tHALT\t6\t4\n{BB2}\tB\tHALT\t3\t2\n"
        with patch.object(decide, "decide_pairs", return_value=rows) as search:
            out, err = self.invoke("decide", BB2, terminal=True)
            self.assertEqual(list(search.call_args.args[0]), [(BB2, "A"), (BB2, "B")])
            for text in ("all live starts", "1RZ", "start A", "6 steps", "4 ones", "start B"):
                self.assertIn(text, out)
            self.assertIn("HALT 2", err)
            self.assertEqual(self.invoke("decide", BB2, "--human")[0], out)
            self.assertEqual(self.invoke("decide", BB2, "--start", "*", "--human")[0], out)
            self.assertEqual(list(search.call_args.args[0]), [(BB2, "A"), (BB2, "B")])
            default, summary = self.invoke("decide", BB2)
            self.assertEqual(default, tsv)
            self.assertEqual(json.loads(summary)["pairs"], 2)
            self.assertEqual(self.invoke("decide", BB2, "--tsv", terminal=True)[0], tsv)
            data, _ = self.invoke("decide", BB2, "--json", terminal=True)
            self.assertEqual([json.loads(line) for line in data.splitlines()], rows)
            with TemporaryDirectory() as tmp:
                path = Path(tmp, "results.tsv")
                out, err = self.invoke("decide", BB2, "--out", str(path), terminal=True)
                self.assertEqual((out, path.read_text(), json.loads(err)["halt"]), ("", tsv, 2))

    def test_exact_starts(self):
        lines = f"# cases\n007\t{BB2}\tB\textra\n\n{WALK}\n{BB2} # default\n{BB2} B\n"
        pairs = [(BB2, "B"), (WALK, "A"), (BB2, "A"), (BB2, "B")]
        with TemporaryDirectory() as tmp, patch.dict(decide.STAGES, standard=()):
            path = Path(tmp, "pairs.tsv")
            path.write_text(lines)
            for args, expected in [
                ((BB2,), [(BB2, "A")]),
                ((BB2, "--start", "B"), [(BB2, "B")]),
                (("-",), pairs),
                ((str(path),), pairs),
            ]:
                with self.subTest(args=args), patch.object(sys, "stdin", StringIO(lines)):
                    out, err = self.invoke("decide", "--exact", *args)
                    self.assertEqual(out, "".join(f"{t}\t{s}\tUNKNOWN\n" for t, s in expected))
                    self.assertEqual(json.loads(err)["pairs"], len(expected))
            for source, expected in [(BB2, "start A"), (str(path), "default A")]:
                with self.subTest(source=source):
                    header = self.invoke("decide", "--exact", source, "--human")[0].splitlines()[0]
                    self.assertIn(expected, header)

    def test_exact_rejects_wildcard_before_proving(self):
        lines = f"{BB2} A\n007\t{BB2}\t*\textra\n"
        with patch.object(decide, "prover_command") as prover:
            for args in [(BB2, "--start", "*"), ("-",)]:
                with self.subTest(args=args), patch.object(sys, "stdin", StringIO(lines)):
                    out, err = self.invoke("decide", "--exact", *args, status=2)
                    self.assertEqual(out, "")
                    self.assertIn("--exact", err)
                    self.assertIn("*", err)
            prover.assert_not_called()

    def test_rejection_is_visible_even_with_no_proof(self):
        row = dict(table=BB2, start="A", status="UNKNOWN", verdict="UNKNOWN", args=["5"],
                   checked=None, stage=None, rejected=[dict(stage="fixture", verdict="HALT", args=[])])
        with patch.object(decide, "decide_pairs", return_value=[row]):
            out, err = self.invoke("decide", BB2, "--human", "--start", "A", status=1)
        self.assertIn("UNKNOWN", out)
        self.assertIn("5 steps", out)
        self.assertIn("Rejected claims 1", err)

    def test_replay_formats_and_alias(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "proofs.tsv")
            path.write_text(record(BB2, "HALT\t6\t4") + record(WALK, "NH_GRAPH")
                            + record(BB2, "UNKNOWN") + record(BB2, "HALT\t5\t4"))
            cmd = ("check-cert", "--checker", "py")
            tsv, summary = self.invoke(*cmd, str(path), status=1)
            self.assertEqual(tsv, f"OK\t{BB2}\tA\tHALT\t6\t4\nOK\t{WALK}\tA\tNH_GRAPH\n"
                             f"UNK\t{BB2}\tA\tUNKNOWN\nFAIL\t{BB2}\tA\tHALT\t5\t4\n")
            self.assertEqual(json.loads(summary), dict(checker="py", OK=2, FAIL=1, UNK=1))
            alias = (*cmd, "--certificate", str(path))
            self.assertEqual(self.invoke(*alias, "--tsv", terminal=True, status=1), (tsv, summary))
            out, err = self.invoke(*alias, terminal=True, status=1)
            self.assertIn("1RZ", out)
            self.assertIn("NH_GRAPH", out)
            self.assertIn("FAIL 1", err)
            self.assertEqual(self.invoke(*cmd, str(path), "--human", status=1), (out, err))
            data, _ = self.invoke(*alias, "--json", terminal=True, status=1)
            rows = [json.loads(line) for line in data.splitlines()]
            self.assertEqual([r["tag"] for r in rows], ["OK", "OK", "UNK", "FAIL"])
            self.assertEqual(rows[0], dict(tag="OK", table=BB2, start="A", verdict="HALT", args=["6", "4"]))
            self.invoke(*alias, str(path), status=2)
            self.invoke(*alias, "--json", "--tsv", status=2)
            path.write_text("V\n")
            data, _ = self.invoke(*alias, "--json", status=1)
            self.assertEqual(json.loads(data), dict(tag="FAIL", fields=["parse", "V"]))

    def test_no_claims_and_wrong_format(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "input")
            replay = ("check-cert", str(path), "--checker", "py")
            for text in ("", "# comment\n"):
                path.write_text(text)
                out, err = self.invoke(*replay)
                self.assertEqual((out, json.loads(err)["OK"]), ("", 0))
                self.assertIn("Zero claims", self.invoke(*replay, "--human")[1])
                self.assertIn("No input pairs", self.invoke("decide", str(path), "--human")[1])
            path.write_text(f"{BB2}\tA\tHALT\t6\t4\n")
            self.assertIn("--cert-out", self.invoke(*replay, status=2)[1])
            path.write_text(f"BBTRACE1 {BB2} A 2 2 6 4\n")
            self.assertIn("check-trace", self.invoke(*replay, status=2)[1])
            path.write_text("unrelated text\n" + record(WALK, "NH_GRAPH"))
            self.assertTrue(self.invoke(*replay)[0].startswith("OK\t"))


class CertificateTests(unittest.TestCase):
    def check_tags(self, stream, tags):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "certs.tsv")
            path.write_bytes(stream.encode("utf-8"))
            for checker in CHECKERS:
                with self.subTest(checker=checker):
                    self.assertEqual([t for t, _ in decide.check_file(path, checker)], tags)

    def test_every_claim_family(self):
        stream = "".join([
            record(BB2, "HALT\t6\t4"),
            record(BB2, "HALT\t3\t2", "B"),
            record(BB2[:-3] + "---", "HALT\t6\t4"),
            record(BOUNCE, "NH_CYCLER\t0\t2"),
            record(WALK, "NH_GRAPH"),
            record(WALK, "NH_TC\tR\t1\t2"),
            record(WALK, NGRAM),
            record(WALK, WORDS),
            record(WALK, FAR),
            record(BB2, "UNKNOWN\t5\t3\t2"),
        ])
        self.check_tags(stream, ["OK"] * 9 + ["UNK"])

    def test_repeat_requires_the_entire_block(self):
        # Both machines revisit a state at the same position. The second
        # keeps extending a run of ones and eventually exits the block.
        claim = "NH_REPWL\t24\t2\t1\nW\tA>||"
        exits = "0RB---_1LC1RB_0RB1LC"
        self.check_tags(record(BOUNCE, claim) + record(exits, claim), ["OK", "FAIL"])

    def test_false_claims_and_incomplete_bodies(self):
        bad = [
            record(BB2, "HALT\t7\t4"), record(BB2, "NH_GRAPH"),
            record(BB2, "NH_CYCLER\t0\t2"), record(BB2, "NH_TC\tR\t1\t2"),
            record(BB2, "HALT\t6\t4", "Z"), record(WALK, "NH_TC\tL\t1\t2"),
            record(BOUNCE, "NH_CYCLER\t2\t0"), record(WALK, "NH_INVALID"),
            record(WALK, NGRAM.replace("M\t0:0:0", "M\t0:1:0")),
            record(WALK, NGRAM.replace("L\t0", "L\t1")),
            record(WALK, WORDS.replace("A>", "A<")),
            record(WALK, FAR[:-1] + "3"),
            record(WALK, FAR.replace("1,2", "0,2")),
            record(WALK, NGRAM.rsplit("\n", 1)[0]),
        ]
        # A truncated body must not consume the next verdict.
        self.check_tags("".join(bad) + record(WALK, "NH_GRAPH"), ["FAIL"] * len(bad) + ["OK"])

    def test_canonical_numbers_and_tables(self):
        bad = [record(BB2, f"HALT\t6\t{count}") for count in (
            4 + 2**32, 4 - 2**32, 4 + 2**64, "+4", " 4", "4x", "04", "4_0", "\uff14", "4\t0",
        )]
        for table in (BB2.replace("_", ""), BB2.replace("_", "__"), BB2 + "_",
                      "_" + BB2, BB2[:-1] + "-", BB2.lower(), BB2 + " "):
            bad.append(record(table, "HALT\t6\t4"))
        self.check_tags("".join(bad), ["FAIL"] * len(bad))

    def test_history_fits_the_configuration_field(self):
        # Five four-bit visits would overlap the phase field.
        self.assertEqual(nhcheck.MAX_HISTORY, 4)
        for k in (5, 6, 13):
            self.check_tags(record(WALK, NGRAM.replace("1\t0\t1", f"1\t{k}\t1")), ["FAIL"])
        for stages in decide.STAGES.values():
            for stage in stages:
                for spec in filter(None, stage.get("ngram", "").split(";")):
                    self.assertLessEqual(int(spec.split(",")[1]), nhcheck.MAX_HISTORY)

    def test_broken_record_counts(self):
        stream = "V\nVx\tbad\nE\tbad\n" + record(WALK, "NH_GRAPH")
        self.check_tags(stream, ["FAIL", "FAIL", "FAIL", "OK"])

    def test_only_line_feeds_separate_verdicts(self):
        # The walk runs forever. An echoed field can never prove a halt.
        stream = record(WALK, f"UNKNOWN\t0\vOK\t{WALK}\tA\tHALT\t1\t0")
        stream += record(WALK, "NH_GRAPH\r\t1")
        stream += record(WALK, "NH_GRAPH").replace("\n", "\r\n")
        stream += record(WALK, "NH_GRAPH").rstrip("\n")
        self.check_tags(stream, ["FAIL", "FAIL", "OK", "OK"])

    def test_body_numbers_tags_and_set_cardinality(self):
        bad = [
            NGRAM.replace("L\t0", "Left\t0"),
            NGRAM.replace("R\t0", "R\t+0"),
            NGRAM.replace("M\t0", "M\t0x0"),
            NGRAM.replace("M\t0", "M\t0_0"),
            NGRAM.replace("1\t1\t1", "2\t1\t1"),
            NGRAM.replace("1\t1\t1", "2\t1\t1").replace("L\t0", "L\t0\t00"),
            WORDS.replace("W\t", "Words\t"),
            WORDS.replace("2\t1", "2\t2"),
            WORDS.replace("2\t1", "2\t2") + "\tA>||",
            FAR.replace("1,2", "01,+2"),
            FAR[:-1] + "10000000000000002",
        ]
        stream = "".join(record(WALK, claim) for claim in bad)
        stream += record(WALK, NGRAM.replace("L\t0", "L\t00")).replace("\n", "\r\n")
        self.check_tags(stream, ["FAIL"] * len(bad) + ["OK"])

    def test_direct_record_requires_a_verdict_and_its_exact_body(self):
        fields = ["V", WALK, "A", "NH_GRAPH"]
        self.assertTrue(nhcheck.check_record(fields, []))
        self.assertFalse(nhcheck.check_record(["E", *fields[1:]], []))
        self.assertFalse(nhcheck.check_record(fields, ["W\tA>||"]))


class DecisionTests(unittest.TestCase):
    def test_pair_input_preserves_order_and_duplicates(self):
        lines = ["# comment", BB2, "", f"007\t{BB2}\tB\textra"]
        self.assertEqual(decide.expand_pairs(lines), [(BB2, "A"), (BB2, "B"), (BB2, "B")])
        for bad in (f"{BB2} C", "2RA---", "1RB---"):
            with self.subTest(line=bad), self.assertRaises(ValueError):
                decide.expand_pairs([bad])
        for pair in ((BB2, 0), (None, "A"), (WALK, "B")):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                decide.decide_pairs([pair], stages=[])

    def test_rejects_false_or_misaligned_prover_output(self):
        pairs = [(BB2, "A"), (BB2, "B")]
        stage = [{"name": "fixture", "prover": "decide"}]
        lies = [record(BB2, "HALT\t6\t5"), record(BB2, "NH_GRAPH", "B")]

        def attempt(lines, checker, code=0):
            stub = f"import sys; sys.stdout.buffer.write({''.join(lines).encode()!r}); sys.exit({code})"
            with patch.object(decide, "prover_command", return_value=[sys.executable, "-c", stub]):
                return decide.decide_pairs(pairs, stages=stage, checker=checker)

        for checker in CHECKERS:
            with self.subTest(checker=checker):
                result = attempt(lies, checker)
                self.assertEqual([r["status"] for r in result], ["UNKNOWN", "UNKNOWN"])
                self.assertEqual(decide.summarize(result)["rejected_by_checker"], 2)
                with self.assertRaisesRegex(RuntimeError, "pairs in"):
                    attempt(lies[:-1], checker)
                with self.assertRaisesRegex(RuntimeError, "out of step"):
                    attempt(lies[::-1], checker)
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    attempt(lies, checker, 3)

    def test_rejections_survive_a_later_success(self):
        pairs = [(BB2, "A"), (WALK, "A")]
        stages = [dict(name=name, prover="decide") for name in ("short", "long")]
        rejected = record(BB2, "HALT\tUNKNOWN\t4")
        accepted = record(BB2, "HALT\t6\t4")
        streams = [rejected + record(WALK, "UNKNOWN\t5\t6\t0"), accepted + record(WALK, "UNKNOWN")]
        commands = [[sys.executable, "-c", f"print({stream!r}, end='')"] for stream in streams]
        with TemporaryDirectory() as tmp, patch.object(decide, "prover_command", side_effect=commands):
            path = Path(tmp, "claims.tsv")
            halt, open_pair = decide.decide_pairs(pairs, stages=stages, checker="py", cert_out=path)
            self.assertEqual((halt["status"], halt["stage"]), ("HALT", "long"))
            self.assertEqual(halt["rejected"], [dict(stage="short", verdict="HALT", args=["UNKNOWN", "4"])])
            self.assertEqual(open_pair["args"], ["5", "6", "0"])
            self.assertEqual(path.read_text(), rejected + accepted)
            self.assertEqual([t for t, _ in decide.check_file(path, "py")], ["FAIL", "OK"])

    @unittest.skipUnless(HAVE_C, "needs a C compiler")
    def test_chunked_pipeline_and_replay(self):
        pairs = [(BB2, "A"), (BOUNCE, "A"), (WALK, "A"), (BB2, "B")]
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "certs.tsv")
            rows = decide.decide_pairs(pairs, effort="quick", checker="both", chunk=2, cert_out=path)
            self.assertEqual([r["status"] for r in rows], ["HALT", "NONHALT", "NONHALT", "HALT"])
            self.assertEqual([r["args"] for r in rows if r["status"] == "HALT"], [["6", "4"], ["3", "2"]])
            self.assertEqual(decide.summarize(rows)["rejected_by_checker"], 0)
            self.assertEqual([t for t, _ in decide.check_file(path, "both")], ["OK"] * 4)

    @unittest.skipUnless(HAVE_C, "needs a C compiler")
    def test_neighbor_results_match_separate_runs(self):
        # A1 changes off the blank path. B0 changes on it, including when
        # only the proof search runs. Restore the first table after a miss.
        tables = ["1RB---_0RB---", "1RB1LA_0RB---", "1RB1LA_1RZ---",
                  "1RB1LA_0RZ---", "1RB---_0RB---"]
        pairs = [(t, "A") for t in tables]
        for steps, grams, words in [(8, "", ""), (0, "2,0,1000", ""), (0, "", "1,2,1000")]:
            stage = dict(name="one", prover="decide", steps=steps, ngram=grams, repwl=words)
            with self.subTest(stage=stage), TemporaryDirectory() as tmp:
                def run(size):
                    path = Path(tmp, str(size))
                    rows = decide.decide_pairs(pairs, stages=[stage], checker="both",
                                               threads=1, chunk=size, cert_out=path)
                    self.assertFalse(any(r["rejected"] for r in rows))
                    return rows, path.read_bytes()

                together = run(len(pairs))
                self.assertEqual(together, run(1))
                self.assertEqual(together[0][0]["status"], "NONHALT")
                self.assertEqual(together[0][2]["status"], "HALT" if steps else "UNKNOWN")

    @unittest.skipUnless(HAVE_C, "needs a C compiler")
    def test_before_halt_and_invalid_history(self):
        stage = dict(name="short", prover="decide", steps=5, ngram="1,4,1000", repwl="1,2,100")
        pair = [(BB2, "A")]
        row, = decide.decide_pairs(pair, stages=[stage], checker="both")
        self.assertEqual((row["verdict"], row["rejected"]), ("UNKNOWN", []))
        with self.assertRaisesRegex(RuntimeError, "history length above 4"):
            decide.decide_pairs(pair, stages=[dict(stage, ngram="1,5,1000")])
