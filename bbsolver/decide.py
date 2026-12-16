"""Batch halting / non-halting decision for 2-symbol machines, with independently checked certificates.

For every (table, start state) pair on the blank tape the pipeline returns one of

    HALT steps ones        the machine halts; re-simulated by the checker
    NH_*                   a non-halting certificate that the checker accepted
    UNKNOWN                none of the configured methods applied (never evidence of non-halting)

Provers (``csrc/nh_decide.c``, ``csrc/nh_far.c``) and checkers (``csrc/nh_certcheck.c``, ``nhcheck.py``) are
separate programs that share no code.  A verdict is reported only after a checker accepted it; a verdict the
checker rejects is reported as REJECTED, counted in the summary, and makes the command exit non-zero.

Scope: 2 symbols, at most 8 states (labels A..H), blank two-way tape.  An undefined slot ``---`` is treated
as the halting transition ``1RZ``, and a halting transition counts as one step.
"""
from contextlib import closing, ExitStack
import io
from itertools import zip_longest
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from . import _cbuild, nhcheck

TABLE_RE = re.compile(r"(?:(?:[01][LR][A-HZ]|---){2})(?:_(?:[01][LR][A-HZ]|---){2}){0,7}")
NGRAM_DEFAULT = "2,0,20000;4,0,50000;3,1,100000;8,0,200000;5,1,300000;12,0,400000"
REPWL_DEFAULT = ("2,2,50000;1,2,20000;3,2,50000;4,2,100000;2,3,50000;5,2,100000;6,2,100000;4,3,100000;"
                 "8,2,200000;1,3,20000;3,3,50000;6,3,100000;2,4,50000;7,2,200000;10,2,200000;12,2,200000")
NGRAM_HISTORY = "2,3,200000;3,2,300000;4,2,400000;8,1,400000;16,0,400000"
NGRAM_PHASE = ("4,0,200000,2;8,0,400000,2;4,0,200000,3;8,0,400000,3;12,0,400000,2;3,1,200000,2;4,1,300000,2;"
               "6,0,300000,4;6,1,400000,2;16,0,400000,2;18,0,400000,3;3,2,400000,2")



def _cfg(items):
    return ";".join(",".join(str(x) for x in item) for item in items)


# A history of length k needs 1 + 4k bits in the certificate's 17-bit symbol field.
# The prover and both checkers reject k >= 5. See "Closed position sets" in
# docs/deciders.md and tests/test_portable_decide.py.
# Wide prover settings (effort "wide"): long blocks and long n-grams close many slow counters and fast-growing
# machines that the default lists miss.  RepWL: block lengths 1..24 at repeat thresholds 2, 3, 5.  n-grams: plain
# n = 14..60, history-tagged, and position-tagged (position mod B, B = 2..15).
_WIDE_STAGES = tuple(
    [dict(name=f"wide-repwl-T{t}", prover="decide", steps=100_000, ngram="",
          repwl=_cfg((n, t, 1_000_000) for n in range(1, 25))) for t in (2, 3, 5)]
    + [dict(name="wide-ngram-plain", prover="decide", steps=100_000, repwl="",
            ngram=_cfg((n, 0, 1_500_000) for n in (14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 48, 56, 60))),
       dict(name="wide-ngram-history", prover="decide", steps=100_000, repwl="",
            ngram=_cfg((n, k, 1_500_000) for n, k in ((6, 1), (8, 1), (10, 1), (12, 1), (4, 2), (5, 2), (6, 2), (3, 3),
                                                      (4, 3), (2, 4), (3, 4))))]
    + [dict(name=f"wide-ngram-pos-n{n}", prover="decide", steps=100_000, repwl="",
            ngram=_cfg((n, 0, 1_500_000, b) for b in range(2, 16))) for n in (8, 16, 24)]
    + [dict(name="wide-ngram-plain2", prover="decide", steps=100_000, repwl="",
            ngram=_cfg((n, 0, 3_000_000) for n in (15, 17, 19, 21, 23, 25, 26, 27, 30, 34, 38, 42, 44, 46, 50, 52,
                                                   54, 58))),
       dict(name="wide-ngram-history2", prover="decide", steps=100_000, repwl="",
            ngram=_cfg((n, k, 3_000_000) for n, k in ((7, 1), (9, 1), (11, 1), (3, 2), (2, 3), (5, 2), (6, 2),
                                                      (12, 1), (4, 3), (3, 4)))),
       dict(name="wide-ngram-history-pos", prover="decide", steps=100_000, repwl="",
            ngram=_cfg((n, k, 3_000_000, b) for b in range(2, 9) for n, k in ((5, 2), (6, 2), (11, 1))))]
    + [dict(name=f"wide-ngram-pos2-n{n}", prover="decide", steps=100_000, repwl="",
            ngram=_cfg((n, 0, 3_000_000, b) for b in range(2, 16))) for n in (12, 20, 28, 36, 44, 56)])

#: Stage lists by effort.  Every stage only sees the pairs that are still UNKNOWN.
STAGES = {
    "quick": (
        dict(name="sim+ngram", prover="decide", steps=100_000, ngram=NGRAM_DEFAULT, repwl=""),
    ),
    "standard": (
        dict(name="sim+ngram", prover="decide", steps=100_000, ngram=NGRAM_DEFAULT, repwl=""),
        dict(name="repwl+history", prover="decide", steps=1_000_000, ngram=NGRAM_HISTORY, repwl=REPWL_DEFAULT,
             repwl_first=True),
        dict(name="phase-ngram", prover="decide", steps=1000, ngram=NGRAM_PHASE, repwl=""),
        dict(name="far5", prover="far", max_states=5, nodes=200_000),
    ),
    "deep": (
        dict(name="sim+ngram", prover="decide", steps=100_000, ngram=NGRAM_DEFAULT, repwl=""),
        dict(name="repwl+history", prover="decide", steps=1_000_000, ngram=NGRAM_HISTORY, repwl=REPWL_DEFAULT,
             repwl_first=True),
        dict(name="phase-ngram", prover="decide", steps=1000, ngram=NGRAM_PHASE, repwl=""),
        dict(name="far5", prover="far", max_states=5, nodes=200_000),
        dict(name="sim1e9", prover="decide", steps=1_000_000_000, ngram="", repwl="", span=4_000_000),
        dict(name="far7", prover="far", max_states=7, nodes=20_000_000),
    ),
}
# "wide" = the standard stages, then the wide prover settings, then the long simulation of "deep".  FAR with 7
# DFA states is left to "deep": it costs minutes per open pair and "wide" is meant for large open sets.
STAGES["wide"] = STAGES["standard"] + _WIDE_STAGES + STAGES["deep"][-2:-1]

NONHALT = ("NH_GRAPH", "NH_CYCLER", "NH_TC", "NH_NGRAM", "NH_REPWL", "NH_FAR")


def status_of(verdict):
    if verdict == "HALT":
        return "HALT"
    if verdict in NONHALT:
        return "NONHALT"
    return "UNKNOWN"


def parse_pair_line(line):
    """Return (table, start) from one input line, or None for blanks and comments.

    Accepted: ``TABLE``, ``TABLE START``, ``TABLE *`` and tab-separated rows that carry extra columns such as
    ``idx <TAB> TABLE <TAB> START <TAB> family``.  START is a letter A..H; absent or ``*`` means every state.
    """
    return _parse_pair_line(line, exact=False)


def _parse_pair_line(line, exact):
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    fields = line.split()
    for i, f in enumerate(fields):
        if TABLE_RE.fullmatch(f):
            start = "A" if exact else "*"
            if i + 1 < len(fields):
                token = fields[i + 1]
                if exact and token == "*":
                    raise ValueError("--exact does not accept '*'. Supply a live state or omit the start for A.")
                if len(token) == 1 and token in "ABCDEFGH*":
                    start = token
                elif not token.startswith("#"):
                    choices = "A..H" if exact else "A..H or *"
                    raise ValueError(f"invalid start {token!r} after {f}, use {choices}")
            return f, start
    raise ValueError(f"no 2-symbol table with states A..H found in line: {line[:120]!r}")


def expand_pairs(lines):
    """Parse input lines into a list of (table, start letter); ``*`` expands to every state of the table."""
    return list(_iter_pairs(lines))


def _iter_pairs(lines, *, exact=False):
    for line in lines:
        p = _parse_pair_line(line, exact)
        if p is None:
            continue
        table, start = p
        nstates = table.count("_") + 1
        if any("A" <= c <= "H" and ord(c) - 65 >= nstates for c in table):
            raise ValueError(f"transition outside table {table}")
        if start == "*":
            for q in range(nstates):
                yield table, chr(65 + q)
        elif ord(start) - 65 >= nstates:
            raise ValueError(f"start state {start} is not a state of {table}")
        else:
            yield table, start


def _binary(name, openmp=False):
    path, omp = _cbuild.build(name, openmp=openmp)
    return str(path), omp


def prover_command(stage, threads):
    """argv for one stage."""
    if stage["prover"] == "decide":
        exe, omp = _binary("nh_decide.c", openmp=True)
        steps = int(stage["steps"])
        span = int(stage.get("span") or 0)
        cmd = [exe, "-t", str(threads if omp else 1), "-T", str(steps), "-c",
               "-g", stage.get("ngram", ""), "-w", stage.get("repwl", "")]
        if stage.get("skip_graph"):
            cmd.append("-G")
        if span and span < steps:
            cmd += ["-S", str(span)]
        if stage.get("repwl_first"):
            cmd.append("-W")
        return cmd
    if stage["prover"] == "far":
        exe, omp = _binary("nh_far.c", openmp=True)
        return [exe, "-n", str(int(stage["max_states"])), "-b", str(int(stage["nodes"])),
                "-t", str(threads if omp else 1)]
    raise ValueError(f"unknown prover {stage['prover']!r}")


def check_file(path, checker="c"):
    """Check a verdict stream stored in a file.  Returns a list of (tag, fields); fields = [table, start,
    verdict, args...].  ``checker`` is 'c' (compiled checker), 'py' (pure Python) or 'both' (a verdict is OK
    only if both accept, and any disagreement between the two checkers is reported as FAIL)."""
    return list(_checked_records(path, checker))


def _c_records(lines):
    # Only LF is a record boundary. splitlines() would let an echoed field
    # containing e.g. a vertical tab inject an unchecked OK record.
    failed = False
    for line in lines:
        f = line.decode().removesuffix("\n").split("\t")
        if f[0] in ("OK", "UNK"):
            yield f[0], f[1:]
        elif f[0] == "FAIL" or f[0].startswith("E"):
            failed = True
            yield "FAIL", f[1:]
        else:
            raise RuntimeError("unexpected output from the compiled certificate checker")
    return failed


def _check_c(path, stream):
    exe, _ = _binary("nh_certcheck.c")
    # Compare the original fields. Escape diagnostics only for display.
    cmd = [exe, "--raw-errors"]
    with open(path, "rb") as fin:
        if stream:
            # Drain stdout incrementally. Keep diagnostics off the pipe so
            # even a failing checker cannot block on its stderr buffer.
            with tempfile.TemporaryFile() as errors, \
                    subprocess.Popen(cmd, stdin=fin, stdout=subprocess.PIPE, stderr=errors) as proc:
                failed = yield from _c_records(proc.stdout)
                if proc.wait() not in (0, 1):
                    errors.seek(0)
                    detail = errors.read(1200)
        else:
            proc = subprocess.run(cmd, stdin=fin, capture_output=True)
            if proc.returncode in (0, 1):
                failed = yield from _c_records(io.BytesIO(proc.stdout))
            else:
                detail = proc.stderr
        if proc.returncode not in (0, 1):
            raise RuntimeError(f"certificate checker crashed (exit {proc.returncode}): "
                               f"{detail.decode(errors='replace')[:300]}")
        if proc.returncode and not failed:
            raise RuntimeError("compiled checker exited with a failure but supplied no rejected record")


def _agree(res_c, res_py):
    # Keep count errors ahead of order errors, even for a late dropped record.
    missing = reordered = False
    for c, py in zip_longest(res_c, res_py):
        if c is None or py is None:
            missing = True
            continue
        # Compare the entire record, including clock, population and any
        # other arguments. Only diagnose misalignment on a disagreement.
        if c == py:
            yield c
        elif c[1][:3] != py[1][:3]:
            reordered = True
        else:
            yield "FAIL", c[1]
    if missing:
        raise RuntimeError("the two checkers disagree on the number of verdicts in the stream")
    if reordered:
        raise RuntimeError("the two checkers disagree on the order of verdicts in the stream")


def _checked_records(path, checker, *, stream=False):
    """Consume to completion before publishing any results."""
    if checker not in ("c", "py", "both"):
        raise ValueError("checker must be 'c', 'py' or 'both'")
    if checker == "c":
        yield from _check_c(path, stream)
        return
    with open(path, encoding="utf-8", newline="\n") as fin:
        res_py = nhcheck.check_stream(fin)
        if checker == "both":
            with closing(_check_c(path, stream)) as res_c:
                yield from _agree(res_c, res_py)
        else:
            yield from res_py


def decide_pairs(pairs, *, effort="standard", stages=None, threads=None, checker="c", cert_out=None,
                 chunk=20000, progress=None):
    """Run the staged pipeline on ``pairs`` = [(table, start letter), ...].

    Returns a list of dicts in input order: table, start, status (HALT / NONHALT / UNKNOWN), verdict, args,
    stage, checked (which checker accepted it), and ``rejected`` (list of verdicts a checker refused, normally
    empty).  ``cert_out``: path that receives every accepted or rejected prover record (verdict line plus
    certificate body) so that it can be re-checked later with ``bbsolver check-cert``.
    """
    if type(chunk) is not int or chunk < 1:
        raise ValueError("chunk must be a positive integer")
    if threads is not None and (type(threads) is not int or not 0 <= threads < 2**31):
        raise ValueError("threads must be a nonnegative integer below 2^31")
    stages = tuple(STAGES[effort] if stages is None else stages)
    threads = threads or min(8, os.cpu_count() or 1)
    results = []
    for table, start in pairs:
        if (not isinstance(table, str) or not isinstance(start, str) or not TABLE_RE.fullmatch(table)
                or len(start) != 1 or not 0 <= ord(start) - 65 <= table.count("_")):
            raise ValueError(f"bad pair {table!r} {start!r}")
        results.append(dict(table=table, start=start, status="UNKNOWN", verdict="UNKNOWN", args=[],
                            stage=None, checked=None, rejected=[]))
    pending = list(range(len(results)))
    cert_fh = open(cert_out, "wb") if cert_out else None
    try:
        with tempfile.TemporaryDirectory(prefix="bbsolver-decide-") as tmp:
            for stage in stages:
                if not pending:
                    break
                cmd = prover_command(stage, threads)
                still = []
                for lo in range(0, len(pending), chunk):
                    part = pending[lo:lo + chunk]
                    inp = Path(tmp) / "in.txt"
                    raw = Path(tmp) / "raw.txt"
                    inp.write_text("".join(f"{results[i]['table']} {results[i]['start']}\n" for i in part))
                    with open(inp, "rb") as fin, open(raw, "wb") as fout:
                        proc = subprocess.run(cmd, stdin=fin, stdout=fout, stderr=subprocess.PIPE)
                    if proc.returncode != 0:
                        raise RuntimeError(f"prover {stage['name']} failed (exit {proc.returncode}): "
                                           f"{proc.stderr.decode(errors='replace')[:300]}")
                    checked = check_file(raw, checker)
                    if len(checked) != len(part):
                        raise RuntimeError(f"stage {stage['name']}: {len(part)} pairs in, {len(checked)} verdicts out")
                    for i, (tag, f) in zip(part, checked):
                        r = results[i]
                        if len(f) < 3 or f[0] != r["table"] or f[1] != r["start"]:
                            raise RuntimeError(f"stage {stage['name']}: verdict stream out of step at {r['table']} {r['start']}")
                        if tag == "OK":
                            r.update(status=status_of(f[2]), verdict=f[2], args=f[3:], stage=stage["name"],
                                     checked=checker)
                        elif tag == "FAIL":
                            r["rejected"].append(dict(stage=stage["name"], verdict=f[2], args=f[3:]))
                            still.append(i)
                        else:
                            if stage["prover"] == "decide" and _steps(f[3:]) >= _steps(r["args"]):
                                r["args"] = f[3:]        # UNKNOWN: the longest simulation so far (steps, span, ones)
                            still.append(i)
                    if cert_fh is not None:
                        cert_fh.writelines(_claim_lines(raw))
                    if progress is not None:
                        progress(stage["name"], min(lo + chunk, len(pending)), len(pending))
                pending = still
    finally:
        if cert_fh is not None:
            cert_fh.close()
    return results


def _steps(args):
    """Step count of an UNKNOWN verdict's arguments (0 if absent)."""
    return int(args[0]) if args and str(args[0]).isdigit() else 0


def _claim_lines(raw_path):
    """Records of a prover stream that claim something (everything except UNKNOWN verdict lines)."""
    with open(raw_path, "rb") as f:
        for line in f:
            if line.startswith(b"V\t") and line.rstrip(b"\r\n").split(b"\t", 4)[3:4] == [b"UNKNOWN"]:
                continue
            yield line


def summarize(results):
    counts = {}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    halts = [int(r["args"][0]) for r in results if r["verdict"] == "HALT"]
    return dict(pairs=len(results),
                halt=sum(r["status"] == "HALT" for r in results),
                nonhalt=sum(r["status"] == "NONHALT" for r in results),
                unknown=sum(r["status"] == "UNKNOWN" for r in results),
                rejected_by_checker=sum(len(r["rejected"]) for r in results),
                by_verdict=dict(sorted(counts.items())),
                max_halt_steps=max(halts) if halts else None)


def format_row(r):
    return "\t".join([r["table"], r["start"], r["verdict"]] + list(r["args"]))


def add_subparsers(modes):
    from .cli.certificates import add_certificate_input
    from .cli.display import add_format_flags

    domain = "Use binary tables with 1 to 8 live states on blank tape. Every --- executes as 1RZ."
    p = modes.add_parser(
        "decide", help="classify binary machines with checked certificates",
        description=f"Search for halting and nonhalting proofs with C. {domain} "
                    "By default a missing start or * selects all live states. UNKNOWN leaves the question open.",
        epilog="Try bbsolver decide examples/pairs.txt --effort quick --cert-out claims.tsv "
               "then bbsolver check-cert claims.tsv. Use --json for one object per table and start. "
               "For a table beginning with --- put all options first and use -- before the table.",
    )
    p.add_argument("input", help="file of TABLE [START] rows, '-' for stdin, or one compact table")
    p.add_argument("--start", default=None, help="one live state for a table literal")
    p.add_argument("--exact", action="store_true",
                   help="use one start per input, defaulting to A. Reject * and keep duplicates in order")
    p.add_argument("--effort", choices=sorted(STAGES), default="standard",
                   help="quick tries 100k steps and n-grams. Standard adds RepWL and FAR. "
                        "Deep and wide include a billion-step simulation")
    p.add_argument("--threads", type=int, default=1, help="prover threads (default 1)")
    p.add_argument("--checker", choices=("c", "py", "both"), default="c",
                   help="use the compiled checker, Python or both (default c)")
    p.add_argument("--out", metavar="FILE", help="write results to FILE (default TSV, replaces FILE)")
    p.add_argument("--cert-out", metavar="FILE",
                   help="save claims and evidence for check-cert, including rejections and "
                        "omitting UNKNOWN (replaces FILE)")
    add_format_flags(p, redirected="TSV")
    c = modes.add_parser(
        "check-cert", help="replay claims saved by decide --cert-out",
        description=f"Replay the verdict stream from decide --cert-out. {domain} "
                    "Each record specifies its own start.",
        epilog="OK means every selected checker accepted the claim. FAIL means a rejection "
               "or a malformed record and gives exit code 1. UNK means UNKNOWN, with no claim "
               "to check. Compare the record count with your expected claims.",
    )
    add_certificate_input(c, "verdict stream file or '-' for stdin", dest="input", path_type=str)
    c.add_argument("--checker", choices=("auto", "c", "py", "both"), default="auto",
                   help="auto uses both when C builds, otherwise Python alone")
    add_format_flags(c, redirected="TSV")


_DOMAIN = "Binary machines on blank tape    --- = 1RZ"
_METHODS = {
    "NH_GRAPH": "state graph",
    "NH_CYCLER": "repeated configuration",
    "NH_TC": "translated cycle",
    "NH_NGRAM": "closed set of local positions",
    "NH_REPWL": "repeated words",
    "NH_FAR": "finite automata",
}


def _human_result(table, start, verdict, args):
    """Describe an accepted result or an unresolved search."""
    from .cli.display import step_count

    if verdict == "HALT":
        steps, ones = map(int, args)
        detail = f"HALT after {step_count(steps)} with {ones:,} {'one' if ones == 1 else 'ones'}"
    elif verdict in NONHALT:
        detail = f"NONHALT    {verdict} ({_METHODS[verdict]})"
    else:
        detail = "UNKNOWN    no proof found"
        steps = _steps(args)
        if steps:
            detail += f" after {step_count(steps)}"
    return f"{table}    start {start}    {detail}"


def _input_pairs(source, start, *, exact=False):
    if start is not None and (source == "-" or os.path.exists(source)):
        raise ValueError("--start applies to a literal table. Put the start in each input row.")
    if source == "-":
        yield from _iter_pairs(sys.stdin, exact=exact)
    elif os.path.exists(source):
        with open(source, encoding="utf-8") as stream:
            yield from _iter_pairs(stream, exact=exact)
    elif TABLE_RE.fullmatch(source):
        yield from _iter_pairs([source + (" " + start if start else "")], exact=exact)
    else:
        raise ValueError(f"{source!r} is neither a file nor a 2-symbol table with states A..H")


def run_cli(args):
    from .cli.display import use_human

    if args.mode == "check-cert":
        return _run_check_cli(args)
    exact = getattr(args, "exact", False)
    if args.start is not None and not re.fullmatch("[A-H*]", args.start):
        raise ValueError("expected --start A through H" if exact else "expected --start A through H or *")
    if args.start is not None and (os.path.isfile(args.input) or args.input == "-"):
        raise ValueError("--start applies to a single table literal, use TABLE START rows in files")
    paths = [Path(p).resolve() for p in (args.out, args.cert_out) if p is not None]
    if os.path.isfile(args.input):
        paths.append(Path(args.input).resolve())
    identities = {(p.stat().st_dev, p.stat().st_ino) if p.exists() else p for p in paths}
    if len(identities) != len(paths):
        raise ValueError("use distinct paths for input, output and certificates")
    pairs = _input_pairs(args.input, args.start, exact=exact)
    t0 = time.time()

    show_progress = False

    def progress(stage, done, total):
        nonlocal show_progress
        show_progress = show_progress or total > 20000
        if show_progress:
            sys.stderr.write(f"[decide] {stage}: {done}/{total} pairs ({time.time() - t0:.0f}s)\n")

    results = decide_pairs(pairs, effort=args.effort, threads=args.threads, checker=args.checker,
                           cert_out=args.cert_out, progress=progress)
    out = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout
    human = getattr(args, "human", False) if args.out else use_human(args, stream=out)
    try:
        if human:
            if args.input == "-" or os.path.isfile(args.input):
                starts = "one start per row (default A)" if exact else "all starts unless specified"
            elif not exact and args.start in (None, "*"):
                starts = "all live starts"
            else:
                starts = f"start {args.start or 'A'}"
            print(f"{_DOMAIN}    {starts}", file=out)
        for r in results:
            if human:
                line = _human_result(r["table"], r["start"], r["verdict"], r["args"])
                if r["rejected"]:
                    line += f"    rejected claims {len(r['rejected'])}"
                print(line, file=out)
            elif getattr(args, "json", False):
                out.write(json.dumps({k: r[k] for k in ("table", "start", "status", "verdict", "args", "stage",
                                                         "checked", "rejected")}) + "\n")
            else:
                out.write(format_row(r) + "\n")
    finally:
        if args.out:
            out.close()
    summary = summarize(results)
    summary.update(effort=args.effort, checker=args.checker, seconds=round(time.time() - t0, 2))
    if human:
        if not results:
            print("No input pairs. Supply a binary table or a file of TABLE [START] rows.", file=sys.stderr)
        print(f"HALT {summary['halt']}    NONHALT {summary['nonhalt']}    UNKNOWN {summary['unknown']}"
              f"    Rejected claims {summary['rejected_by_checker']}\n"
              f"Effort {args.effort}    Checker {args.checker}    {summary['seconds']:.2f} s",
              file=sys.stderr)
    else:
        sys.stderr.write(json.dumps(summary) + "\n")
    if summary["rejected_by_checker"]:
        raise SystemExit(1)


def _select_checker(requested):
    """Probe only compilation. Execution errors and proof failures must surface."""
    if requested != "auto":
        return requested
    try:
        _binary("nh_certcheck.c")
    except _cbuild.BuildError:
        return "py"
    return "both"


def _check_json(tag, fields):
    # Prover errors and malformed headers can lack a table, start or verdict.
    if len(fields) < 3 or fields[0] == "parse":
        return dict(tag=tag, fields=fields)
    return dict(tag=tag, table=fields[0], start=fields[1], verdict=fields[2], args=fields[3:])


def _run_check_cli(args):
    from .cli.display import use_human

    human = use_human(args)
    checker = _select_checker(args.checker)
    counts = dict(OK=0, FAIL=0, UNK=0)
    # Delay publication until both checkers finish. A late disagreement or
    # crash must leave stdout empty, even when the input is very large.
    with tempfile.TemporaryFile("w+", encoding="utf-8", newline="") as rows, ExitStack() as stack:
        path = args.input
        if path == "-":
            tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="bbsolver-cert-"))
            path = Path(tmp) / "stream"
            with path.open("wb") as out:
                shutil.copyfileobj(sys.stdin.buffer, out, length=1024 * 1024)
        controls = re.compile(r"[\x00-\x08\x0a-\x1f\x7f-\x9f\u2028\u2029]")
        for tag, fields in _checked_records(path, checker, stream=True):
            counts[tag] += 1
            row = "\t".join([tag] + fields)
            if tag != "OK":
                # Keep malformed fields on one line even for splitlines() consumers.
                row = controls.sub(lambda m: m[0].encode("unicode_escape").decode("ascii"), row)
            if human:
                detail = (_human_result(fields[0], fields[1], fields[2], fields[3:]) if tag == "OK"
                          else ("UNKNOWN    no claim" if tag == "UNK" else "rejected    " + row))
                row = f"{tag:<4}    {detail}"
            elif getattr(args, "json", False):
                row = json.dumps(_check_json(tag, fields))
            rows.write(row + "\n")
        if not sum(counts.values()) and Path(path).is_file():
            with open(path, "rb") as source:
                for line in source:
                    if not line.strip() or line.lstrip().startswith(b"#"):
                        continue
                    if line.startswith(b"BBTRACE1 "):
                        raise ValueError("BBTRACE1 is a block trace. Use bbsolver check-trace TABLE FILE.")
                    raise ValueError("no verdict records found. Use the proof file from decide --cert-out FILE.")
        rows.seek(0)
        shutil.copyfileobj(rows, sys.stdout, length=64 * 1024)
    if human:
        if not sum(counts.values()):
            print("No verdict records. Zero claims were checked.", file=sys.stderr)
        print(f"Checker {checker}    OK {counts['OK']} accepted    FAIL {counts['FAIL']} rejected"
              f"    UNK {counts['UNK']} without a claim", file=sys.stderr)
    else:
        sys.stderr.write(json.dumps(dict(checker=checker, **counts)) + "\n")
    if counts["FAIL"]:
        raise SystemExit(1)
