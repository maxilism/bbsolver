"""Stream tables through search, keeping ranking independent of proof commands."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import heapq
from itertools import islice, tee
import json
import sys

from .._witness import _pairs
from ..api import Machine
from ..discovery import MAX_SPAN, MAX_STEPS, MAX_STATES, priority, scan
from ..labels import state_index, state_label
from ..neighbors import _rooted_key, neighbors


def _limit(lo, hi):
    def number(arg):
        n = int(arg)
        if not lo <= n <= hi:
            raise argparse.ArgumentTypeError(f"expected {lo} to {hi}")
        return n
    return number


def add_actions(actions):
    p = actions.add_parser("neighbors", aliases=["nearby"], help="list nearby machines with the same stop slots")
    p.add_argument("table", help="compact seed table or .bbc file")
    p.add_argument("--radius", type=int, choices=(1, 2), default=1,
                   help="maximum changed instructions, excluding the seed")
    p.add_argument("--move-halt", action="store_true",
                   help="also relocate a single stop within radius two")
    p.add_argument("--limit", type=_limit(1, 10_000_000), help="maximum tables to emit")
    _formats(p)
    for name, help_text in (("scan", "observe each machine from blank tape"),
                            ("rank", "keep the strongest growth signals among live runs")):
        p = actions.add_parser(name, help=help_text,
                               description=help_text.capitalize() + ". A signal is only a lead.")
        p.add_argument("table", metavar="INPUT", help="compact table, file of TABLE [START] lines or -")
        p.add_argument("--start", default=None, help="initial state or all, overrides input starts")
        p.add_argument("--steps", type=_limit(0, MAX_STEPS), default=300_000,
                       help="per-run budget (default 300000)")
        p.add_argument("--span", type=_limit(2, MAX_SPAN), default=MAX_SPAN,
                       help="stop at this visited width (default 4096)")
        p.add_argument("--context", type=_limit(1, MAX_SPAN), default=8,
                       help="cells read inward at a fresh edge (default 8)")
        p.add_argument("--probe-steps", type=_limit(0, MAX_STEPS), default=0,
                       help="optional separate budget for a shortened tape")
        p.add_argument("--undefined", choices=("stop", "1RZ"), default="stop")
        p.add_argument("--backend", choices=("auto", "python", "c"), default="auto")
        p.add_argument("--unique", action="store_true",
                       help="keep the first reachable graph per start up to relabeling and reflection")
        p.add_argument("--hits-only", action="store_true", help="only emit strict retreat matches")
        if name == "rank":
            p.add_argument("--prefilter", choices=("c", "jax-cpu", "jax-gpu", "jax-tpu", "cuda", "cuda-auto"),
                           help="skip early terminals using a batched literal run")
            p.add_argument("--top", type=_limit(1, 10_000), default=10,
                           help="maximum live runs to keep (default 10)")
        _formats(p)


def _formats(p):
    fmt = p.add_mutually_exclusive_group()
    fmt.add_argument("--human", action="store_true", help="short summary (terminal default)")
    fmt.add_argument("--json", action="store_true", help="JSON Lines (default when redirected)")
    fmt.add_argument("--tables", action="store_true", help="compact tables with any non-A start")
    fmt.add_argument("--pairs", action="store_true",
                     help="one TABLE START per line, including A. Slots stay unchanged. "
                          "The decide command treats --- as 1RZ.")


def add_subparser(modes):
    p = modes.add_parser("search", help="screen, rank or vary machines")
    add_actions(p.add_subparsers(dest="action", required=True))


def _records(stream):
    number = 0
    previous = None
    # Allow a full 64 KiB table, the longest possible start and CRLF.
    # One extra character detects truncated lines. Keep the JSON line cap.
    read_size = 65536 + len(" [9999]\r\n") + 1
    while line := stream.readline(read_size):
        number += 1
        text = line.strip()
        if len(line) > 65536:
            if (len(line) >= read_size or not text or text.startswith(("#", "{"))
                    or len(text.split(None, 1)[0]) > 65536):
                raise ValueError(f"line {number} too long")
        if not text or text.startswith("#"):
            continue
        try:
            if text.startswith("{"):
                # Never trust scores or verdicts in a saved row. Replay the input.
                row = json.loads(text, object_pairs_hook=_pairs)
                table, start = row["table"], row.get("start", "A")
            else:
                fields = text.split()
                if len(fields) > 2:
                    raise ValueError("expected TABLE [START]")
                table, start = fields[0], fields[1] if len(fields) > 1 else "A"
            if not isinstance(start, str) or not isinstance(table, str):
                raise ValueError("table and start must be strings")
            # Consecutive TABLE START pairs often share an immutable table.
            if table != previous:
                machine = Machine.from_text(table)
                previous = table
        except (ValueError, KeyError, TypeError, RecursionError) as exc:
            raise ValueError(f"line {number}: invalid machine record ({str(exc)[:160]})") from exc
        yield machine, start


def _cases(args):
    # A stream may contain no machines, so validate an explicit start up front.
    if args.start not in (None, "all") and state_index(args.start) >= MAX_STATES:
        raise ValueError(f"start {args.start} exceeds maximum {MAX_STATES} states")
    if args.table == "-":
        source = nullcontext(sys.stdin)
    else:
        try:
            literal = Machine.from_text(args.table)
        except (ValueError, RecursionError):
            source = open(args.table, encoding="utf-8")
        else:
            source = nullcontext(None)
    seen = set()
    with source as stream:
        inputs = _records(stream) if stream is not None else [(literal, "A")]
        for machine, label in inputs:
            if machine.states > MAX_STATES:
                raise ValueError(f"maximum {MAX_STATES} states")
            start = label if args.start is None else args.start
            starts = range(machine.states) if start == "all" else (state_index(start),)
            for q in starts:
                if q >= machine.states:
                    raise ValueError(f"start {start} exceeds table dimensions")
                if args.unique:
                    key = _rooted_key(machine, q, compact=True)
                    if key in seen:
                        continue
                    seen.add(key)
                yield machine, state_label(q)


def _from_a(machine, start):
    """Batch runs always start in A. Swap the named row and its targets."""
    if start == "A":
        return machine
    q = state_index(start)
    swap = {0: q, q: 0}
    rows = []
    for i in range(machine.states):
        row = []
        for op in machine.table[swap.get(i, i)]:
            if op is None or op[2] not in swap:
                row.append(op)
            else:
                write, direction, dest = op
                row.append((write, direction, swap[dest]))
        rows.append(tuple(row))
    # Only permute live states of an already validated immutable Machine.
    # Reusing its internal tuple format avoids a round trip through JSON rows.
    result = object.__new__(Machine)
    object.__setattr__(result, "table", tuple(rows))
    return result


def _prefilter(cases, args):
    """No run can reach the span cap in fewer than span - 1 moves."""
    from ..batch import _survival_mask

    budget = min(args.steps, args.span - 1)
    # The mask is streamed in chunks bounded by both rows and slots.
    to_run, original = tee(cases)
    inputs = (_from_a(m, s) for m, s in to_run)
    keep = _survival_mask(inputs, budget, backend=args.prefilter, undefined=args.undefined)
    for live, case in zip(keep, original, strict=True):
        if live:
            yield case


def _observations(args):
    if args.context > args.span:
        raise ValueError("context exceeds span")
    cases = _cases(args)
    if getattr(args, "prefilter", None):
        cases = _prefilter(cases, args)
    for machine, name in cases:
        row = scan(machine, start=name, steps=args.steps, span=args.span,
                   context=args.context, backend=args.backend, undefined=args.undefined,
                   probe_steps=args.probe_steps)
        if not args.hits_only or row["signal"] == "retreat":
            yield row


def _results(args):
    if args.action in ("neighbors", "nearby"):
        seed, start = args.table, "A"
        if seed.endswith(".bbc"):
            from ..report import load
            case = load(seed)["input"]
            if case["tape"] or case["head"]:
                raise ValueError("nearby requires a blank start at head 0")
            seed, start = case["table"], case["start"]
        edits = neighbors(seed, radius=args.radius, move_halt=args.move_halt)
        for table, changed in islice(edits, args.limit):
            yield dict(table=table, changed=changed, **({"start": start} if start != "A" else {}))
    elif args.action == "rank":
        live = (r for r in _observations(args) if r["status"] in ("STEP_LIMIT", "SPAN_LIMIT"))
        yield from heapq.nlargest(args.top, live, key=priority)
    else:
        yield from _observations(args)


def run_cli(args, emit):
    human = args.human or (not args.json and sys.stdout.isatty())
    for row in _results(args):
        name = row.get("start", "A")
        if args.pairs:
            print(row["table"], name)
        elif args.tables:
            print(row["table"] + ("" if name == "A" else " " + name))
        elif not human:
            emit(row)
        elif "changed" in row:
            print(row["table"] + ("" if name == "A" else " " + name),
                  "changed", ", ".join(row["changed"]))
        else:
            extra = ""
            if row["witness"]:
                extra += f"   first {row['witness']['kind']} at {row['witness']['times'][-1]:,}"
            if "probe" in row:
                extra += f"   prepared {row['probe']['status']}"
            print(f"{row['table']} {name}   {row['status']} after {row['steps']:,} steps"
                  f"   span {row['span']}   signal {row['signal']}{extra}")
