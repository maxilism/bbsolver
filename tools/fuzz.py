#!/usr/bin/env python3
"""Check short random machines against an independent dense tape interpreter.

Check saved results and replay certificates from four methods. Compare
observations within the first 96 transitions.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from typing import NamedTuple

root = Path(__file__).absolute().parent.parent
if (root / "bbsolver" / "__init__.py").is_file():
    sys.path.insert(0, str(root))

from bbsolver import Machine, analyze, frontier, nested, paired, reach, resume, run, verify
from bbsolver.machine import canonicalize_tnf


LIMIT = 96
LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYabcdefghijklmnopqrstuvwxyz"


def label(q):
    if q == "Z":
        return q
    return LABELS[q] if q < len(LABELS) else f"[{q}]"


def generate(rng, case):
    symbols = 2 + (case - 1) % 9
    states = 52 if case % 50 == 0 else rng.randint(1, 6)

    def instruction():
        choice = rng.randrange(10)
        if choice == 0:
            return None
        dest = "Z" if choice == 1 else rng.randrange(states)
        return [rng.randrange(symbols), rng.choice("LR"), dest]

    rows = [[instruction() for _ in range(symbols)] for _ in range(states)]
    start = 51 if states == 52 else rng.randrange(states)
    tape = "".join(str(rng.randrange(symbols)) for _ in range(rng.randrange(10)))
    return rows, start, tape, rng.randint(-2, len(tape) + 1), rng.randint(1, 5)


class Frame(NamedTuple):
    state: int | str
    head: int
    read: int
    ones: int
    nonblank: int


def orbit(rows, start, policy, word="", head=0):
    """Keep every observation through the first stop or LIMIT executed moves."""
    origin = LIMIT + abs(head)
    cells = [0] * (2 * origin + len(word) + 1)
    cells[origin:origin + len(word)] = map(int, word)
    history = []
    state = start
    for t in range(LIMIT + 1):
        i = head + origin
        history.append(Frame(state, head, cells[i], cells.count(1), len(cells) - cells.count(0)))
        if state == "Z" or t == LIMIT:
            break
        rule = rows[state][cells[i]]
        if rule is None and policy == "stop":
            break
        cells[i], direction, state = rule or (1, "R", "Z")
        head += 1 if direction == "R" else -1
    return history


def endpoint(rows, history, policy, limit):
    t = min(limit, len(history) - 1)
    q, head, digit, ones, nonblank = history[t]
    status, kind = "STEP_LIMIT", None
    if q == "Z":
        prev = history[t - 1]
        kind = "normalized" if rows[prev.state][prev.read] is None else "explicit"
        status = "HALT"
    elif rows[q][digit] is None and policy == "stop":
        status = "UNDEFINED"
    return dict(status=status, steps=t, state=label(q), state_index=-1 if q == "Z" else q,
                head=head, ones=ones, nonblank=nonblank, halt_kind=kind)


def compare(test, expected, actual):
    if expected != actual:
        raise AssertionError(f"{test}\nexpected {expected!r}\nobserved {actual!r}")


def check_normalization(table, rows, start, history):
    result = canonicalize_tnf(table, start, max_steps=LIMIT, require_1rb=False)
    states, symbols = result["state_map"], result["symbol_map"]
    # First visits and first writes give the two permutations. Unseen entries
    # retain their relative order at the end of each list.
    visits = [f.state for f in history if f.state != "Z"]
    writes = [rows[f.state][f.read][0] for f in history[:-1]]
    state_order = list(dict.fromkeys([*visits, *range(len(rows))]))
    symbol_order = list(dict.fromkeys([0, *writes, *range(len(rows[0]))]))
    compare("state order", list(range(len(rows))), [states[q] for q in state_order])
    compare("symbol order", list(range(len(rows[0]))), [symbols[s] for s in symbol_order])
    first = rows[start][0]
    compare("reflection", first is not None and first[1] == "L", result["mirrored"])
    renamed = json.loads(Machine(result["table"]).to_text(compact=False))
    for q, row in enumerate(rows):
        for digit, rule in enumerate(row):
            expected = None
            if rule:
                write, move, dest = rule
                if result["mirrored"]:
                    move = "R" if move == "L" else "L"
                expected = [symbols[write], move, "Z" if dest == "Z" else states[dest]]
            compare(f"renamed {label(q)}{digit}", expected, renamed[states[q]][symbols[digit]])


def check_drift(history, status, t, state, period, shift, gain):
    compare("drift survives literal prefix", "STEP_LIMIT", status)
    if t + period <= LIMIT:
        a, b = history[t], history[t + period]
        compare("period", (state, state, shift, gain),
                (label(a.state), label(b.state), b.head - a.head, b.nonblank - a.nonblank))


def check_proofs(table, rows, start, history, policy, width, counts):
    obs = endpoint(rows, history, policy, LIMIT)
    result = nested.discover(table, start=start, undefined=policy, width=width,
                             max_actions=64, max_steps=512)
    if result.verdict != "UNKNOWN":
        replay = nested.check(table, result.certificate, start=start, undefined=policy)
        compare("nested replay", result, replay)
        counts["nested"] += 1
        if result.steps <= LIMIT or obs["status"] != "STEP_LIMIT":
            prev = history[-2] if obs["status"] == "HALT" else history[-1]
            expected = (obs["status"], obs["halt_kind"] or "undefined",
                        label(prev.state) + str(prev.read), obs["steps"], obs["head"],
                        obs["ones"], obs["nonblank"])
            actual = (result.verdict, result.kind, result.slot, result.steps,
                      result.head, result.ones, result.nonblank)
            compare("terminal read", expected, actual)
    if policy != "stop":
        return

    live = history[:-1] if obs["status"] == "HALT" else history
    target = live[-1].head
    t = next(i for i, frame in enumerate(live) if frame.head == target)
    arrival = reach.discover(table, target, start, max_steps=t)
    compare("first live arrival", ("ARRIVED", t, label(live[t].state), target, live[t].read),
            (arrival.verdict, arrival.steps, arrival.state, arrival.head, arrival.read))
    compare("reach replay", arrival, reach.check(table, arrival.certificate, target, start))
    counts["reach"] += 1

    pair = paired.discover(table, start=start, max_actions=64, max_work=1024)
    if pair.verdict != "UNKNOWN":
        compare("paired replay", pair, paired.check(table, pair.certificate, start=start))
        counts["paired"] += 1
        if pair.verdict == "NH_DRIFT":
            check_drift(history, obs["status"], pair.steps, pair.state, pair.period,
                        pair.shift, pair.gain)
        elif pair.steps < LIMIT or obs["status"] != "STEP_LIMIT":
            last = live[-1]
            verdict = {"HALT": "EXPLICIT", "UNDEFINED": "MISSING"}.get(obs["status"])
            expected = (verdict, len(live) - 1, label(last.state), *last[1:])
            actual = (pair.verdict, pair.steps, pair.state, pair.head,
                      pair.read, pair.ones, pair.nonblank)
            compare("before terminal action", expected, actual)

    bounds = frontier.Bounds(width=width, max_actions=32, max_marker=8, max_period=32,
                             max_crossing=64, max_work=512)
    drift = frontier.detect(table, start, bounds=bounds)
    if drift.verdict != "UNKNOWN":
        c = drift.certificate
        compare("frontier replay", drift, frontier.check(table, start, c, bounds=bounds))
        counts["frontier"] += 1
        sign = 1 if c["side"] == "R" else -1
        check_drift(history, obs["status"], c["time"], c["state"], c["period"],
                    sign * c["shift"], c["gain"])
        if c["time"] <= LIMIT:
            compare("frontier population", history[c["time"]].nonblank, c["population"])


def check_results(machine, rows, start, word, head, history, policy, counts):
    # Stop just before a terminal read or move, then cross it on resume.
    cut = max(0, len(history) - 2)
    record = analyze(machine, start=label(start), tape=word, head=head, undefined=policy, steps=cut)
    for limit in (cut, LIMIT):
        if limit != cut:
            previous = record
            record = resume(previous, steps=limit)
            compare("resumed input", previous["input"], record["input"])
            compare("resume history", [previous["sha256"]], [r["sha256"] for r in record["history"]])
            counts["resumes"] += 1
        record = json.loads(json.dumps(record))
        expected = endpoint(rows, history, policy, limit)
        compare("saved observation", expected, record["observation"])
        verdict = expected["status"]
        if verdict == "STEP_LIMIT":
            summary = dict(status="UNKNOWN", verdict="UNKNOWN", steps=None, ones=None)
        else:
            summary = dict(status="VERIFIED" if verdict == "HALT" else "OBSERVED",
                           verdict=verdict, steps=expected["steps"], ones=expected["ones"])
        compare("replay", summary, verify(record))
        counts["results"] += 1
        if verdict != "STEP_LIMIT":
            break


def check_case(rows, start, tape, head, width, counts):
    machine = Machine(rows)
    table = machine.to_text(compact=True)
    compare("JSON rows", rows, json.loads(machine.to_text(compact=False)))
    compare("compact round trip", machine, Machine.from_text(table))
    compare("default round trip", machine, Machine.from_text(machine.to_text()))
    for policy in ("stop", "1RZ"):
        for blank, word, h in ((True, "", 0), (False, tape, head)):
            history = orbit(rows, start, policy, word, h)
            last = len(history) - 1
            for limit in sorted({0, max(0, last - 1), last, min(LIMIT, last + 1)}):
                actual = run(machine, limit, tape=word, head=h, start=label(start), undefined=policy)
                compare(f"run {policy} {word=!r} {h=} {limit=}",
                        endpoint(rows, history, policy, limit), actual.to_dict())
                counts["runs"] += 1
            check_results(machine, rows, start, word, h, history, policy, counts)
            if blank and policy == "stop":
                check_normalization(table, rows, start, history)
            if blank:
                check_proofs(table, rows, label(start), history, policy, width, counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
        epilog="Try python3 tools/fuzz.py --seed 42 --cases 500. "
               "Repeat a failing run with the same seed and the case number as --cases.")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--cases", type=int, default=100, help="tables to test (default 100)")
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("--cases must be positive")
    rng = random.Random(args.seed)
    counts = Counter()
    for case in range(1, args.cases + 1):
        rows, start, tape, head, width = generate(rng, case)
        try:
            check_case(rows, start, tape, head, width, counts)
        except Exception:
            print(f"Reproduce with python3 tools/fuzz.py --seed {args.seed} --cases {case}\n"
                  f"Failed {case=} {start=} {tape=!r} {head=} {width=}\n"
                  f"machine={json.dumps(rows, separators=(',', ':'))}", file=sys.stderr)
            raise
    print(f"OK seed={args.seed} cases={args.cases}", *(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
