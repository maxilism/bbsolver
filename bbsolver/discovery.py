"""Bounded blank-tape observations and exploratory probes for machine search.

The five-visit test follows Jeff Ketchersid's busy-beaver-notebook, in
workspace/bb7_holdouts/frontier. This implementation uses the solver's
table format, start states and halt conventions. A match is a search lead.
"""

from __future__ import annotations

import os

from .api import Machine
from .labels import HALT, dest_label, state_index

MAX_STEPS = 10_000_000
MAX_SPAN = 4096
MAX_STATES = 256


def _bounded(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def _advance(table, tape):
    def advance(q, h, t, lo, hi, budget):
        while lo <= h <= hi and t < budget and q != HALT:
            op = table[q][tape[h]]
            if op is None:
                break
            tape[h], direction, q = op
            h += direction
            t += 1
        return q, h, t
    return advance


def _walker(table, tape, backend):
    if backend != "python":
        from . import _cbuild, _edges
        try:
            if os.environ.get("BBSOLVER_NATIVE", "").lower() in ("0", "off", "false", "no"):
                raise _cbuild.BuildError("native builds disabled")
            return _edges.prepare(table, tape), "c"
        except (ImportError, OSError, _cbuild.BuildError) as exc:
            if backend == "c":
                raise ValueError(f"C search unavailable ({exc})") from exc
    return _advance(table, tape), "python"


def _common(a, b):
    """Length of the common prefix, with the far edge first."""
    if b.startswith(a):
        return len(a)
    # Binary search for the longest prefix instead of comparing cells in Python.
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if b.startswith(a[:mid]):
            lo = mid
        else:
            hi = mid - 1
    return lo


class _History:
    """Score five-visit windows per context. Snapshots arrive in tape order."""

    __slots__ = ("events", "left", "period")

    def __init__(self, left=False):
        self.events = []
        self.left = left
        self.period = 0

    def add(self, time, cells):
        self.events.append((time, cells))
        if len(self.events) < 5:
            return None
        # Most windows do not score. Defer building the witness lists.
        (t0, a), (t1, b), (t2, c), (t3, d), (t4, e) = self.events
        del self.events[0]  # Only four previous visits can enter the next window.
        first, second, third = len(a), len(b), len(c)
        # A unit of new span on every move forces a single direction. The
        # same state and local context start each copy. Every intermediate
        # context has now occurred at least four times in this walk, so all
        # subsequent five-visit windows have equal gains and cannot score.
        self.period = 0
        if t4 - t0 == len(e) - first and t1 - t0 == t2 - t1 == t3 - t2 == t4 - t3:
            self.period = t4 - t3
        gain = third - second
        u = gain - (second - first)
        if u <= 0:
            return None
        fourth, last = len(d), len(e)
        next_gain = fourth - third
        v, w = next_gain - gain, (last - fourth) - next_gain
        if not u < v < w:
            return None
        # Only scoring windows need their snapshots oriented far end first.
        if self.left:
            a, b, c, d, e = a[::-1], b[::-1], c[::-1], d[::-1], e[::-1]
        overlaps = [_common(a, b), _common(b, c), _common(c, d), _common(d, e)]
        retreat = overlaps[0] - overlaps[1]
        regular = (retreat > 0 and overlaps[-1] >= 4
                   and all(n == overlaps[0] - i * retreat for i, n in enumerate(overlaps)))
        geometric = u * w == v * v
        kind = ("retreat" if regular and geometric else
                "geometric" if geometric else "accelerating")
        return dict(kind=kind, times=[t0, t1, t2, t3, t4],
                    spans=[first, second, third, fourth, last],
                    overlaps=overlaps, retreat=retreat if regular else None)


_TIERS = {"none": 0, "accelerating": 1, "geometric": 2, "retreat": 3}


def _observe(table, q, config, initial=b"\0", left=False):
    """Walk from the supplied edge. Only newly visited cells create events."""
    budget, span, width, backend = config
    tape = bytearray(2 * span + 1)
    lo = span
    hi = lo + len(initial) - 1
    tape[lo:hi + 1] = initial[::-1] if left else initial
    origin = h = lo if left else hi
    advance, engine = _walker(table, tape, backend)
    view = memoryview(tape)
    history = {}
    counts = dict(accelerating=0, geometric=0, retreat=0)
    witness = snapshot = None
    best = "none"
    t = 0
    while True:
        q, h, t = advance(q, h, t, lo, hi, budget)
        if q == HALT:
            status = "HALT"
            break
        if not lo <= h <= hi:
            left = h < lo
            if left:
                lo = h
            else:
                hi = h
            if hi - lo + 1 >= width:
                # Store immutable snapshots and contexts in tape order.
                cells = view[lo:hi+1].tobytes()
                context = cells[:width] if left else cells[-width:]
                key = (left, q, context)
                visits = history.get(key)
                if visits is None:
                    visits = history[key] = _History(left)
                event = visits.add(t, cells)
                if event:
                    kind = event["kind"]
                    counts[kind] += 1
                    if _TIERS[kind] > _TIERS[best]:
                        best = kind
                        inward = context if left else context[::-1]
                        witness = dict(event, side="left" if left else "right",
                                       state=dest_label(q), inward="".join(map(str, inward)))
                        snapshot = (q, left, cells[::-1] if left else cells)
                elif engine == "c" and (period := visits.period):
                    # Keep the Python walker literal for differential testing.
                    n = min(span - len(cells), budget - t)
                    pattern = cells[period:0:-1] if left else cells[-period-1:-1]
                    writes = (pattern * (n // period + 1))[:n]
                    if left:
                        tape[h-n+1:h+1] = writes[::-1]
                        lo = h = h - n
                    else:
                        tape[h:h+n] = writes
                        hi = h = h + n
                    for _ in range(n % period):
                        q = table[q][0][2]
                    t += n
        if table[q][tape[h]] is None:
            status = "UNDEFINED"
            break
        if hi - lo + 1 == span:
            status = "SPAN_LIMIT"
            break
        if t == budget:
            status = "STEP_LIMIT"
            break
    if status in ("HALT", "UNDEFINED"):
        best = "none"
    # Every write, including a halting write, lies inside the visited span.
    outcome = dict(status=status, steps=t, head=h-origin, state=dest_label(q),
                   span=hi-lo+1, ones=tape.count(1, lo, hi+1),
                   nonblank=hi-lo+1-tape.count(0, lo, hi+1),
                   signal=best, counts=counts, witness=witness, backend=engine)
    return outcome, snapshot


def _cut(cells, shared):
    """Find the longest periodic stretch near the far edge, keeping its phase."""
    best = (0, 0, 0)
    for offset in range(min(40, shared)):
        for period in range(1, min(12, (shared-offset)//6) + 1):
            block = cells[offset:offset+period]
            if not any(block):
                continue
            end = offset + period
            while end + period <= shared and cells[end:end+period] == block:
                end += period
            # Keep four or five copies and preserve the parity of the count.
            removed = ((end - offset) // period - 4) // 2 * 2 * period
            if removed > best[0]:
                best = removed, offset, period
    return best


def _probe(table, snapshot, witness, config):
    """Repeat one observation on a deliberately shortened, prepared tape."""
    q, left, cells = snapshot
    removed, at, period = _cut(cells, min(witness["overlaps"]))
    region = "far"
    if not removed:
        # An expanding working block may be visible only at the active end.
        # Leave the whole local context at the head intact.
        margin = config[2]
        removed, offset, period = _cut(cells[:-margin][::-1], len(cells)-margin)
        at = len(cells) - margin - offset - removed
        region = "active"
    if not removed:
        return {"scope": "prepared", "status": "NO_CUT"}
    shorter = cells[:at] + cells[at+removed:]
    row, _ = _observe(table, q, config, shorter, left)
    return dict(row, scope="prepared", removed=removed, period=period,
                from_far_edge=at, region=region, source_step=witness["times"][-1])


def scan(machine, *, start="A", steps=300_000, span=MAX_SPAN, context=8,
         undefined="stop", backend="auto", probe_steps=0):
    """Observe a blank run. A prepared probe can never change its outcome."""
    machine = machine if isinstance(machine, Machine) else Machine.from_text(machine)
    _bounded(machine.states, 1, MAX_STATES, "states")
    q = _bounded(state_index(start), 0, machine.states-1, "start index")
    _bounded(steps, 0, MAX_STEPS, "steps")
    _bounded(span, 2, MAX_SPAN, "span")
    _bounded(context, 1, span, "context")
    _bounded(probe_steps, 0, MAX_STEPS, "probe steps")
    if backend not in ("auto", "c", "python") or undefined not in ("stop", "1RZ"):
        raise ValueError("invalid backend or undefined policy")
    table = machine.table
    if undefined == "1RZ":
        table = tuple(tuple(op or (1, 1, HALT) for op in row) for row in table)
    row, snapshot = _observe(table, q, (steps, span, context, backend))
    row.update(table=machine.to_text(compact=True), start=start, undefined=undefined,
               scope="blank", step_limit=steps, span_limit=span, context=context)
    if probe_steps and row["signal"] != "none":
        row["probe"] = _probe(table, snapshot, row["witness"], (probe_steps, span, context, backend))
    return row


def priority(row):
    """Order living runs by the best observed pattern, then by window counts."""
    counts = row["counts"]
    return (_TIERS[row["signal"]], counts["retreat"], counts["geometric"], counts["accelerating"])
