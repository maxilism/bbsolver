"""Exact binary countdowns on 2–10 symbol tapes, with independent replay."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Literal

from . import Machine
from .labels import HALT, state_index, state_label

__all__ = ["CountdownResult", "Frontier", "check", "discover"]

MAX_BYTES = 192 * 1024
MAX_TABLE_BYTES = 64 * 1024
MAX_REWRITES = 320
DEFAULT_WORK = 500_000
Policy = Literal["stop", "1RZ"]


def _nonblank(word):
    return len(word) - word.count("0")


@dataclass(frozen=True, slots=True)
class Frontier:
    """A complete tape: word ** copies followed by suffix, with blank exterior."""

    state: str
    head: int
    direction: Literal["L", "R"]
    word: str
    copies: int
    suffix: str
    steps: int
    ones: int
    symbols: int = 2

    @property
    def nonblank(self) -> int:
        return self.copies * _nonblank(self.word) + _nonblank(self.suffix)

    def to_dict(self) -> dict:
        result = dict(state=self.state, head=str(self.head), direction=self.direction,
                      word=self.word, copies=str(self.copies), suffix=self.suffix,
                      steps=str(self.steps), ones=str(self.ones))
        if self.symbols > 2:
            result["nonblank"] = str(self.nonblank)
        return result


@dataclass(frozen=True, slots=True)
class CountdownResult:
    """UNKNOWN may have a checked finite frontier, with no terminal conclusion."""

    verdict: Literal["HALT", "UNDEFINED", "NONHALT", "UNKNOWN", "REJECTED"]
    reason: str
    kind: str | None = None
    rewrites: int = 0
    depth: int = 0
    frontier: Frontier | None = None
    slot: str | None = None
    steps: int | None = None
    ones: int | None = None
    head: int | None = None
    cycle_start: int | None = None
    period: int | None = None
    certificate: str | None = field(default=None, repr=False)
    nonblank: int | None = None

    def to_dict(self) -> dict:
        def decimal(n):
            return None if n is None else str(n)

        result = dict(verdict=self.verdict, reason=self.reason, kind=self.kind,
                      rewrites=self.rewrites, depth=self.depth,
                      frontier=self.frontier.to_dict() if self.frontier else None,
                      slot=self.slot, steps=decimal(self.steps), ones=decimal(self.ones),
                      head=decimal(self.head), cycle_start=decimal(self.cycle_start),
                      period=decimal(self.period),
                      sha256=hashlib.sha256(self.certificate.encode("ascii")).hexdigest()
                      if self.certificate else None)
        if self.frontier and self.frontier.symbols > 2:
            result["nonblank"] = decimal(self.nonblank)
        return result


def _require(valid, message):
    if not valid:
        raise ValueError(message)


def _integer(value, low, high):
    _require(type(value) is int and low <= value <= high, "integer outside receipt limits")


def _text(value, alphabet, low, high):
    _require(type(value) is str and low <= len(value) <= high
             and all(c in alphabet for c in value), "invalid token or word")


def _array(value, size):
    _require(type(value) is list and len(value) == size, "wrong receipt shape")
    return value


def _state(label, machine):
    # Even the smallest rows fit fewer than 10,000 states under the table cap.
    _require(type(label) is str and len(label) <= 6, "expected a live state label")
    index = state_index(label)
    _require(index < machine.states, "state outside the table")
    return index


def _launch(table, start, undefined, max_rewrites):
    _require(type(table) is str and 6 <= len(table) <= MAX_TABLE_BYTES
             and table.isascii() and table[0] in "0123456789-",
             "expected a compact table within 64 KiB")
    machine = Machine.from_text(table)
    _require(machine.to_text(compact=True) == table, "expected a compact table with 2..10 symbols")
    _state(start, machine)
    _require(type(undefined) is str and undefined in ("stop", "1RZ"), "expected stop or 1RZ")
    _integer(max_rewrites, 1, MAX_REWRITES)
    return machine


def _encode(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n"


def _decode(data):
    def integer(s):
        _require(len(s) <= 4, "oversized integer")
        return int(s)

    def invalid(_):
        raise ValueError("only arrays, words and integers are allowed")

    _require(type(data) is str and len(data) <= MAX_BYTES and data.isascii(), "invalid receipt size or encoding")
    obj = json.loads(data, parse_int=integer, parse_float=invalid, parse_constant=invalid,
                     object_pairs_hook=invalid)
    _require(_encode(obj) == data, "expected canonical BBCOUNT1 line")
    return _array(obj, 10)


def _cells(word, offset=0):
    return {offset + j: int(char) for j, char in enumerate(word) if char != "0"}


class _Replay:
    """Sparse positions increase in the direction in which words are printed."""

    def __init__(self, machine, sign):
        self.machine = machine
        self.alphabet = "0123456789"[:machine.symbols]
        self.sign = sign

    def run(self, tape, state, pos, steps, low, high):
        for _ in range(steps):
            _require(low <= pos <= high, "read outside the known strip")
            op = self.machine.table[state][tape.get(pos, 0)]
            _require(op is not None and op[2] != HALT, "earlier halt or undefined instruction")
            write, move, state = op
            if write:
                tape[pos] = write
            else:
                tape.pop(pos, None)
            pos += self.sign * move
        return tape, state, pos

    def strip(self, word, state, entry, cost, output, target, exit_pos):
        result = self.run(_cells(word), state, entry, cost, 0, len(word)-1)
        _require(result == (_cells(output), target, exit_pos), "strip effect or cost differs")


def _validate_blocks(tm, anchor, digits):
    q, z, x, edge, fx, f, pad, bx = _array(anchor, 8)
    y, h, guard, fy, b, by, hy = _array(digits, 7)
    q, z = _state(q, tm.machine), _state(z, tm.machine)
    for word in (x, y):
        _text(word, tm.alphabet, 1, 8)
    for word, size in ((f, len(x)), (b, len(y)), (h, len(y))):
        _text(word, tm.alphabet, size, size)
    _require(_nonblank(x) and len({x, y, h}) == 3, "degenerate block alphabet")
    _integer(edge, 1, 48)
    for cost in (fx, bx, fy, by, hy):
        _integer(cost, 1, 96)
    _integer(pad, 0, 3)
    _text(guard, tm.alphabet, pad, 3)
    # Reverse X also occurs on the first block, whose predecessor is blank.
    # Every digit and local suffix has at least one transformed block to its left.
    zeros = "0" * pad
    _require(guard.endswith(zeros) and f.endswith(guard) and b.endswith(guard),
             "guard unavailable at a predecessor")
    _require(tm.run({}, z, -1, edge, -48, -1) == (_cells(x, -len(x)), q, -len(x)),
             "wrong blank boundary extension")
    tm.strip(x, q, 0, fx, f, q, len(x))
    tm.strip(zeros + f, z, pad + len(x)-1, bx, zeros + x, z, pad-1)
    tm.strip(y, q, 0, fy, b, q, len(y))
    g = len(guard)
    tm.strip(guard + b, z, g + len(y)-1, by, guard + h, z, g-1)
    tm.strip(guard + h, q, g, hy, guard + y, z, g-1)
    return q, z


def _replay(tm, start, undefined, anchor, digits, launch, path, end, certificate):
    q, z = _validate_blocks(tm, anchor, digits)
    _, _, x, edge, fx, f, _, bx = anchor
    y, _, guard, fy, b, by, hy = digits
    g = len(guard)
    protector = _cells(guard, -g)
    _integer(launch, 0, 2048)
    tape, state, origin = tm.run({}, state_index(start), 0, launch, -2048, 2048)
    _require(state == q and {i-origin: v for i, v in tape.items() if i < origin + len(x)} == _cells(x),
             "blank launch does not reach the claimed frontier")

    def tail(cells, offset):
        return "".join(str(cells.get(i, 0)) for i in range(offset, max(cells, default=-1)+1))

    def word(tokens):
        _text(tokens, "XY", 0, 512)
        return "".join(x if token == "X" else y for token in tokens)

    def cut(tokens):
        left = word(tokens)
        _require(w.startswith(left), "cut does not match the current word")
        suffix = w[len(left):]
        return left, protector | _cells(suffix), len(suffix) + 95

    w = tail(tape, origin + len(x))
    clock, copies, depth = launch, 1, 0
    past = []
    for event in path:
        tokens, dt = _array(event, 2)
        _integer(dt, 1, 1000)
        left, initial, high = cut(tokens)
        past.append((w, tokens))
        result, state, pos = tm.run(initial, q, 0, dt, -g, high)
        _require((state, pos) == (z, -1) and {i: v for i, v in result.items() if i < 0} == protector,
                 "wrong return state, position or restored guard")
        w = left + tail(result, 0)
        _require(len(w) <= 4096, "residual word exceeds limit")

        # One suffix transfer and then D-1 binary decrements. The number of
        # round trips over an X in the cut halves at every preceding Y.
        p = tokens.count("Y")
        depth = max(depth, p)
        d = 1 << p
        crosses = d * copies + d * (d-1) // 2
        frequency = d
        for token in tokens:
            if token == "Y":
                frequency //= 2
            else:
                crosses += frequency
        clock += dt + d * edge + crosses * (fx + bx) + (d-1) * (fy + by + hy)
        copies += d

    frontier = Frontier(state_label(q), tm.sign * (origin - (copies-1) * len(x)),
                        "R" if tm.sign == 1 else "L", x, copies, w, clock,
                        copies * x.count("1") + w.count("1"), tm.machine.symbols)
    info = dict(frontier=frontier, certificate=certificate, rewrites=len(path), depth=depth)
    _require(type(end) is list and bool(end), "missing conclusion")
    kind = end[0]
    if kind == "prefix":
        _array(end, 1)
        return CountdownResult("UNKNOWN", "verified finite prefix only", kind, **info)
    if kind == "loop":
        _, j, keep, insert = _array(end, 4)
        _integer(j, 0, len(past)-1)
        old, tokens = past[j]
        _integer(keep, 0, len(tokens))
        common = tokens[:keep]
        _require(all(cut_tokens.startswith(common) for _, cut_tokens in past[j:]),
                 "a rewrite crosses the protected token prefix")
        left = word(common)
        _require(w == left + word(insert) + old[len(left):], "loop insertion differs")
        return CountdownResult("NONHALT", "checked contextual loop", kind, **info)

    _require(kind in ("cycle", "stop"), "unrecognized conclusion")
    _array(end, 4 if kind == "cycle" else 3)
    tokens, t = end[1:3]
    _integer(t, 0, 1000)
    left, initial, high = cut(tokens)
    prior = clock + fx * (copies + tokens.count("X")) + fy * tokens.count("Y")
    a, state, pos = tm.run(initial.copy(), q, 0, t, -g, high)
    if kind == "cycle":
        u = end[3]
        _integer(u, 0, t-1)
        _require(tm.run(initial, q, 0, u, -g, high) == (a, state, pos),
                 "local configurations differ")
        return CountdownResult("NONHALT", "checked exact cycle", kind, **info,
                               cycle_start=prior + u, period=t-u)

    _require(-g <= pos <= high, "terminal read outside the known strip")
    symbol = a.get(pos, 0)
    command = tm.machine.table[state][symbol]
    slot = state_label(state) + str(symbol)
    head = tm.sign * (origin + len(x) + len(left) + pos)
    # The local replay includes the original guard cells of the last F or B.
    # Count them only in the replay, where their values may have changed.
    nx, ny = copies + tokens.count("X"), tokens.count("Y")
    ones = (nx * f.count("1") + ny * b.count("1")
            - guard.count("1") + sum(v == 1 for v in a.values()))
    nonblank = nx * _nonblank(f) + ny * _nonblank(b) - len(protector) + len(a)
    if command is None and undefined == "stop":
        return CountdownResult("UNDEFINED", "first missing read", "undefined", **info,
                               slot=slot, steps=prior+t, ones=ones, nonblank=nonblank, head=head)
    normalized = command is None
    write, move, target = (1, 1, HALT) if normalized else command
    _require(target == HALT, "claimed terminal instruction is live")
    return CountdownResult("HALT", "checked first halt", "normalized" if normalized else "explicit",
                           **info, slot=slot, steps=prior+t+1, ones=ones + (write == 1) - (symbol == 1),
                           nonblank=nonblank + (write != 0) - (symbol != 0), head=head + move)


def check(
    table: str, certificate: str, start: str = "A", *,
    undefined: Policy = "stop", max_rewrites: int = MAX_REWRITES,
) -> CountdownResult:
    """Replay a canonical BBCOUNT1 receipt. No search module is needed."""
    machine = _launch(table, start, undefined, max_rewrites)
    try:
        tag, source, initial, policy, sign, anchor, digits, launch, path, end = _decode(certificate)
        _require((tag, source, initial, policy) == ("BBCOUNT1", table, start, undefined),
                 "wrong receipt, table, start or policy")
        _integer(sign, -1, 1)
        _require(sign != 0, "missing orientation")
        _require(type(path) is list and len(path) <= MAX_REWRITES, "invalid rewrite chain")
        if len(path) > max_rewrites:
            return CountdownResult("UNKNOWN", "replay budget exhausted")
        return _replay(_Replay(machine, sign), start, undefined,
                       anchor, digits, launch, path, end, certificate)
    except (ValueError, RecursionError):
        return CountdownResult("REJECTED", "invalid receipt or replay mismatch")


def discover(
    table: str, start: str = "A", *, undefined: Policy = "stop",
    max_rewrites: int = MAX_REWRITES, work: int = DEFAULT_WORK,
) -> CountdownResult:
    """Search for a receipt and independently check it before reporting a result."""
    machine = _launch(table, start, undefined, max_rewrites)
    _integer(work, 1, 2_000_000)
    from ._countdown_search import propose
    proposal = propose(machine, start, max_rewrites, work)
    if proposal is not None:
        data = _encode(["BBCOUNT1", table, start, undefined, *proposal])
        result = check(table, data, start, undefined=undefined, max_rewrites=max_rewrites)
        if result.verdict != "REJECTED":
            return result
    return CountdownResult("UNKNOWN", "no checked countdown within the search limits")
