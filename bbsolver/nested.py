"""Finite blank runs with checked word repetitions (NEST1 and NESTP1).

Discovery proposes a program only. The verifier uses literal strips, two stacks
of digit strings and exact integer sums. See "Nested repeats and live
checkpoints" in docs/block-traces.md for the induction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Literal

from . import Machine
from .labels import HALT, SLOT, state_index, state_label

__all__ = ["NestedResult", "PrefixResult", "check", "discover", "check_prefix", "discover_prefix"]

MAX_BYTES = 1 << 20
DEFAULT_ACTIONS = 100_000
MAX_ACTIONS = 1_000_000
MAX_STEPS = 2_000_000
_MAX_RECORDS = 65536
_MAX_LENGTH = 1 << 45
_MAX_CLOCK = 1 << 120
_MAX_RUNS = 131072


@dataclass(frozen=True, slots=True)
class NestedResult:
    """Only HALT and UNDEFINED carry a replayed receipt and endpoint."""

    verdict: Literal["HALT", "UNDEFINED", "UNKNOWN", "REJECTED"]
    reason: str
    kind: Literal["explicit", "normalized", "undefined"] | None = None
    slot: str | None = None
    steps: int | None = None
    ones: int | None = None
    nonblank: int | None = None
    head: int | None = None
    width: int | None = None
    actions: int | None = None
    probes: int | None = None
    nested: int | None = None
    certificate: str | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        """Report potentially large values as decimal strings."""
        data = dict(verdict=self.verdict, reason=self.reason, kind=self.kind, slot=self.slot,
                    width=self.width, actions=self.actions, probes=self.probes, nested=self.nested,
                    sha256=hashlib.sha256(self.certificate.encode("ascii")).hexdigest()
                    if self.certificate else None)
        for name in ("steps", "ones", "nonblank", "head"):
            value = getattr(self, name)
            data[name] = str(value) if value is not None else None
        return data


@dataclass(frozen=True, slots=True)
class PrefixResult:
    """A live word boundary. The instruction currently under the head has not run."""

    verdict: Literal["PREFIX", "UNKNOWN", "REJECTED"]
    reason: str
    steps: int | None = None
    state: str | None = None
    head: int | None = None
    ones: int | None = None
    nonblank: int | None = None
    origin: int | None = None
    runs: tuple[tuple[str, int], ...] | None = field(default=None, repr=False)
    read: int | None = None
    next_kind: Literal["live", "explicit", "undefined"] | None = None
    width: int | None = None
    actions: int | None = None
    probes: int | None = None
    nested: int | None = None
    certificate: str | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        """Keep every run in physical order, using decimal strings for counts."""
        data = dict(verdict=self.verdict, reason=self.reason, state=self.state,
                    read=self.read, next_kind=self.next_kind, width=self.width,
                    actions=self.actions, probes=self.probes, nested=self.nested,
                    runs=None if self.runs is None else [[w, str(n)] for w, n in self.runs],
                    sha256=hashlib.sha256(self.certificate.encode("ascii")).hexdigest()
                    if self.certificate else None)
        for name in ("steps", "ones", "nonblank", "head", "origin"):
            value = getattr(self, name)
            data[name] = str(value) if value is not None else None
        return data


class _Limit(Exception):
    """A caller budget or strip work bound ran out."""


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(x, lo, hi):
    _require(type(x) is int and lo <= x <= hi, "integer outside accepted limits")


def _array(x, lo, hi):
    _require(type(x) is list and lo <= len(x) <= hi, "wrong array shape")


def _validate(table, start, undefined, max_actions, max_steps):
    _require(type(table) is str and 6 <= len(table) <= 65536 and table.isascii()
             and table[0] in "0123456789-", "supply one compact table within 64 KiB")
    machine = Machine.from_text(table)
    _require(machine.to_text(compact=True) == table, "expected compact table with 2..10 symbols")
    _require(type(start) is str and len(start) <= 6 and state_index(start) < machine.states,
             "expected a live start label")
    _require(type(undefined) is str and undefined in ("stop", "1RZ"), "unknown undefined policy")
    _number(max_actions, 1, MAX_ACTIONS)
    _number(max_steps, 1, MAX_STEPS)
    return machine


def _encode(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"


def _parse(data):
    def number(s):
        _require(len(s) <= 40, "oversized integer")
        return int(s)

    def invalid(_):
        raise ValueError("unsupported JSON type")

    _require(type(data) is str and len(data) <= MAX_BYTES and data.isascii(), "bad receipt size")
    row = json.loads(data, parse_int=number, parse_float=invalid, parse_constant=invalid,
                     object_pairs_hook=invalid)
    _array(row, 7, 7)
    _require(_encode(row) == data, "expected a canonical JSON line")
    return row


def _decode(data):
    row = _parse(data)
    _array(row[5], 6, 6)
    kind, slot, steps, ones, nonblank, head = row[5]
    _require(kind in ("explicit", "normalized", "undefined"), "bad terminal kind")
    _require(type(slot) is str and len(slot) <= 7 and SLOT.fullmatch(slot)
             and slot[-1] != "*", "bad terminal slot")
    _number(steps, 0, _MAX_CLOCK - 1)
    _number(nonblank, 0, steps)
    _number(ones, 0, nonblank)
    _number(head, -steps, steps)
    return row


def _prefix_fields(fields, machine, width):
    """Reject impossible endpoint fields before spending any replay budget."""
    _array(fields, 7, 7)
    steps, q, head, ones, nonblank, origin, runs = fields
    _number(steps, 1, _MAX_CLOCK - 1)
    _require(type(q) is str and len(q) <= 6 and state_index(q) < machine.states, "bad state")
    _number(head, -steps, steps)
    _number(nonblank, 0, steps)
    _number(ones, 0, nonblank)
    _number(origin, -steps - width + 1, steps)
    _require(origin % width == 0, "unaligned tape")
    _array(runs, 0, 2 * _MAX_RUNS)
    previous = None
    right = origin
    digits = "0123456789"[:machine.symbols]
    for run in runs:
        _array(run, 2, 2)
        word, count = run
        _require(type(word) is str and len(word) == width and word != previous
                 and all(s in digits for s in word), "bad word")
        # A run in the display may join the top runs of both stacks.
        _number(count, 1, 2 * _MAX_LENGTH)
        previous = word
        right += count * width
    _require(right <= steps + width, "unreachable extent")
    if runs:
        _require("0" * width not in (runs[0][0], runs[-1][0]), "exterior blank word")
    else:
        _require(origin == 0, "noncanonical empty tape")


def _program(program):
    """Validate the entire grammar, even records beyond the execution budget."""
    _array(program, 1, _MAX_RECORDS)
    records = len(program)
    for op in program:
        _array(op, 1, 3)
        if len(op) == 1:
            _number(op[0], 1, MAX_ACTIONS)
        elif len(op) == 2:
            _number(op[0], 1, 4096)
            _number(op[1], 2, _MAX_LENGTH)
        else:
            tag, copies, body = op
            _require(tag == "N", "bad repeat tag")
            _number(copies, 3, _MAX_LENGTH)
            _array(body, 1, 256)
            records += 3 * len(body)
            _require(records <= _MAX_RECORDS, "too many record visits")
            has_inner = False
            for term in body:
                _array(term, 1, 3)
                _number(term[0], 1, 4096)
                if len(term) != 1:
                    _require(len(term) == 3, "expected an inner repeat or plain actions")
                    _, count, slope = term
                    _number(count, 1, _MAX_LENGTH)
                    _number(slope, -_MAX_LENGTH, _MAX_LENGTH)
                    _number(count + (copies - 1) * slope, 1, _MAX_LENGTH)
                    has_inner = True
            _require(has_inner, "missing inner repeat")


@dataclass
class _Tape:
    q: int
    d: int
    stacks: dict[int, list[tuple[str, int]]]
    t: int = 0
    x: int = 0  # left boundary of current word until stop, then physical head
    stop: tuple[str, str] | None = None

    def clone(self):
        return _Tape(self.q, self.d, {d: stack.copy() for d, stack in self.stacks.items()},
                     self.t, self.x, self.stop)

    def layout(self):
        _require(self.stop is None, "termination inside recurrence")
        _require(len(self.stacks[-1]) + len(self.stacks[1]) <= 64, "repeat layout too large")
        return self.q, self.d, tuple(w for w, _ in self.stacks[-1]), tuple(w for w, _ in self.stacks[1])

    def lengths(self):
        return tuple(c for d in (-1, 1) for _, c in self.stacks[d])

    def delta(self, end):
        _require(self.layout() == end.layout(), "changed state, direction or word sequence")
        return tuple(b - a for a, b in zip(self.lengths(), end.lengths()))

    def shifted(self, changes, copies):
        """Shift run lengths only. Every sampled cost starts at the same t and x."""
        result = self.clone()
        i = 0
        for d in (-1, 1):
            stack = result.stacks[d]
            for k, (word, old) in enumerate(stack):
                new = old + copies * changes[i]
                _number(new, 1, _MAX_LENGTH)
                stack[k] = word, new
                i += 1
        return result

    def totals(self):
        ones = nonblank = 0
        for stack in self.stacks.values():
            for word, n in stack:
                ones += n * word.count("1")
                nonblank += n * (len(word) - word.count("0"))
        return ones, nonblank

    def boundary(self, width):
        """Coalesce the two stacks around the cut without expanding any run."""
        _require(self.stop is None and self.t > 0, "expected a positive live prefix")
        left = self.stacks[-1]
        cut = self.x + (width if self.d < 0 else 0)
        head = cut - 1 if self.d < 0 else cut
        origin = cut - width * sum(n for _, n in left)
        runs = []
        for side in (left, reversed(self.stacks[1])):
            for word, n in side:
                if runs and runs[-1][0] == word:
                    runs[-1][1] += n
                else:
                    runs.append([word, n])
        # When the opposite stack is empty, blank words next to the cut
        # belong to the infinite exterior. Preserve them in the actual stacks.
        blank = "0" * width
        if runs and runs[0][0] == blank:
            origin += width * runs.pop(0)[1]
        if runs and runs[-1][0] == blank:
            runs.pop()
        return [self.t, state_label(self.q), head, *self.totals(), origin if runs else 0, runs]


class _Replay:
    def __init__(self, machine, undefined, width, max_actions, max_steps):
        _number(width, 1, 64 // (machine.symbols - 1).bit_length())
        self.table = machine.table
        self.undefined = undefined
        self.width = width
        self.blank = "0" * width
        self.max_actions = max_actions
        self.max_steps = max_steps
        self.actions = self.probes = self.nested = 0
        self.cache = {}

    def _cross(self, q, d, word):
        """First exit or precise first terminal read on one fully known word."""
        tape = list(word)
        pos = 0 if d == 1 else self.width - 1
        for t in range(200_000):
            if self.probes >= self.max_steps:
                raise _Limit("literal probe budget exhausted")
            self.probes += 1
            read = tape[pos]
            rule = self.table[q][int(read)]
            if rule is None and self.undefined == "stop":
                return q, d, "".join(tape), t, ("undefined", state_label(q) + read, pos)
            write, step, target = rule if rule is not None else (1, 1, HALT)
            tape[pos] = str(write)
            pos += step
            if target == HALT:
                kind = "explicit" if rule is not None else "normalized"
                return q, d, "".join(tape), t + 1, (kind, state_label(q) + read, pos)
            q = target
            if pos < 0 or pos == self.width:
                return q, step, "".join(tape), t + 1, None
        raise _Limit("strip crossed literal probe limit")

    def advance(self, a, actions, trace=False):
        branches = bytearray()
        for _ in range(actions):
            _require(a.stop is None, "earlier stop")
            if self.actions >= self.max_actions:
                raise _Limit("action budget exhausted")
            self.actions += 1
            source = a.stacks[a.d]
            word, n = source[-1] if source else (self.blank, 1)
            key = a.q, a.d, word
            if key not in self.cache:
                if len(self.cache) >= 32768:
                    self.cache.clear()
                self.cache[key] = self._cross(*key)
            q, d, image, steps, stop = self.cache[key]
            bulk = stop is None and (q, d) == (a.q, a.d)
            _require(source or not bulk, "infinite blank sweep")
            if trace:
                # Given the initial layout these fix the entire path, including
                # whether the outgoing word merges, pushes or disappears.
                branches.append(0 if not source else 1 if bulk else 2 if n == 1 else 3)
            consumed = n if bulk else 1
            if source:
                if consumed == n:
                    source.pop()
                else:
                    source[-1] = word, n - consumed
            dest = a.stacks[a.d if stop else -d]
            if dest and dest[-1][0] == image:
                merged = dest[-1][1] + consumed
                _number(merged, 1, _MAX_LENGTH)
                dest[-1] = image, merged
            elif dest or image != self.blank:
                _require(len(dest) < _MAX_RUNS, "stack limit")
                dest.append((image, consumed))
            a.t += consumed * steps
            _require(a.t < _MAX_CLOCK, "clock limit")
            if stop:
                kind, slot, pos = stop
                a.stop = kind, slot
                a.x += pos
            else:
                a.q, a.d = q, d
                a.x += d * self.width * consumed
        return bytes(branches)

    def flat(self, a, span, count):
        a.layout()
        first = a.clone()
        trace = self.advance(first, span, True)
        delta = a.delta(first)
        # At count one the two corners coincide. Still execute the iteration
        # and include its trace and delta in the outer comparison.
        last = a.shifted(delta, count - 1)
        end = last.clone()
        _require(trace == self.advance(end, span, True), "changed inner guards")
        _require(last.delta(end) == delta, "changed inner displacement")
        for attr in ("t", "x"):
            base = getattr(a, attr)
            twice = (getattr(first, attr) + getattr(end, attr) - 2 * base) * count
            _require(twice % 2 == 0, "nonintegral affine sum")
            setattr(end, attr, base + twice // 2)
        _require(end.t < _MAX_CLOCK, "clock limit")
        return end, (trace, delta)

    def body(self, a, program, i):
        end = a.clone()
        profile = []
        for op in program:
            if len(op) == 1:
                profile.append(self.advance(end, op[0], True))
            else:
                span, initial, stride = op
                end, record = self.flat(end, span, initial + i * stride)
                profile.append(record)
        return end, profile

    def outer(self, a, count, program):
        a.layout()
        self.nested += 1
        first, profile = self.body(a, program, 0)
        delta = a.delta(first)
        costs = [(first.t - a.t, first.x - a.x)]
        for i in (1, count - 1):
            sample = a.shifted(delta, i)
            end, checks = self.body(sample, program, i)
            _require(profile == checks, "changed guards or inner displacement")
            _require(sample.delta(end) == delta, "changed outer displacement")
            costs.append((end.t - a.t, end.x - a.x))
        out = a.shifted(delta, count)
        # Summing an affine cost over an affine number of inner copies
        # gives degree <= 2. Sum in the finite-difference basis.
        for attr, (v0, v1, vlast) in zip(("t", "x"), zip(*costs)):
            slope = v1 - v0
            rest = count * (vlast - v0 - (count - 1) * slope)
            _require(rest % 3 == 0, "nonintegral quadratic sum")
            total = count * v0 + count * (count - 1) // 2 * slope + rest // 3
            setattr(out, attr, getattr(a, attr) + total)
        _require(out.t < _MAX_CLOCK, "clock limit")
        return out

    def apply(self, a, op):
        if len(op) == 1:
            self.advance(a, op[0])
            return a
        if len(op) == 2:
            return self.flat(a, *op)[0]
        return self.outer(a, op[1], op[2])

    def run(self, start, program):
        _program(program)
        a = _Tape(state_index(start), 1, {-1: [], 1: []})
        for op in program:
            a = self.apply(a, op)
        _require(a.stop is not None, "missing terminal read")
        return [*a.stop, a.t, *a.totals(), a.x]


def _replay(machine, table, start, undefined, width, program, max_actions, max_steps,
            certificate=None):
    replay = _Replay(machine, undefined, width, max_actions, max_steps)
    outcome = replay.run(start, program)
    line = _encode(["NEST1", table, start, undefined, width, outcome, program])
    _require(len(line) <= MAX_BYTES, "receipt too large")
    _require(certificate is None or certificate == line, "false endpoint")
    verdict = "UNDEFINED" if outcome[0] == "undefined" else "HALT"
    return NestedResult(verdict, "checked first terminal read", *outcome, width,
                        replay.actions, replay.probes, replay.nested, line)


def check(
    table: str, certificate: str, *, start: str = "A", undefined: str = "stop",
    max_actions: int = DEFAULT_ACTIONS, max_steps: int = MAX_STEPS,
) -> NestedResult:
    """Replay a canonical NEST1 program from blank without importing discovery."""
    machine = _validate(table, start, undefined, max_actions, max_steps)
    try:
        tag, source, initial, policy, width, _, program = _decode(certificate)
        _require((tag, source, initial, policy) == ("NEST1", table, start, undefined), "wrong run")
        return _replay(machine, table, start, undefined, width, program, max_actions, max_steps,
                       certificate)
    except _Limit as exc:
        return NestedResult("UNKNOWN", str(exc))
    except (ValueError, RecursionError):
        return NestedResult("REJECTED", "invalid NEST1 receipt or recurrence")


def discover(
    table: str, *, start: str = "A", undefined: str = "stop", width: int = 1,
    max_actions: int = DEFAULT_ACTIONS, max_steps: int = MAX_STEPS,
) -> NestedResult:
    """Try a bounded word program. Return only independently replayed observations."""
    machine = _validate(table, start, undefined, max_actions, max_steps)
    _number(width, 1, 64 // (machine.symbols - 1).bit_length())
    from ._nested_search import propose

    program = propose(table, start, width, max_actions, max_steps)
    if program is not None:
        try:
            return _replay(machine, table, start, undefined, width, program, max_actions, max_steps)
        except _Limit as exc:
            return NestedResult("UNKNOWN", str(exc))
        except (ValueError, RecursionError):
            pass
    return NestedResult("UNKNOWN", "no checked terminal read within the search limits")


def _live(machine, table, start, undefined, width, program, max_actions, max_steps,
          certificate=None, expected=None):
    """During discovery only, retain whole records preceding a failed shortcut."""
    replay = _Replay(machine, undefined, width, max_actions, max_steps)
    if certificate is not None:
        _prefix_fields(expected, machine, width)
    _program(program)
    a = _Tape(state_index(start), 1, {-1: [], 1: []})
    accepted = 0
    for op in program:
        try:
            trial = a
            if certificate is None and len(op) == 1:
                # Plain records mutate their input. Discovery coalesces them,
                # so they start at blank or a repeat cut with <=64 runs.
                a.layout()
                trial = a.clone()
            end = replay.apply(trial, op)
            _require(end.stop is None, "terminal read in prefix")
        except (ValueError, _Limit):
            if certificate is not None:
                raise
            break
        a = end
        accepted += 1
        work = replay.actions, replay.probes, replay.nested
    if not accepted:
        raise _Limit("no complete live record")
    endpoint = a.boundary(width)
    if certificate is None:
        _prefix_fields(endpoint, machine, width)
    line = _encode(["NESTP1", table, start, undefined, width, endpoint, program[:accepted]])
    _require(len(line) <= MAX_BYTES, "receipt too large")
    _require(certificate is None or certificate == line, "false checkpoint")
    source = a.stacks[a.d]
    read = int(source[-1][0][0 if a.d > 0 else -1]) if source else 0
    command = machine.table[a.q][read]
    kind = "undefined" if command is None else "explicit" if command[2] == HALT else "live"
    runs = tuple((word, count) for word, count in endpoint[-1])
    return PrefixResult("PREFIX", "checked live checkpoint", *endpoint[:-1], runs, read, kind,
                        width, *work, line)


def check_prefix(
    table: str, certificate: str, *, start: str = "A", undefined: str = "stop",
    max_actions: int = DEFAULT_ACTIONS, max_steps: int = MAX_STEPS,
) -> PrefixResult:
    """Require every NESTP1 record to be live and match the entire absolute tape."""
    machine = _validate(table, start, undefined, max_actions, max_steps)
    try:
        tag, source, initial, policy, width, expected, program = _parse(certificate)
        _require((tag, source, initial, policy) == ("NESTP1", table, start, undefined), "wrong run")
        return _live(machine, table, start, undefined, width, program, max_actions, max_steps,
                     certificate, expected)
    except _Limit as exc:
        return PrefixResult("UNKNOWN", str(exc))
    except (ValueError, RecursionError):
        return PrefixResult("REJECTED", "invalid NESTP1 receipt or live prefix")


def discover_prefix(
    table: str, *, start: str = "A", undefined: str = "stop", width: int = 1,
    max_actions: int = DEFAULT_ACTIONS, max_steps: int = MAX_STEPS,
) -> PrefixResult:
    """Try to certify a nonempty live prefix at a complete word boundary."""
    machine = _validate(table, start, undefined, max_actions, max_steps)
    _number(width, 1, 64 // (machine.symbols - 1).bit_length())
    from ._nested_search import propose_prefix

    program = propose_prefix(table, start, width, max_actions, max_steps)
    if program:
        try:
            return _live(machine, table, start, undefined, width, program, max_actions, max_steps)
        except (_Limit, ValueError, RecursionError):
            pass
    return PrefixResult("UNKNOWN", "no checked live checkpoint within the search limits")
