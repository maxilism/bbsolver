"""Paired binary registers on blank tape (PAIR1).

Check first terminal reads or translated cycles, including the read bounds
of every skipped carry. The independent verifier uses physical positions and
individual digits. Discovery uses packed integers and is loaded on demand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Literal

from . import Machine
from .labels import HALT, state_index, state_label

__all__ = ["PairedResult", "check", "discover"]

MAX_BYTES = 1 << 20
DEFAULT_ACTIONS = 8192
MAX_ACTIONS = 120_000
DEFAULT_WORK = 2_000_000
MAX_WORK = 8_000_000

_MAX_SUPPORT = 131_072
_MAX_RECORDS = 65_536
_MAX_RULES = 64
_MAX_BITS = 4096
_MAX_STRIP = 4096
_MAX_DIGITS = 4096


@dataclass(frozen=True, slots=True)
class PairedResult:
    """Exact observation before the terminal command or at the start of the period."""

    verdict: Literal["MISSING", "EXPLICIT", "NH_DRIFT", "UNKNOWN", "REJECTED"]
    reason: str
    steps: int | None = None
    state: str | None = None
    head: int | None = None
    read: int | None = None
    ones: int | None = None
    nonblank: int | None = None
    period: int | None = None
    shift: int | None = None
    low: int | None = None
    high: int | None = None
    gain: int | None = None
    rules: int | None = None
    batches: int | None = None
    work: int | None = None
    certificate: str | None = field(default=None, repr=False)

    @property
    def slot(self) -> str | None:
        """The live state and digit at this observation."""
        return None if self.state is None else self.state + str(self.read)

    def to_dict(self) -> dict:
        """Report clocks, positions and populations as decimal strings."""
        digest = hashlib.sha256(self.certificate.encode("ascii")).hexdigest() if self.certificate else None
        data = dict(verdict=self.verdict, reason=self.reason, state=self.state, read=self.read,
                    slot=self.slot, rules=self.rules, batches=self.batches, work=self.work, sha256=digest)
        for key in ("steps", "head", "ones", "nonblank", "period", "shift", "low", "high", "gain"):
            value = getattr(self, key)
            data[key] = None if value is None else str(value)
        return data


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _size(n, lo, hi):
    _require(type(n) is int and lo <= n <= hi, "integer outside accepted limits")


def _array(seq, size):
    _require(type(seq) is list and len(seq) == size, "wrong array shape")
    return seq


def _state(machine, name):
    _require(type(name) is str and 1 <= len(name) <= 6, "invalid state label")
    q = state_index(name)
    _require(q < machine.states, "state outside table")
    return q


def _launch(table, start, work):
    _require(type(table) is str and 6 <= len(table) <= 65536 and table.isascii()
             and table[0] in "0123456789-", "expected a compact table within 64 KiB")
    machine = Machine(table)
    _require(machine.to_text(compact=True) == table, "expected a canonical compact table")
    _state(machine, start)
    _size(work, 1, MAX_WORK)
    return machine


def _integer(text):
    _require(len(text) <= 1235, "oversized decimal integer")
    n = int(text)
    _require(n.bit_length() <= _MAX_BITS, "oversized integer")
    return n


def _invalid(_):
    raise ValueError("expected arrays, strings and integers")


def _encode(row):
    return json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"


def _decode(certificate):
    _require(type(certificate) is str and 0 < len(certificate) <= MAX_BYTES
             and certificate.isascii(), "expected an ASCII receipt within 1 MiB")
    data = json.loads(certificate, parse_int=_integer, parse_float=_invalid,
                      parse_constant=_invalid, object_pairs_hook=_invalid)
    return _array(data, 7)


class _Limit(Exception):
    """An execution budget was exhausted. No endpoint is certified."""


@dataclass(frozen=True, slots=True)
class _Side:
    one: int
    spacers: tuple[int, ...]
    zero: int
    stop: int
    round_trip: int


@dataclass(frozen=True, slots=True)
class _Rule:
    state: int
    direction: int
    middle: tuple[int, ...]
    middle_cost: int
    first: _Side
    second: _Side


class _Replay:
    def __init__(self, machine, start, budget):
        self.machine = machine
        self.q = state_index(start)
        self.h = self.t = self.low = self.high = 0
        self.tape = {}
        self.rules = []
        self.used = set()
        self.work = self.records = self.batches = 0
        self.budget = budget

    def charge(self, n=1):
        self.work += n
        if self.work > self.budget:
            raise _Limit("replay work exhausted")

    def digits(self, word, lo, hi):
        _require(type(word) is str and lo <= len(word) <= hi
                 and all(c in "0123456789"[:self.machine.symbols] for c in word), "bad strip")

    def op(self, q, digit):
        self.charge()
        instr = self.machine.table[q][digit]
        _require(instr is not None and instr[2] != HALT, "early terminal read")
        return instr

    def strip(self, word, d, q, reverse=False):
        """Replay to the very first exit. Words are ordered along d."""
        if not word:
            return q, "", 0, not reverse
        a = list(map(int, word))
        j = len(a) - 1 if reverse else 0
        for moves in range(1, _MAX_STRIP + 1):
            a[j], direction, q = self.op(q, a[j])
            j += direction * d
            if j < 0 or j == len(a):
                return q, "".join(map(str, a)), moves, j >= 0
        raise ValueError("strip exceeds format limit")

    def side(self, q, d, xy, z):
        self.digits(xy, 1, 8)
        self.digits(z, 1, 1)
        x, y = xy[0], xy[1:]
        _require(x != z, "ambiguous bit encoding")
        r, after, stop, far = self.strip(z, d, q)
        _require(not far and after == x, "invalid stopping digit")
        u, image, forward, far = self.strip(xy, d, q)
        _require(far and u == q, "invalid outward traversal")
        u, after, backward, far = self.strip(image, d, r, True)
        _require(not far and u == r and after == z + y, "invalid return traversal")
        return r, _Side(int(x), tuple(map(int, y)), int(z), stop, forward + backward)

    def rule(self, row):
        name, d, xy, z, middle, vw, a = _array(row, 7)
        q = _state(self.machine, name)
        _require(type(d) is int and d in (-1, 1), "invalid orientation")
        self.digits(middle, 0, 16)
        r, first = self.side(q, d, xy, z)
        other, image, out, far = self.strip(middle, -d, r)
        _require(far, "failed to connect sides")
        back, second = self.side(other, -d, vw, a)
        end, after, ret, far = self.strip(image, -d, back, True)
        _require(not far and end == q and after == middle, "failed to restore middle")
        return _Rule(q, d, tuple(map(int, middle)), out + ret, first, second)

    def read(self, pos):
        self.low = min(self.low, pos)
        self.high = max(self.high, pos)
        return self.tape.get(pos, 0)

    def write(self, pos, digit):
        if digit:
            if len(self.tape) >= _MAX_SUPPORT and pos not in self.tape:
                raise _Limit("stored nonblank limit reached")
            self.tape[pos] = digit
        else:
            self.tape.pop(pos, None)

    def increment(self, pos, d, side, count):
        # Each operation visits one stopping digit. A carry at this digit
        # crosses all its spacers twice and visits the next digit once.
        self.t += count * side.stop
        for _ in range(_MAX_DIGITS):
            self.charge()
            digit = self.read(pos)
            _require(digit in (side.one, side.zero), "invalid register digit")
            carries, bit = divmod(count + int(digit == side.one), 2)
            self.write(pos, side.one if bit else side.zero)
            if not carries:
                return  # the adjacent exterior is not part of this law
            self.charge(len(side.spacers))
            for a in side.spacers:
                pos += d
                _require(self.read(pos) == a, "invalid carry spacer")
            pos += d
            self.t += carries * side.round_trip
            count = carries
        raise ValueError("no bounded stopping digit")

    def batch(self, index, count):
        _size(index, 0, len(self.rules) - 1)
        _require(type(count) is int and count > 0, "invalid batch size")
        rule = self.rules[index]
        _require(rule.state == self.q, "wrong cut state")
        self.used.add(index)
        self.batches += 1
        d = rule.direction
        self.charge(len(rule.middle))
        for j, a in enumerate(rule.middle, 1):
            _require(self.read(self.h - d*j) == a, "wrong middle word")
        self.t += count * rule.middle_cost
        self.increment(self.h, d, rule.first, count)
        self.increment(self.h - d*(len(rule.middle) + 1), -d, rule.second, count)
        _require(self.t.bit_length() <= _MAX_BITS, "clock exceeds format limit")

    def program(self, program):
        _require(type(program) is list and program, "expected nonempty program")
        self.records += len(program)
        _require(self.records <= _MAX_RECORDS, "too many records")
        for j, row in enumerate(program):
            final = j == len(program) - 1
            _array(row, 1 if final else 3)
            _size(row[0], 0, MAX_WORK)
            for _ in range(row[0]):
                digit, direction, self.q = self.op(self.q, self.read(self.h))
                self.write(self.h, digit)
                self.h += direction
                self.t += 1
            if not final:
                self.batch(row[1], row[2])
        _require(self.t.bit_length() <= _MAX_BITS, "clock exceeds format limit")

    def drift(self, period):
        q, h, t, old = self.q, self.h, self.t, self.tape.copy()
        self.low = self.high = h
        self.program(period)
        shift = self.h - h
        _require(self.q == q and shift and self.t > t, "no live translation")

        # Compare the full half-line needed by the NEXT period, including
        # positions behind the head read only inside a skipped carry.
        def active(p):
            return p >= self.low if shift > 0 else p <= self.high

        before = {p: a for p, a in old.items() if active(p)}
        after = {p-shift: a for p, a in self.tape.items() if active(p-shift)}
        _require(before == after, "changed active half")
        return self.t - t, shift, self.low, self.high, len(self.tape) - len(old)


def _replay(machine, table, start, certificate, max_work):
    kind, text, initial, rules, prefix, period, _ = _decode(certificate)
    _require((kind, text, initial) == ("PAIR1", table, start), "wrong table or start")
    _require(type(rules) is list and len(rules) <= _MAX_RULES, "invalid rule list")
    _require(type(period) is list, "invalid period")
    r = _Replay(machine, start, max_work)
    r.rules = [r.rule(row) for row in rules]
    r.program(prefix)
    t, q, h = r.t, state_label(r.q), r.h
    read = r.tape.get(h, 0)
    ones = sum(a == 1 for a in r.tape.values())
    nonblank = len(r.tape)
    if period:
        extra = r.drift(period)
        verdict = "NH_DRIFT"
        reason = "checked nonhalting translation, observation at period start"
        claim = [verdict, t, q, h, *extra]
    else:
        op = machine.table[r.q][read]
        _require(op is None or op[2] == HALT, "no terminal read")
        extra = ()
        verdict = "MISSING" if op is None else "EXPLICIT"
        reason = "checked first terminal read, before executing the command"
        claim = [verdict, t, q, h, ones, nonblank]
    _require(len(r.used) == len(rules), "unused rule")
    _require(certificate == _encode([kind, table, start, rules, prefix, period, claim]),
             "noncanonical receipt or false endpoint")
    return PairedResult(verdict, reason, t, q, h, read, ones, nonblank, *extra,
                        rules=len(rules), batches=r.batches, work=r.work, certificate=certificate)


def check(
    table: str, certificate: str, *, start: str = "A", max_work: int = DEFAULT_WORK,
) -> PairedResult:
    """Check a canonical PAIR1 receipt from blank without loading the search engine."""
    machine = _launch(table, start, max_work)
    try:
        return _replay(machine, table, start, certificate, max_work)
    except _Limit as e:
        return PairedResult("UNKNOWN", str(e))
    except (ValueError, RecursionError):
        return PairedResult("REJECTED", "invalid PAIR1 receipt or unproved step")


def discover(
    table: str, *, start: str = "A", max_actions: int = DEFAULT_ACTIONS,
    max_work: int = DEFAULT_WORK,
) -> PairedResult:
    """Propose from the supplied table and start. Return only a replayed observation."""
    machine = _launch(table, start, max_work)
    _size(max_actions, 1, MAX_ACTIONS)
    from ._paired_search import propose

    proposal = propose(machine, table, start, max_actions, max_work)
    if proposal is not None:
        try:
            return _replay(machine, table, start, proposal, max_work)
        except _Limit as e:
            return PairedResult("UNKNOWN", str(e))
        except (ValueError, RecursionError):
            pass
    return PairedResult("UNKNOWN", "no checked terminal read or drift within the search limits")
