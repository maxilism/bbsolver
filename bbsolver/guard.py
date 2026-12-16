"""Replay a time-shifted test on every tape over the table's alphabet.

No discovery code is imported here. A guard equivalence says nothing about
whether either event occurs on blank, or whether this machine halts.
"""

from __future__ import annotations

import re

from .labels import HALT, STATE_PATTERN, state_index
from .machine import parse_table

KIND = "bbsolver.guard.v1"
MAX_DELAY = 24
MAX_RADIUS = 5
MAX_OFFSET = 24
MAX_STEPS = 1_000_000
DEFAULT_NODES = 100_000
# At most 1,170 states. The table, hexadecimal bitmap (50,000 digits
# plus row rounding) and JSON fields together fit the 64 KiB CLI limit.
MAX_TABLE_CHARS = 8192
MAX_WINDOWS = 200_000
_LABEL_LEN = 6  # The largest possible state label under the table cap is [1169].
_PATTERN = re.compile(fr"({STATE_PATTERN}):([0-9?]*)\[([0-9])\]([0-9?]*)")


class GuardLimit(Exception):
    """Predecessor budget exhausted. No equivalence was established."""


def _integer(n, lo, hi, name):
    if type(n) is not int or not lo <= n <= hi:
        raise ValueError(f"{name} must be an integer in {lo}..{hi}")
    return n


def _state(label, table):
    if type(label) is not str or len(label) > _LABEL_LEN:
        raise ValueError("expected a canonical live state")
    q = state_index(label)
    if q >= len(table):
        raise ValueError(f"state {label} outside table")
    return q


def _pattern(text, table):
    """Read left to right. Position zero is the bracketed symbol."""
    match = (type(text) is str and len(text) <= _LABEL_LEN + 4 + 2*MAX_OFFSET
             and _PATTERN.fullmatch(text))
    if not match:
        raise ValueError("expected a pattern like B:0111[0]00 or D:0[1]?1")
    label, left, scanned, right = match.groups()
    if max(len(left), len(right)) > MAX_OFFSET:
        raise ValueError(f"patterns extend at most {MAX_OFFSET} cells per side")
    cells = {i - len(left): int(c) for i, c in enumerate(left + scanned + right) if c != "?"}
    if max(cells.values()) >= len(table[0]):
        raise ValueError("pattern symbol outside table alphabet")
    return _state(label, table), cells


def _inputs(code, start, target):
    if (type(code) is not str or len(code) > MAX_TABLE_CHARS or not code.isascii()
            or code.lstrip().startswith("[") or re.search(r"\[[0-9]{5}", code)):
        raise ValueError(f"expected a compact table of up to {MAX_TABLE_CHARS} ASCII characters")
    table = parse_table(code)
    return table, _state(start, table), _pattern(target, table)


def _default_radius(table, default, limit):
    """Choose only for discovery. A saved radius must always be explicit."""
    while default > 0 and len(table) * len(table[0])**(2*default+1) > limit:
        default -= 1
    return default


def _window_count(table, radius, *, lo=0, hi=MAX_RADIUS, limit=MAX_WINDOWS):
    _integer(radius, lo, hi, "radius")
    count = len(table[0])**(2*radius+1)
    if len(table) * count > limit:
        raise ValueError(f"radius too large: n*m^(2r+1) must be at most {limit}")
    return count


def _invariant(table, start, radius, rows):
    """Decode window sets and independently check initiation and closure.

    Word j is present iff bit j of the row is set. Index j uses the
    leftmost cell as its most significant base-m digit.
    """
    count = _window_count(table, radius)
    symbols = len(table[0])
    if (type(rows) is not list or len(rows) != len(table) or
            any(type(row) is not str or not 1 <= len(row) <= (count + 3) // 4
                or not re.fullmatch("[0-9a-f]+", row) for row in rows)):
        raise ValueError("expected one hexadecimal window set per state")
    masks = [int(row, 16) for row in rows]
    if any(m >> count for m in masks) or masks[start] != (1 << count) - 1:
        raise ValueError("invariant must include all initial windows and no out-of-range bits")
    # Byte lookup avoids shifting an entire large bitmap for every edge.
    bits = [mask.to_bytes((count+7)//8, "little") for mask in masks]
    for q, row in enumerate(bits):
        for i in range(count):
            if not row[i//8] & (1 << (i % 8)):
                continue
            # Replay on literal digits, independent of the searcher's shifts.
            word = [0] * (2*radius+1)
            j = i
            for k in range(2*radius, -1, -1):
                j, word[k] = divmod(j, symbols)
            op = table[q][word[radius]]
            if op is None or op[2] == HALT:
                continue
            write, move, dest = op
            word[radius] = write
            for incoming in range(symbols):
                after = word[1:] + [incoming] if move == 1 else [incoming] + word[:-1]
                j = 0
                for digit in after:
                    j = j*symbols + digit
                if not bits[dest][j//8] & (1 << (j % 8)):
                    raise ValueError("window invariant is not closed under every move")
    return masks


class _Replay:
    def __init__(self, table, start, target, radius, rows, max_nodes):
        self.table, self.start, self.target = table, start, target
        self.left = _integer(max_nodes, 1, 10_000_000, "max_nodes")
        self.masks = _invariant(table, start, radius, rows)
        symbols = len(table[0])
        # At offset k each digit occupies runs of stride consecutive
        # bits, repeating every m*stride. Build that periodic bitmap once.
        self.allowed = {}
        for k in range(-radius, radius+1):
            stride = symbols**(radius-k)
            repeats = self.masks[start] // ((1 << (symbols*stride)) - 1)
            zeros = ((1 << stride) - 1) * repeats
            self.allowed[k] = tuple(zeros << (digit*stride) for digit in range(symbols))
        self.incoming = [[] for _ in table]
        for q, row in enumerate(table):
            for digit, op in enumerate(row):
                if op is not None and op[2] != HALT:
                    self.incoming[op[2]].append((q, digit, op[0], op[1]))

    def _forward(self, event, delay):
        # Outside the target, every unwritten cell is unknown. A path
        # requiring an unknown read does not justify taking either arm.
        q, known = self.target
        tape = known.copy()
        head = 0
        for _ in range(delay):
            if head not in tape:
                return False
            op = self.table[q][tape[head]]
            if op is None or op[2] == HALT:
                return False
            write, move, q = op
            tape[head] = write
            head += move
        return q == event[0] and all(tape.get(head+k) == v for k, v in event[1].items())

    def _predecessors(self, q, cells):
        # A large table can have a high in-degree. Generate siblings lazily
        # so only one condition per depth is resident.
        # Reverse order preserves the original stack traversal and node counts.
        for p, read, write, move in reversed(self.incoming[q]):
            if cells.get(-move, write) != write:
                continue
            before = {k+move: v for k, v in cells.items() if k != -move}
            before[0] = read
            yield p, before

    def _backward(self, event, delay):
        # Enumerate exact predecessor conditions. Only discard one if
        # disjoint from the independently checked inductive invariant.
        target_q, target = self.target
        stack = [iter((event,))]
        while stack:
            try:
                q, cells = next(stack[-1])
            except StopIteration:
                stack.pop()
                continue
            if not self.left:
                raise GuardLimit("predecessor budget exhausted")
            self.left -= 1
            depth = len(stack)-1
            possible = self.masks[q]
            for k, digit in cells.items():
                if k in self.allowed:
                    possible &= self.allowed[k][digit]
            if not possible:
                continue
            if depth == delay:
                if q != target_q:
                    return False
                for k, digit in target.items():
                    if k in cells:
                        if cells[k] != digit:
                            return False
                    elif k not in self.allowed or possible & ~self.allowed[k][digit]:
                        return False
                continue
            if q == self.start:
                # Arbitrary initial tape realizes these cells. Too early.
                return False
            stack.append(self._predecessors(q, cells))
        return True

    def proves(self, event, delay):
        return self._forward(event, delay) and self._backward(event, delay)


def _collisions(table, start, event, steps):
    """First blank counterexample for dropping each non-scanned test cell."""
    _integer(steps, 0, MAX_STEPS, "blank_steps")
    required, cells = event
    q, head, marks = start, 0, {}
    found = {}
    for t in range(steps+1):
        read = marks.get(head, 0)
        if q == required and read == cells[0]:
            missing = [k for k, b in cells.items() if marks.get(head+k, 0) != b]
            if len(missing) == 1:
                found.setdefault(missing[0], t)
                if len(found) == len(cells)-1:
                    break
        op = table[q][read]
        if op is None or op[2] == HALT or t == steps or len(cells) == 1:
            break
        write, move, q = op
        if write:
            marks[head] = write
        else:
            marks.pop(head, None)
        head += move
    return [[k, found[k]] for k in sorted(found)]


def check(code, start, target, receipt, *, max_nodes=DEFAULT_NODES):
    """Check a receipt against a literal problem and return its exact claim.

    Raises ValueError on invalid evidence or GuardLimit on exhausted work.
    Z has no live observation. A missing instruction is observed once and
    has no successor. Both tests are absent after the last observation.
    """
    table, initial, source = _inputs(code, start, target)
    fields = {"kind", "table", "start", "target", "event", "delay", "radius",
              "windows", "blank_steps", "collisions"}
    if type(receipt) is not dict or set(receipt) != fields or receipt["kind"] != KIND:
        raise ValueError("expected a guard v1 receipt")
    if (receipt["table"], receipt["start"], receipt["target"]) != (code, start, target):
        raise ValueError("table, start or target mismatch")
    event = _pattern(receipt["event"], table)
    delay = _integer(receipt["delay"], 1, MAX_DELAY, "delay")
    steps = _integer(receipt["blank_steps"], 0, MAX_STEPS, "blank_steps")
    witnesses = receipt["collisions"]
    if (type(witnesses) is not list or len(witnesses) >= len(event[1]) or
            any(type(pair) is not list or len(pair) != 2 or any(type(x) is not int for x in pair)
                for pair in witnesses)):
        raise ValueError("incorrect dropped-cell collisions")
    replay = _Replay(table, initial, source, receipt["radius"], receipt["windows"], max_nodes)
    if not replay.proves(event, delay):
        raise ValueError("forward implication, converse or early exclusion failed")
    if witnesses != _collisions(table, initial, event, steps):
        raise ValueError("incorrect dropped-cell collisions")
    return dict(status="GUARD_EQUIVALENT", table=code, start=start, target=target,
                event=receipt["event"], delay=delay, blank_steps=receipt["blank_steps"],
                collisions=witnesses)
