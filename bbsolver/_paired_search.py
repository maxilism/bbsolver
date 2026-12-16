"""Untrusted proposals for PAIR1. Two packed tape halves and population sums."""

from collections import OrderedDict
from dataclasses import dataclass
from itertools import product

from .labels import HALT, state_index, state_label
from .paired import MAX_BYTES, _MAX_RECORDS, _MAX_RULES, _MAX_SUPPORT, _encode

_WIDTH = 5
_MIDDLE = 8
_DIGITS = 512
_MARGIN = 128
_BLOCK = 64


class _Miss(Exception):
    pass


@dataclass(frozen=True, slots=True)
class _Side:
    one: int
    zero: int
    width: int
    spacers: int
    reverse: int
    cost: int


@dataclass(frozen=True, slots=True)
class _Pair:
    q: int
    d: int
    middle: int
    length: int
    first: _Side
    second: _Side
    base: int


def _guards(symbols, size):
    if not size:
        yield ()
        return
    for s in range(symbols):
        yield (s,) * size
    if size > 1 and symbols ** size <= 32:
        for word in product(range(symbols), repeat=size):
            if len(set(word)) > 1:
                yield word


def _program(steps):
    gap = 0
    out = []
    for step in steps:
        if step is None:
            gap += 1
        else:
            out.append([gap, *step])
            gap = 0
    out.append([gap])
    return out


class _Search:
    def __init__(self, machine, table, start, budget):
        self.table = table
        self.start = start
        self.ops = machine.table
        self.symbols = machine.symbols
        self.bits = (self.symbols - 1).bit_length()
        self.mask = (1 << self.bits) - 1
        self.budget = budget
        self.q = state_index(start)
        self.t = self.h = self.ones = self.nonblank = 0
        # The nearest digit has the least significant bits. Right includes the head.
        self.left = self.right = 0
        self.rules = {}
        self.sides = {}
        self.pairs = {}
        self.generated = self.batches = 0
        self.steps = []
        self.seen = OrderedDict()
        self.bounds = []
        self.blocks = []
        self.starts = []

    def spend(self, n=1):
        self.budget -= n
        if self.budget < 0:
            raise _Miss

    def strip(self, q, value, size, d, reverse=False):
        """Cross packed input in the requested direction or abandon this guess."""
        cell = size - 1 if reverse else 0
        t = 0
        while 0 <= cell < size:
            if t == 192:
                return None
            self.spend()
            bit = self.bits * cell
            prev = (value >> bit) & self.mask
            op = self.ops[q][prev]
            if op is None or op[2] == HALT:
                return None
            out, step, q = op
            value ^= (out ^ prev) << bit
            t += 1
            cell += step * d
        if (cell < 0) == reverse:
            return q, value, t
        return None

    def side_options(self, q, d):
        key = q, d
        if key in self.sides:
            return self.sides[key]
        found = []
        for z, op in enumerate(self.ops[q]):
            if op is None or op[1] != -d or op[2] == HALT:
                continue
            x, _, back = op
            go = self.ops[q][x]
            if x == z or go is None or go[1] != d or go[2] == HALT:
                continue
            for width in range(1, _WIDTH + 1):
                for y in _guards(self.symbols, width - 1):
                    spacers = sum(v << (self.bits*j) for j, v in enumerate(y))
                    xy = x | (spacers << self.bits)
                    first = self.strip(q, xy, width, d)
                    if not first or first[0] != q:
                        continue
                    ret = self.strip(back, first[1], width, d, True)
                    if ret and ret[:2] == (back, z | (spacers << self.bits)):
                        found.append(_Side(x, z, width, spacers, back, first[2] + ret[2]))
        self.sides[key] = found
        return found

    def compatible(self, d, low):
        """Find a connecting word among the observed prefixes on the far side."""
        key = self.q, d, low
        if key in self.pairs:
            return self.pairs[key]
        if len(self.pairs) >= 32768:
            raise _Miss
        found = []
        for first in self.side_options(self.q, d):
            for size in range(_MIDDLE + 1):
                middle = low & ((1 << (size*self.bits)) - 1)
                conn = self.strip(first.reverse, middle, size, -d)
                if not conn:
                    continue
                for second in self.side_options(conn[0], -d):
                    self.spend()
                    back = self.strip(second.reverse, conn[1], size, -d, True)
                    if back and back[:2] == (self.q, middle):
                        self.generated += 1
                        if self.generated > 65536:
                            raise _Miss
                        base = 2 + conn[2] + back[2]  # two one-step stops
                        found.append(_Pair(self.q, d, middle, size, first, second, base))
        self.pairs[key] = found
        return found

    def capacity(self, tape, side):
        """No overflow past a malformed digit. A bad spacer permits a final stop."""
        stride = side.width * self.bits
        mask = (1 << stride) - 1
        value = 0
        for k in range(_DIGITS):
            self.spend()
            if not tape and not side.spacers:
                if side.zero == 0:
                    k = _DIGITS  # blank padding represents logical zeros
                    break
                if side.one == 0:
                    break  # carrying into an unbounded run of logical ones is unsafe
            digit = tape & self.mask
            if digit not in (side.one, side.zero):
                break
            if digit == side.one:
                value |= 1 << k
            if (tape & mask) >> self.bits != side.spacers:
                k += 1
                break
            tape >>= stride
        else:
            k = _DIGITS
        return value, (1 << k) - 1 - value

    def update(self, tape, side, value, n):
        new = value + n
        change = value ^ new
        delta = new.bit_count() - value.bit_count()
        self.ones += delta * (int(side.one == 1) - int(side.zero == 1))
        self.nonblank += delta * (int(side.one != 0) - int(side.zero != 0))
        self.t += side.cost * (n - delta)
        # The most distant changed digit stopped a single carry.
        last = (change.bit_length() - 1) * side.width
        self.spend(last + 1)
        while change:
            i = (change & -change).bit_length() - 1
            tape ^= (side.one ^ side.zero) << (i * side.width * self.bits)
            change &= change - 1
        return tape, last

    def batch(self):
        best = 1
        pick = None
        for d in (1, -1):
            if not self.side_options(self.q, d):
                continue
            a, b = self.right, self.left
            if d < 0:
                a, b = (b << self.bits) | (a & self.mask), a >> self.bits
            for pair in self.compatible(d, b & ((1 << (self.bits*_MIDDLE)) - 1)):
                first, stop = self.capacity(a, pair.first)
                if stop <= best:
                    continue
                second, limit = self.capacity(b >> (self.bits*pair.length), pair.second)
                if min(stop, limit) > best:
                    best = min(stop, limit)
                    pick = a, b, pair, first, second
        if pick is None:
            return False
        a, b, pair, first, second = pick
        d = pair.d
        a, k = self.update(a, pair.first, first, best)
        b, j = self.update(b >> (self.bits*pair.length), pair.second, second, best)
        b = (b << (self.bits*pair.length)) | pair.middle
        self.t += pair.base * best
        if d > 0:
            self.right, self.left = a, b
        else:
            self.left, self.right = a >> self.bits, (b << self.bits) | (a & self.mask)
        self.record(self.h + k*d, self.h - (j + 1 + pair.length)*d)
        idx = self.rules.setdefault(pair, len(self.rules))
        self.batches += 1
        if idx >= _MAX_RULES or self.batches > _MAX_RECORDS - 2:
            raise _Miss
        self.steps.append((idx, best))
        return True

    def record(self, x, y):
        # Accelerate repeated range queries on the suffix since a previous cut.
        lo, hi = min(x, y), max(x, y)
        if len(self.bounds) % _BLOCK == 0:
            self.blocks.append((lo, hi))
        else:
            a, b = self.blocks[-1]
            self.blocks[-1] = min(a, lo), max(b, hi)
        self.bounds.append((lo, hi))

    def extent(self, idx):
        j = (idx + _BLOCK - 1) // _BLOCK
        terms = self.bounds[idx:j*_BLOCK] + self.blocks[j:]
        self.spend(len(terms))
        return min(x for x, _ in terms), max(y for _, y in terms)

    def match(self):
        """Compare the forward half plus the actual trailing cells needed."""
        left = (self.left << self.bits) | (self.right & self.mask)
        for d, face, trail in ((1, self.right, self.left), (-1, left, self.right >> self.bits)):
            if face.bit_length() > self.bits * 1024:
                continue
            key = self.q, d, face
            near = trail & ((1 << (self.bits*_MARGIN)) - 1)
            old = self.seen.get(key)
            if old and (self.h - old[0])*d > 0:
                h, j, tail = old
                lo, hi = self.extent(j)
                behind = h - lo if d > 0 else hi - h
                if behind <= _MARGIN and not ((near ^ tail) & ((1 << (behind*self.bits)) - 1)):
                    return j
            self.seen[key] = self.h, len(self.steps), near
            self.seen.move_to_end(key)
            if len(self.seen) > 131072:
                self.seen.popitem(last=False)
        return None

    def encode_rule(self, pair):
        def word(bits, length):
            return "".join(str((bits >> (self.bits*j)) & self.mask) for j in range(length))

        def glyph(side):
            return str(side.one) + word(side.spacers, side.width - 1)

        a, b = pair.first, pair.second
        return [state_label(pair.q), pair.d, glyph(a), str(a.zero),
                word(pair.middle, pair.length), glyph(b), str(b.zero)]

    def finish(self, cut):
        rules = [self.encode_rule(r) for r in self.rules]
        pre = _program(self.steps[:cut])
        period = [] if cut is None else _program(self.steps[cut:])
        if cut is None:
            op = self.ops[self.q][self.right & self.mask]
            claim = ["MISSING" if op is None else "EXPLICIT", self.t, state_label(self.q),
                     self.h, self.ones, self.nonblank]
        else:
            t, h, pop = self.starts[cut]
            lo, hi = self.extent(cut)
            claim = ["NH_DRIFT", t, state_label(self.q), h, self.t-t,
                     self.h-h, lo, hi, self.nonblank-pop]
        line = _encode(["PAIR1", self.table, self.start, rules, pre, period, claim])
        return line if len(line) <= MAX_BYTES else None

    def run(self, limit):
        while len(self.steps) <= limit:
            self.spend()
            if max(self.right.bit_length(), self.left.bit_length()) > _MAX_SUPPORT * self.bits:
                raise _Miss
            digit = self.right & self.mask
            op = self.ops[self.q][digit]
            if op is None or op[2] == HALT:
                return self.finish(None)
            cut = self.match()
            if cut is not None:
                return self.finish(cut)
            if len(self.steps) == limit:
                return None
            self.starts.append((self.t, self.h, self.nonblank))
            if self.batch():
                continue
            w, d, self.q = op
            self.ones += int(w == 1) - int(digit == 1)
            self.nonblank += int(w != 0) - int(digit != 0)
            self.record(self.h, self.h)
            self.steps.append(None)
            self.t += 1
            self.h += d
            if d > 0:
                self.left = (self.left << self.bits) | w
                self.right >>= self.bits
            else:
                self.right = ((self.right ^ digit ^ w) << self.bits) | (self.left & self.mask)
                self.left >>= self.bits


def propose(machine, table, start, max_actions, max_work):
    try:
        return _Search(machine, table, start, max_work).run(max_actions)
    except _Miss:
        return None
