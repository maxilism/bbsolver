"""Bounded BBTRACE1 proposer. Only an independent replay can establish a halt."""
from math import isqrt

from . import trace_search as t

ACTIONS = 16384
INITIAL = 8
INTERVAL = 64
MAX_CHANGES = 96
MAX_RUNS = 4096
MAX_WIDTH = 1024
BASE = 2


def narrow(machine, code, new):
    """Split packed words into narrower words. Keep the head gap fixed."""
    old = machine.w
    t.require(0 < new < old and old % new == 0)
    mask = (1 << new) - 1
    stacks = []
    for side_index, side in enumerate(machine.a):
        out = []

        def add(word, count):
            if out and out[-1][0] == word:
                out[-1] = word, out[-1][1] + count
            else:
                t.require(len(out) < MAX_RUNS)
                out.append((word, count))

        for word, count in reversed(side):
            parts = [(word >> i) & mask for i in range(0, old, new)]
            if len(set(parts)) == 1:
                add(parts[0], count * len(parts))
                continue
            # Match the checker's limit per nonuniform word before iterating.
            t.require(count * len(parts) <= 40000)
            if side_index:
                parts.reverse()
            for _ in range(count):
                for part in parts:
                    add(part, 1)
        if out and out[-1][0] == 0:
            out.pop()
        stacks.append(out[::-1])
    machine.a = stacks
    machine.w = new
    machine.run = t.block(code, new)


def choose(machine):
    """Select one multiple of a detected period, or return to pair width."""
    w = machine.w
    size = sum(map(len, machine.a))
    t.require(size <= MAX_RUNS)
    extent = sum(n for side in machine.a for _, n in side)
    if size >= 16:
        score, wider = max(t.motif(side, w) for side in machine.a)
        if score >= 8 and wider <= MAX_WIDTH:
            cells = w * extent
            # Limit overpacking on new or short stretches. Keep eight words
            # if possible, otherwise accept just one detected period.
            target = min(MAX_WIDTH, isqrt(16 * cells), cells // 8)
            while 2 * wider <= target:
                wider *= 2
            return wider

    if w <= BASE or w % BASE or extent < 8 or size > 48:
        return w
    unit = ((1 << w) - 1) // ((1 << BASE) - 1)
    # Exactly the words divisible by unit consist of one repeated pair.
    compact = sum(n for side in machine.a for word, n in side if word % unit == 0)
    if 20 * compact < 13 * extent:
        return w

    # Count internal pair changes and seams between copies of one word.
    # Ignoring merges between different runs then gives an upper bound.
    pieces = size
    for side in machine.a:
        for word, n in side:
            if word % unit:
                x = word ^ (word >> BASE)
                pieces += n * sum(bool((x >> i) & 3) for i in range(0, w - BASE, BASE))
                if (word & 3) != word >> (w - BASE):
                    pieces += n - 1
                if pieces > 48:
                    return w
    return BASE


class _Resize(Exception):
    """End a search segment after pending loop events, before its next move."""


class _Scanner(t.TM):
    def step(self):
        if self.i and self.i % INTERVAL == 0:
            new = choose(self)
            if new != self.w:
                raise _Resize(new)
        self.i += 1
        return super().step()


def _attempt(table, start):
    code = table.replace('---', '1RZ')
    machine = _Scanner(code, INITIAL, start)
    script = []
    pos = 0
    for changes in range(MAX_CHANGES + 1):
        events = []
        machine.i = 0
        new = None
        try:
            t.triple(machine, ACTIONS - pos, events, None)
        except _Resize as exc:
            new, = exc.args
        for name, i, *args in events:
            script.append(' '.join([name, str(pos + i), *map(t._decimal, args)]))
        pos += machine.i
        if machine.q == 'Z':
            marks = sum(word.bit_count() * n for side in machine.a for word, n in side)
            header = f'BBTRACE1 {table} {start} {INITIAL} {pos} {t._decimal(machine.t)} {t._decimal(marks)}'
            return '\n'.join([header, *script]) + '\n'
        if new is None or changes == MAX_CHANGES:
            break
        if new > machine.w:
            t.expand(machine, code, new)
            script.append(f'R {pos} {new}')
        else:
            narrow(machine, code, new)
            script.append(f'D {pos} {new}')
    return None


def propose(table, start):
    """Called in the bounded worker on a previously validated table and start."""
    try:
        return _attempt(table, start)
    except (ArithmeticError, t.Reject):
        return None
