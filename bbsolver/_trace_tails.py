"""Untrusted S-event proposals for a growing strip behind a protected prefix.

The packed simulator stores nearest runs last and numbers the right stack zero.
A BBTRACE1 S event instead numbers the left side zero and protects the nearest K
runs. Only the independent block-trace checker may certify a proposed halt.
"""

from . import trace_search as t

INITIAL = 2
ACTIONS = 90_000
KEEP = 14
MAX_EMITTED = 100_000
PLAIN_AT = 7500
EXPAND_ABOVE = 2048
LARGE_WIDTH = 1024


def _shift(side, slopes, n):
    result = [(w, k + n * v) for (w, k), v in zip(side, slopes)]
    t.require(len(result) == len(side) == len(slopes) and all(k > 0 for _, k in result))
    return result


def _fit(m, old, clock, segments, h, depth):
    """Fit an S event between outer boundaries, mutating only on success."""
    current = m.a
    growth = len(current[h]) - len(old[h])
    t.require(growth > 0 and len(current[1-h]) == len(old[1-h]))
    t.require(1 <= depth <= len(old[h]))
    cut = len(old[h]) - depth
    t.require(old[h][:cut] == current[h][:cut])
    delta = [[], []]
    for side in (0, 1):
        start = cut if side == h else 0
        added = growth if side == h else 0
        delta[side] = [0] * start
        for (w, a), (u, b) in zip(old[side][start:], current[side][start+added:]):
            t.require(w == u)
            delta[side].append(b - a)

    # Propagate the count differences through each I/O chunk. The active
    # differences must recur. Extra entries are slopes of the emitted strip.
    slopes = [row.copy() for row in delta]
    model = t.CTop()
    for plain, body, dy, repeats, moves in segments:
        for action in plain:
            if len(action) == 3:
                model.inner(slopes, action)
            else:
                model.act(slopes, action)
        model.cascade(slopes, body, dy, repeats, moves)
    t.require(slopes[1-h] == delta[1-h] and slopes[h][-depth:] == delta[h][-depth:])
    t.require(slopes[h][:cut] == [0] * cut and len(slopes[h]) == len(current[h]))
    n = model.bound
    t.require(n is not None and n >= 2 and model.a == m.t - clock)

    base = current[h][cut:-depth]
    changes = slopes[h][cut:-depth]
    t.require(base[0][0] != base[-1][0])
    _shift(base, changes, n)
    active = _shift(current[h][-depth:], delta[h][-depth:], n)
    other = _shift(current[1-h], delta[1-h], n)

    # If older copies are omitted, keep more runs than any remaining plain
    # actions can pop. No subsequent events are allowed in that case.
    keep = min(n, MAX_EMITTED // growth)
    skip = n - keep
    t.require(not skip or keep * growth > ACTIONS)
    delayed = sum(w.bit_count() * (k * skip + v * skip * (skip + 1) // 2)
                  for (w, k), v in zip(base, changes))
    rebuilt = current[h][:-depth]
    for j in range(skip + 1, n + 1):
        rebuilt.extend((w, k + j * v) for (w, k), v in zip(base, changes))
    rebuilt.extend(active)
    current[h], current[1-h] = rebuilt, other
    m.t += (model.a * n + model.b * n * (n + 1) // 2
            + model.c * n * (n + 1) * (n - 1) // 6
            + model.cubic * n * (n + 1) * (n - 1) * (n - 2) // 24)
    return (n, 1-h, depth, *model.coeff), delayed, bool(skip)


class _Tails:
    def __init__(self, code):
        self.code = code
        self.history, self.lows = {}, []
        self.reserve = [[], []]
        self.terminal = False
        self.delayed = 0
        self.low = [ACTIONS+1, ACTIONS+1]

    def prepare(self, m, width):
        """Hide far runs during search. Reset all histories at any boundary change."""
        changed = False
        if sum(map(len, m.a)) > width:
            for h, side in enumerate(m.a):
                if len(side) > KEEP:
                    self.reserve[h].extend(side[:-KEEP])
                    m.a[h] = side[-KEEP:]
                    changed = True
        for h, side in enumerate(m.a):
            if self.reserve[h] and len(side) <= 1:
                m.a[h] = self.reserve[h][-KEEP:] + side
                del self.reserve[h][-KEEP:]
                changed = True
        return changed

    def observe(self, m, step):
        # Undo just the destination push to count the shortest prefix touched,
        # including a pop followed by an immediate push on the same side.
        _, dest, _, _, _, drop, merge, _ = step
        for h in (0, 1):
            size = len(m.a[h]) - int(h == dest and not drop and not merge)
            self.low[h] = min(self.low[h], size)

    def emit(self, m, segments, events, i):
        # Every segment reset starts a fresh sequence at length one. There
        # is no earlier boundary against which the first low could be used.
        if len(segments) == 1:
            self.history, self.lows = {}, []
        self.lows.append(self.low)
        self.low = [ACTIONS+1, ACTIONS+1]
        for h in (0, 1):
            if not m.a[h]:
                continue
            key = (m.q, m.d, h, m.a[h][-1][0], tuple(w for w, _ in m.a[1-h]))
            history = self.history.setdefault(key, [])
            for start, clock, old in reversed(history):
                if len(m.a[h]) <= len(old[h]):
                    continue
                least = min(pair[h] for pair in self.lows[start:])
                depth = max(1, 1 + len(old[h]) - least)
                try:
                    event, delayed, skipped = _fit(m, old, clock, segments[start:], h, depth)
                except t.Reject:
                    continue
                events.append(('S', i, len(segments) - start, *event))
                self.delayed += delayed
                length = max(map(len, m.a))
                self.terminal = skipped or length >= PLAIN_AT
                widen = not self.terminal and m.w < LARGE_WIDTH and length > EXPAND_ABOVE
                if self.terminal or widen:
                    m.a = [a + b for a, b in zip(self.reserve, m.a)]
                    self.reserve = [[], []]
                if widen:
                    t.expand(m, self.code, LARGE_WIDTH)
                    events.append(('R', i, LARGE_WIDTH))
                return True
            history.append((len(segments), m.t, [side.copy() for side in m.a]))
            del history[:-32]
        return False


def _attempt(table, start):
    code = table.replace('---', '1RZ')
    machine = t.TM(code, INITIAL, start)
    tails, events = _Tails(code), []
    pos, *_ = t.triple(machine, ACTIONS, events, None, tails=tails)
    if machine.q != 'Z':
        return None
    marks = tails.delayed + sum(w.bit_count() * k for side in machine.a + tails.reserve for w, k in side)
    header = f'BBTRACE1 {table} {start} {INITIAL} {pos} {t._decimal(machine.t)} {t._decimal(marks)}'
    lines = [' '.join([name, *map(t._decimal, args)]) for name, *args in events]
    return '\n'.join([header, *lines]) + '\n'


def propose(table, start):
    """Called in the bounded worker on a previously validated table and start."""
    try:
        return _attempt(table, start)
    except (ArithmeticError, t.Reject):
        return None
