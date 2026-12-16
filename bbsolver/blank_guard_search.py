"""Build closed position sets for a literal blank run after a finite prefix."""

from .blank_guard import KIND, MAX_POSITIONS, SPARSE_KIND, _problem, _trace, check
from .guard import _integer
from .labels import HALT


def _sets(table, site, radius, tests, limit):
    if site is None:
        return [], [], []
    if len(table[0]) != 2:
        return _sets_many(table, site, radius, tests, limit)
    q, head, marks = site
    mask = (1 << radius) - 1

    def ray(d):
        bits = sum(1 << (d*(x-head)-1) for x in marks if d*(x-head) > 0)
        return bits & mask, {(bits >> i) & mask for i in range(bits.bit_length()+1)}

    l, left = ray(-1)
    r, right = ray(1)
    seen = {(q, int(head in marks), l, r)}
    while True:
        # Revisit old positions if new side words can complete their moves.
        size = len(left) + len(right)
        todo = list(seen)
        while todo:
            q, bit, l, r = todo.pop()
            for state, cells in tests:
                if q == state and all(
                    (bit if k == 0 else ((r if k > 0 else l) >> (abs(k)-1)) & 1) == v
                    for k, v in cells.items()
                ):
                    return None
            op = table[q][bit]
            if op is None or op[2] == HALT:
                continue
            write, move, dest = op
            incoming, outgoing = (r, l) if move == 1 else (l, r)
            fresh = ((outgoing << 1) | write) & mask
            (left if move == 1 else right).add(fresh)
            for edge in (0, 1):
                nxt = (incoming >> 1) | (edge << (radius-1))
                if nxt not in (right if move == 1 else left):
                    continue
                a, b = (fresh, nxt) if move == 1 else (nxt, fresh)
                item = dest, incoming & 1, a, b
                if item not in seen:
                    if len(seen) >= limit:
                        return None
                    seen.add(item)
                    todo.append(item)
        if len(left) + len(right) == size:
            return sorted(left), sorted(right), [list(pos) for pos in sorted(seen)]


def _sets_many(table, site, radius, tests, limit):
    """Close sparse positions without rescanning the set for every new word."""
    q, head, marks = site
    base = len(table[0])
    powers = [base**k for k in range(radius+1)]
    stride, modulus = powers[-2:]

    def ray(direction):
        # Slide inward from the infinite zero tail. The nearest cell
        # occupies the units digit, including in every off-center word.
        last = max((direction*(x-head) for x in marks), default=0)
        near, words = 0, {0}
        for j in range(last, 0, -1):
            near = (near*base + marks.get(head + direction*j, 0)) % modulus
            words.add(near)
        return near, words

    l, left = ray(-1)
    r, right = ray(1)
    sides = {-1: left, 1: right}
    seen = {(q, marks.get(head, 0), l, r)}
    todo = list(seen)
    waiting = {}

    def include(direction, word, request):
        dest, scanned, other = request
        a, b = (other, word) if direction == 1 else (word, other)
        item = dest, scanned, a, b
        if item not in seen:
            if len(seen) >= limit:
                return False
            seen.add(item)
            todo.append(item)
        return True

    while todo:
        q, scanned, l, r = todo.pop()
        for state, cells in tests:
            if q == state and all(
                (scanned if k == 0 else ((r if k > 0 else l) // powers[abs(k)-1]) % base) == v
                for k, v in cells.items()
            ):
                return None
        op = table[q][scanned]
        if op is None or op[2] == HALT:
            continue
        write, move, dest = op
        incoming, outgoing = (r, l) if move == 1 else (l, r)
        fresh = (outgoing*base + write) % modulus
        if fresh not in sides[-move]:
            sides[-move].add(fresh)
            # Previously processed moves in the opposite direction may
            # now gain a successor with this exact overlapping prefix.
            for request in waiting.get((-move, fresh % stride), ()):
                if not include(-move, fresh, request):
                    return None
        overlap, digit = divmod(incoming, base)
        request = dest, digit, fresh
        waiting.setdefault((move, overlap), []).append(request)
        for edge in range(base):
            nxt = overlap + edge*stride
            if nxt in sides[move] and not include(move, nxt, request):
                return None
    return sorted(left), sorted(right), [list(pos) for pos in sorted(seen)]


def discover(code, start, events, *, prefix, radius=None, max_positions=MAX_POSITIONS, sparse=False):
    """Return a replayed blank-events receipt or None on bounded failure."""
    _integer(max_positions, 1, MAX_POSITIONS, "max_positions")
    table, q, tests, radius = _problem(code, start, events, prefix, radius,
                                       auto=True, sparse=sparse)
    count, times, site = _trace(table, q, tests, prefix)
    search = _sets_many if sparse and site is not None else _sets
    sets = search(table, site, radius, tests, max_positions)
    if sets is None:
        return None
    left, right, positions = sets
    kind = SPARSE_KIND if sparse else KIND
    receipt = dict(kind=kind, table=code, start=start, events=events.copy(), prefix=count,
                   times=times, radius=radius, left=left, right=right, positions=positions)
    check(code, start, events, receipt)
    return receipt
