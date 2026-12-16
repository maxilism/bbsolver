"""Bounded discovery of crossing cuts, with optional blank-run time selection."""

from array import array
from collections import defaultdict
from itertools import islice, product

from .crossing import MAX_STEPS, Run, _limits, certify
from .labels import HALT

MAX_PAIRS = 32768
MAX_TRIALS = 32768
MAX_PROPOSALS = 8
MAX_RECORDS = 4096
MAX_STRIDE = 256
MAX_SEGMENTS = 8


def _histories(table):
    # A 64 KiB compact table has at most 9362 states, so each packed
    # (state, direction) fits in an unsigned short. Keep small records dense.
    return defaultdict(bytearray if len(table) <= 127 else lambda: array("H"))


def _film(run, begin, end):
    table, q, marks, _ = _limits(run, begin, end, "grow")
    bits = 1 if len(table[0]) == 2 else 4
    pad = max(end, 8192)
    cells = bytearray(b"0" * (2 * pad + 1))
    for p, s in marks.items():
        cells[pad + p] = ord("0") + s
    head, history = 0, _histories(table)

    def snapshot():
        i = pad + head
        return q, head, int(cells[:i] or b"0", 1 << bits), int(cells[i:][::-1], 1 << bits)

    for t in range(end):
        if t == begin:
            first = snapshot()
            low = high = head
        if q == HALT or (op := table[q][cells[pad + head] - ord("0")]) is None:
            return None
        w, d, q = op
        cells[pad + head] = ord("0") + w
        if t >= begin:
            low, high = min(low, head), max(high, head)
            edge = head if d < 0 else head + 1
            history[edge].append(2 * (q + 1) + (d > 0))
        head += d
    return first, snapshot(), history, low, high + 1, bits


def _pairs(first, last, history):
    """Group identical nonempty records. Never use a hash alone as evidence."""
    h, k = first[1], last[1]
    buckets = {}
    for b in sorted(history):
        bucket = buckets.setdefault(bytes(history[b]), [])
        for a in reversed(bucket):
            if not (a <= h < b or a <= k < b):
                yield a, b
        bucket.append(b)


def matches(run: Run, begin: int, end: int) -> list:
    """Candidate pairs only. Use certify(...,goal="local") to prove a family."""
    film = _film(run, begin, end)
    if film is None:
        return []
    return [list(pair) for pair in islice(_pairs(*film[:3]), MAX_PAIRS)]


def _combinations(groups, left, right):
    if left and right:
        yield from product(groups.get((0, left), ()), groups.get((1, right), ()))
        return
    side, width = (0, left) if left else (1, right)
    for single in groups.get((side, width), ()):
        yield (single,)
    for (s, n), cuts in groups.items():
        if side == s and n < width and (s, width - n) in groups:
            yield from product(cuts, groups[s, width - n])


def _propose(first, last, history, low, high, bits):
    q, h, x, y = first
    r, k, u, v = last
    if q != r:
        return

    def span(word):
        return (word.bit_length() + bits - 1) // bits

    # LSBs are nearest the head, including the scanned cell on the right.
    # Require all cuts inside the occupied span or between it and the head.
    groups = {}
    for a, b in islice(_pairs(first, last, history), MAX_PAIRS):
        if h - span(x) <= a and b <= h + span(y):
            groups.setdefault((int(a > h), b - a), []).append((a, b))
    dl, dr = span(u) - span(x), span(v) - span(y)
    if not groups or min(dl, dr) < 0:
        return
    # A clipped exterior can hide the actual insertion length. Try all
    # lengths for which the boundary advances or stays fixed.
    targets = [("all", dl, dr)]
    targets.extend(("suffix", i, dr) for i in range(1 + k - h))
    targets.extend(("prefix", dl, i) for i in range(1 + h - k))
    work = MAX_TRIALS
    for view, left, right in targets:
        work -= len(groups)
        if work < 0:
            return
        for pairs in _combinations(groups, left, right):
            work -= 1
            if work < 0:
                return
            if len(pairs) == 2 and pairs[0][1] > pairs[1][0]:
                continue
            sides = [x, y]
            # Insert farthest first on each side so inner offsets stay valid.
            for a, b in sorted(pairs, key=lambda pair: -abs(pair[0] - h)):
                side = int(a > h)
                offset = bits * (a - h if side else h - b)
                word = sides[side]
                size = offset + bits * (b - a)
                sides[side] = (word & ((1 << size) - 1)) | ((word >> offset) << size)
            diff_l, diff_r = sides[0] ^ u, sides[1] ^ v
            if view == "suffix":
                lower = min(low, pairs[0][0] - (k - h - left))
                diff_l &= (1 << (bits * (h + left - lower))) - 1
            if view == "prefix":
                upper = max(high, pairs[-1][1] - (k - h + right))
                diff_r &= (1 << (bits * (upper + right - h))) - 1
            if not (diff_l or diff_r):
                yield view, [list(pair) for pair in pairs]


def discover(run: Run, begin: int, end: int) -> dict | None:
    """Find an independently checked infinite return with one or two cuts."""
    film = _film(run, begin, end)
    if film is not None:
        for view, cuts in islice(_propose(*film), MAX_PROPOSALS):
            try:
                return certify(run, begin, end, cuts, goal="grow", view=view)
            except ValueError:
                continue
    return None


def _frontiers(run):
    """Each new extreme adds exactly one cell to the span visited since launch."""
    table, q, marks, _ = _limits(run, 0, MAX_STEPS, "grow")
    if marks:
        raise ValueError("automatic time selection requires blank input")
    head = low = high = population = 0
    # Negative indices use the disjoint upper half of the array.
    cells = bytearray(2 * MAX_STEPS + 1)
    records = []
    for time in range(1, MAX_STEPS + 1):
        symbol = cells[head]
        op = table[q][symbol]
        if op is None:
            break
        write, move, q = op
        if q == HALT:
            break
        cells[head] = write
        population += (write != 0) - (symbol != 0)
        head += move
        if low <= head <= high:
            continue
        low, high = min(low, head), max(high, head)
        records.append(((q, move), head, population, time))
        if len(records) == MAX_RECORDS:
            break
    return records


def _ranked_pairs(records, count):
    """Look for equal head and population increments and a quadratic clock."""
    support, first = {}, {}
    for stride in range(1, min(MAX_STRIDE, len(records) // (count - 1)) + 1):
        for i in range((count - 1) * stride, len(records)):
            key, h, p, t = records[i]
            a, h1, p1, t1 = records[i - stride]
            if key != a or p < p1:
                continue
            b, h2, p2, t2 = records[i - 2 * stride]
            if key != b or h + h2 != 2*h1 or p + p2 != 2*p1:
                continue
            acceleration = t - 2*t1 + t2
            if acceleration <= 0:
                continue
            if count == 4:
                c, h3, p3, t3 = records[i - 3 * stride]
                if (key != c or h1 + h3 != 2*h2 or p1 + p3 != 2*p2
                        or acceleration != t1 - 2*t2 + t3):
                    continue
            signature = stride, h - h1, p - p1, acceleration
            support[signature] = support.get(signature, 0) + 1
            first.setdefault(signature, {}).setdefault(key, (t1, t))
    for signature in sorted(support, key=support.get, reverse=True):
        if count == 3 and support[signature] < 2:
            continue
        yield from first[signature].values()


def _time_candidates(run):
    records = _frontiers(run)
    seen = set()
    for count in (4, 3):
        for pair in _ranked_pairs(records, count):
            if pair not in seen:
                seen.add(pair)
                yield pair


def discover_auto(run: Run) -> dict | None:
    """Try up to eight inferred segments on blank, requiring the usual proof."""
    for begin, end in islice(_time_candidates(run), MAX_SEGMENTS):
        proof = discover(run, begin, end)
        if proof is not None:
            return proof
    return None
