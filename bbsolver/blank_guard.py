"""Verify exact lists of event times from blank by closed position sets.

No discovery code is loaded. The suffix can stop at any time. This proof
concerns only the named events, never whether the computation is infinite.
"""

from .guard import _default_radius, _inputs, _integer, _pattern, _window_count
from .labels import HALT

KIND = "bbsolver.blank-events.v1"
SPARSE_KIND = "bbsolver.blank-events.sparse.v1"
MAX_POSITIONS = 4096
MAX_SPARSE_RADIUS = 24
# Prefix covers at most 10,000 cells besides the head. Each processed position
# introduces at most one new side word. Include the zero tail on each side.
MAX_SIDE_WORDS = 10000 + MAX_POSITIONS + 2
# Only explicit positions are stored. Bounding the full universe also
# bounds each side alphabet m**r before decoding any supplied side words.
MAX_UNIVERSE = 1 << 24


def _problem(code, start, events, prefix, radius, *, auto=False, sparse=False):
    _integer(prefix, 0, 10000, "prefix")
    if type(events) is not list or not 1 <= len(events) <= 8:
        raise ValueError("expected one through eight distinct patterns")
    table, q, first = _inputs(code, start, events[0])
    if type(sparse) is not bool:
        raise ValueError("expected a boolean sparse flag")
    if auto and radius is None:
        radius = 4 if sparse else _default_radius(table, 4, MAX_UNIVERSE)
    if sparse:
        _integer(radius, 1, MAX_SPARSE_RADIUS, "radius")
    else:
        _window_count(table, radius, lo=1, hi=6, limit=MAX_UNIVERSE)
    tests = [first, *(_pattern(e, table) for e in events[1:])]
    if len(set(events)) != len(events):
        raise ValueError("expected distinct patterns")
    if any(abs(k) > radius for _, cells in tests for k in cells):
        raise ValueError("tested symbol outside the position radius")
    return table, q, tests, radius


def _trace(table, q, tests, prefix):
    """Return live observation count, matches, and the first uncovered site."""
    head, marks = 0, {}
    hits = [[] for _ in tests]
    for t in range(prefix):
        for i, (state, cells) in enumerate(tests):
            if q == state and all(marks.get(head+k, 0) == digit for k, digit in cells.items()):
                hits[i].append(t)
        op = table[q][marks.get(head, 0)]
        if op is None or op[2] == HALT:
            return t+1, hits, None
        write, move, q = op
        if write:
            marks[head] = write
        else:
            marks.pop(head, None)
        head += move
    return prefix, hits, (q, head, marks)


def _closure(table, tests, site, radius, proof):
    # Decode each ray as a literal nearest-first tuple, independently
    # of the discovery algorithm's packed arithmetic.
    symbols = len(table[0])
    words = symbols**radius

    def word(n):
        _integer(n, 0, words-1, "side word")
        digits = []
        for _ in range(radius):
            n, digit = divmod(n, symbols)
            digits.append(digit)
        return tuple(digits)

    def side(name):
        row = proof[name]
        if type(row) is not list or len(row) > words:
            raise ValueError("invalid side set")
        result = {word(n) for n in row}
        if len(result) != len(row):
            raise ValueError("duplicate side word")
        return result

    left, right = side("left"), side("right")
    rows = proof["positions"]
    if type(rows) is not list or len(rows) > MAX_POSITIONS:
        raise ValueError("invalid position count")
    positions = set()
    for row in rows:
        if type(row) is not list or len(row) != 4:
            raise ValueError("expected [state index, scanned symbol, left, right]")
        q, digit, l, r = row
        _integer(q, 0, len(table)-1, "state index")
        _integer(digit, 0, symbols-1, "scanned symbol")
        positions.add((q, digit, word(l), word(r)))
    if len(positions) != len(rows):
        raise ValueError("duplicate position")
    if site is None:
        if positions or left or right:
            raise ValueError("expected empty suffix sets after the last observation")
        return

    q, head, marks = site

    def initial(direction, allowed):
        def window(j):
            return tuple(marks.get(head + direction*(j+k), 0) for k in range(radius))
        # Include windows far from the head and the infinite zero tail.
        last = max([0] + [direction*(x-head) for x in marks])
        if any(window(j) not in allowed for j in range(1, last+2)):
            raise ValueError("uncovered initial side window")
        return window(1)

    if (q, marks.get(head, 0), initial(-1, left), initial(1, right)) not in positions:
        raise ValueError("uncovered prefix endpoint")

    def extensions(side):
        index = {}
        for w in side:
            index.setdefault(w[:-1], []).append(w)
        return index

    left_ext, right_ext = extensions(left), extensions(right)
    for q, digit, l, r in positions:
        if l not in left or r not in right:
            raise ValueError("position outside side sets")
        tape = l[::-1] + (digit,) + r
        for state, cells in tests:
            if q == state and all(tape[radius+k] == v for k, v in cells.items()):
                raise ValueError("suffix permits a requested event")
        op = table[q][digit]
        if op is None or op[2] == HALT:
            continue
        write, move, dest = op
        if move == 1:
            fresh = (write,) + l[:-1]
            if fresh not in left:
                raise ValueError("missing left side after right move")
            successors = [(dest, r[0], fresh, x) for x in right_ext.get(r[1:], ())]
        else:
            fresh = (write,) + r[:-1]
            if fresh not in right:
                raise ValueError("missing right side after left move")
            successors = [(dest, l[0], x, fresh) for x in left_ext.get(l[1:], ())]
        if not successors or not positions.issuperset(successors):
            raise ValueError("missing compatible successor")


def check(code, start, events, receipt):
    """Verify an exhaustive list per event, or raise ValueError."""
    fields = {"kind", "table", "start", "events", "prefix", "times", "radius",
              "left", "right", "positions"}
    if (type(receipt) is not dict or set(receipt) != fields or
            receipt["kind"] not in (KIND, SPARSE_KIND)):
        raise ValueError("expected a blank-events receipt")
    sparse = receipt["kind"] == SPARSE_KIND
    if sparse and (type(receipt["left"]) is not list or type(receipt["right"]) is not list or
                   len(receipt["left"]) + len(receipt["right"]) > MAX_SIDE_WORDS):
        raise ValueError("invalid sparse side sets")
    if (receipt["table"], receipt["start"], receipt["events"]) != (code, start, events):
        raise ValueError("table, start or patterns mismatch")
    prefix, radius = receipt["prefix"], receipt["radius"]
    table, q, tests, radius = _problem(code, start, events, prefix, radius, sparse=sparse)
    count, hits, site = _trace(table, q, tests, prefix)
    times = receipt["times"]
    if (prefix != count or type(times) is not list or len(times) != len(events) or
            any(type(row) is not list or len(row) > count or
                any(type(t) is not int for t in row) for row in times)
            or hits != times):
        raise ValueError("incorrect blank prefix or event times")
    _closure(table, tests, site, radius, receipt)
    return dict(status="BLANK_EVENTS", table=code, start=start, prefix=count,
                times=dict(zip(events, hits)), radius=radius, positions=len(receipt["positions"]))
