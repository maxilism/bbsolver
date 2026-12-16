"""Independent checked blank halts with the BBTRACE1 event format.

Discovery never runs here. Tape words are strings in physical order. The two
nearest-first stacks meet at the head. For each loop, replay the boundary
configurations in lockstep: all guards are affine on the common branch.
See docs/block-traces.md for the argument and resource limits.
"""
import re
from functools import lru_cache
from math import comb

MAX_BYTES = 4 * 1024 * 1024
MAX_WIDTH = 4096
MAX_ACTIONS = 2_000_000
MAX_CROSSING = 200_000


class InvalidTrace(ValueError):
    pass


class Limit(Exception):
    pass


def require(test, message='invalid trace'):
    if not test:
        raise InvalidTrace(message)


def budget(test):
    if not test:
        raise Limit('block trace resource limit')


def decimal(field):
    """Read bounded decimal fields in chunks, leaving Python's global limit alone."""
    budget(len(field) <= 8193)
    require(re.fullmatch(r'0|-?[1-9][0-9]*', field), 'noncanonical integer')
    digits = field.lstrip('-')
    budget(len(digits) <= 8192)
    number = 0
    for i in range(0, len(digits), 512):
        part = digits[i:i + 512]
        number = number * 10 ** len(part) + int(part)
    return -number if field.startswith('-') else number


def parse(table, start):
    rows = table.split('_')
    require(1 <= len(rows) <= 8)
    labels = 'ABCDEFGH'[:len(rows)]
    require(len(start) == 1 and start in labels, 'bad start')
    for row in rows:
        require(len(row) == 6)
        for move in (row[:3], row[3:]):
            require(move == '---' or
                    (move[0] in '01' and move[1] in 'LR' and move[2] in labels + 'Z'),
                    'bad transition')
    return table.replace('---', '1RZ')


# The head is entering side d of the gap. Each side stores nearest word first.
# A word reads in physical order on both sides. Its count is strictly positive.
def lengths(x):
    return tuple((k for half in x[2:] for w, k in half))


def form(x):
    return (x[0], x[1], *(tuple((w for w, k in half)) for half in x[2:]))


def diff(end, start):
    require(form(start) == form(end), 'shape changed')
    return tuple((a - b for a, b in zip(lengths(end), lengths(start))))


def shift(x, d, n):
    v = iter(d)

    def move(w, k):
        z = k + n * next(v)
        require(z > 0, 'nonpositive run')
        return (w, z)
    return (*x[:2], *([move(w, k) for w, k in side] for side in x[2:]))


def blocksim(table, width, protect=None, *, charge=None):
    """Check each branch simultaneously at the required vertices of the loop domain."""
    crossing_limit = min(MAX_CROSSING, len(table.split('_')) * width * 2**width)
    rules = {(chr(65 + s), str(b)): row[3 * b:3 * b + 3] for s, row in enumerate(table.split('_')) for b in (0, 1)}

    @lru_cache(8192)
    def literal(q, d, w):
        a = list(w)
        h = 0 if d == 1 else width - 1
        for i in range(1, 1 + crossing_limit):
            b, z, q = rules[q, a[h]]
            a[h] = b
            h += 1 if z == 'R' else -1
            if q == 'Z' or not 0 <= h < width:
                return (q, int(h >= width), ''.join(a), i)
        raise Limit('block did not exit within crossing budget')
    blank = '0' * width

    def walk(states, count):
        if charge is not None:
            charge(count * len(states))
        require(all((form(s) == form(states[0]) for s in states)), 'incompatible start shapes')
        q, d = states[0][:2]
        shelves = [[s[2].copy(), s[3].copy()] for s in states]
        times = [0] * len(states)
        for _ in range(count):
            require(q != 'Z', "continued after halt")
            a = shelves[0][d]
            w = a[0][0] if a else blank
            r, e, u, cost = literal(q, d, w)
            allrun = (q, d) == (r, e)
            require(a or not allrun, 'unbounded blank sweep')
            pop = not a or allrun or a[0][1] == 1
            for j, s in enumerate(shelves):
                take = 1
                if s[d]:
                    sym, k = s[d][0]
                    require(sym == w and k > 0, 'incorrect input run')
                    if allrun:
                        take = k
                    require(pop == (k == take), 'inconsistent pop decisions')
                    if pop:
                        s[d].pop(0)
                    else:
                        s[d][0] = (w, k - 1)
                if protect is not None:
                    # A pop may not expose the protected tail, even before a push.
                    require(s[protect], 'exposed protected suffix')
                z = s[1 - e]
                if z and z[0][0] == u:
                    z[0] = (u, z[0][1] + take)
                elif z or u != blank:
                    z.insert(0, (u, take))
                times[j] += take * cost
            q, d = (r, e)
        return ([(q, d, *s) for s in shelves], times)
    return walk


def widen(x, n):
    """Regroup at the gap. Left-side groups reverse their word order only."""

    def pack(side, left):
        out = []
        pending = []

        def emit(words, k):
            w = ''.join(words[::-1] if left else words)
            if out and out[-1][0] == w:
                out[-1] = (w, out[-1][1] + k)
            else:
                out.append((w, k))
        for w, k in side:
            if pending:
                take = min(k, n - len(pending))
                pending.extend([w] * take)
                k -= take
                if len(pending) == n:
                    emit(pending, 1)
                    pending = []
            a, b = divmod(k, n)
            if a:
                emit([w] * n, a)
            if b:
                pending.extend([w] * b)
        if pending:
            emit(pending + ['0' * len(pending[0])] * (n - len(pending)), 1)
        if out and '1' not in out[-1][0]:
            out.pop()
        return out
    return (x[0], x[1], pack(x[2], True), pack(x[3], False))


def decrease(x, w, w2):
    """Split, then explicitly check widening back to the original state."""
    require(0 < w2 < w and w % w2 == 0, 'bad width reduction')

    def cut(side, left):
        out = []

        def add(word, k):
            if out and out[-1][0] == word:
                out[-1] = (word, out[-1][1] + k)
            else:
                out.append((word, k))
        for word, n in side:
            budget(len(out) <= 200000)
            parts = [word[i:i + w2] for i in range(0, w, w2)]
            if len(set(parts)) == 1:
                add(parts[0], n * len(parts))
            else:
                if left:
                    parts.reverse()
                budget(n * len(parts) <= 40000)
                for _ in range(n):
                    for z in parts:
                        add(z, 1)
        if out and '1' not in out[-1][0]:
            out.pop()
        return out
    candidate = (x[0], x[1], cut(x[2], True), cut(x[3], False))
    require(widen(candidate, w // w2) == x, 'regrouping failed')
    return candidate


def _verify(text, expected_table, expected_start, max_work, stream_tail):
    """Bind external input and derive first halt and population from the event stream."""
    budget(len(text) <= MAX_BYTES)
    require(text.isascii() and text.strip())
    lines = text.splitlines()
    budget(len(lines) <= 100000)
    tag, table, start, w, actions, tstr, pstr = lines[0].split()
    require(tag == 'BBTRACE1' and (table, start) == (expected_table, expected_start), 'wrong table, start or version')
    code = parse(table, start)
    width, N, clock, marks = map(decimal, (w, actions, tstr, pstr))
    require(width >= 1 and N >= 1 and (clock >= 1) and (marks >= 0))
    budget(width <= MAX_WIDTH and N <= MAX_ACTIONS)
    work = 0

    def charge(count):
        nonlocal work
        work += count
        budget(work <= max_work)

    deferred_marks = 0
    current = width
    walk = blocksim(code, width, charge=charge)

    def power(starts, n, block):
        """I: constant displacement and affine tolls along a run of one plain body."""
        require(min(n) > 0, 'nonpositive loop bound')
        trial, _ = walk([starts[0]], block)
        delta = diff(trial[0], starts[0])
        ends = [shift(s, delta, k - 1) for s, k in zip(starts, n)]
        vertices = starts + ends
        outputs, ts = walk(vertices, block)
        for a, b in zip(vertices, outputs):
            require(diff(b, a) == delta, 'inner displacement changed')
        out = []
        dur = []
        for i, (s, k) in enumerate(zip(starts, n)):
            out.append(shift(s, delta, k))
            total = (ts[i] + ts[i + len(starts)]) * k
            require(total % 2 == 0, 'nonintegral time')
            dur.append(total // 2)
        return (out, dur)

    def copies(n, degree):
        require(n > 0, 'nonpositive loop bound')
        return sorted({n, *range(1, min(degree + 1, n) + 1)})

    def duration(ts, n, degree):
        """Newton sums. The guard argument justifies the degree bound."""
        vals = ts[:degree + 1]
        coef = []
        while vals:
            coef.append(vals[0])
            vals = [y - x for x, y in zip(vals, vals[1:])]
        require(ts[-1] == sum((comb(n - 1, i) * d for i, d in enumerate(coef))), 'wrong endpoint time')
        return sum((comb(n, i + 1) * d for i, d in enumerate(coef)))

    def nested(starts, n, body, slopes, top=None, tilt=0, shifts=None):
        """O: inner counts vary affinely with the outer index."""
        if top is None:
            top = [0] * len(starts)
        if shifts is None:
            shifts = [0] * len(slopes)
        require(len(shifts) == len(slopes) and len(starts) == len(top), 'missing index')

        def one_batch(ss, js, zs):
            cost = [0] * len(ss)
            i = 0
            idx = 0
            while i < len(body):
                if body[i] is None:
                    a = i
                    while i < len(body) and body[i] is None:
                        i += 1
                    ss, c = walk(ss, i - a)
                else:
                    block, r = body[i]
                    require(idx < len(slopes), 'missing inner slope')
                    v = slopes[idx]
                    u = shifts[idx]
                    idx += 1
                    i += 1
                    ss, c = power(ss, [r + j * v + z * u for j, z in zip(js, zs)], block)
                cost = [a + b for a, b in zip(cost, c)]
            require(idx == len(slopes), 'unexpected slope count')
            return (ss, cost)
        trial, _ = one_batch([starts[0]], [1], [top[0]])
        d = diff(trial[0], starts[0])
        ss = []
        js = []
        zs = []
        parts = []
        for start, z in zip(starts, top):
            count = n + tilt * z
            inner = copies(count, 2)
            parts.append((len(inner), count))
            for j in inner:
                ss.append(shift(start, d, j - 1))
                js.append(j)
                zs.append(z)
        ys, c = one_batch(ss, js, zs)
        for x, y in zip(ss, ys):
            require(diff(y, x) == d, 'displacement changed')
        res = []
        times = []
        u = 0
        for length, count in parts:
            times.append(duration(c[u:u + length], count, 2))
            u += length
            res.append(ys[u - 1])
        return (res, times)

    def fixed(start, n, chunks, slopes, kind, remaining):
        """P/Q/C/S: repeat chunks, possibly with a protected suffix."""
        nonlocal deferred_marks
        degree = {'P': 1, 'Q': 2, 'C': 3, 'S': 3}[kind]

        def segment(ss, js):
            totals = [0] * len(ss)
            idx = 0
            for chunk in chunks:
                shifts = []
                for op in chunk:
                    if op[0] == 'W':
                        ss, ts = walk(ss, op[1])
                    elif op[0] == 'I':
                        require(kind == 'P' or idx < len(slopes), 'missing third-level slope')
                        v = slopes[idx] if kind != 'P' else 0
                        if kind != 'P':
                            idx += 1
                        shifts.append(v)
                        ss, ts = power(ss, [op[2] + v * j for j in js], op[1])
                    else:
                        require(op[0] == 'O', "expected an outer loop")
                        if kind in ('C', 'S'):
                            require(idx < len(slopes), 'missing third-level slope')
                            tilt = slopes[idx]
                            idx += 1
                            nref = len(op[3])
                            require(nref <= len(shifts), 'insufficient history')
                            ss, ts = nested(ss, *op[1:], js, tilt, shifts[-nref:] if nref else [])
                        else:
                            ss, ts = nested(ss, *op[1:])
                    totals = [a + b for a, b in zip(totals, ts)]
            require(idx == len(slopes), 'unexpected slope count')
            return (ss, totals)
        if kind == 'S':
            h, K, *slopes = slopes
            require(h in [0, 1] and K >= 1, 'invalid protected side or length')
            cut = 2 + h

            def split(x):
                require(len(x[cut]) >= K, 'insufficient protected prefix')
                return (x[:cut] + (x[cut][:K],) + x[cut + 1:], x[cut][K:])
            start, tail = split(start)
        (trial,), _ = segment([start], [1])
        if kind == 'S':
            trial, _ = split(trial)
        d = diff(trial, start)
        js = [1, n] if kind == 'P' else copies(n, degree)
        ends = [shift(start, d, j - 1) for j in js]
        ys, ts = segment(ends, js)
        if kind == 'S':
            panels = [split(y) for y in ys]
            ys = [pair[0] for pair in panels]
            strips = [pair[1] for pair in panels]
            first = strips[0]
            require(first, 'empty emission')
            form0 = [w for w, c in first]
            require(all(([w for w, c in group] == form0 for group in strips)), 'strip shape changed')
            deriv = [b - a for (w, a), (u, b) in zip(first, strips[min(1, n - 1)])]

            def strip(j):
                out = [(w, a + (j - 1) * b) for (w, a), b in zip(first, deriv)]
                require(all((c > 0 for w, c in out)), 'nonpositive strip count')
                return out
            for j, emission in zip(js, strips):
                require(strip(j) == emission, 'incorrect strip slope')
            # Only the last event can use this shortcut. Every later plain
            # action pops at most one run per side. Keeping more than that
            # many runs prevents even a merge at the unmaterialized boundary.
            skip = 0
            if stream_tail and remaining is not None:
                keep = remaining // len(first) + 1
                skip = max(0, n - keep)
            if skip:
                # strip(1) and strip(n) establish positivity on the interval.
                # Internal adjacencies are checked on materialized copies.
                require(first[0][0] != first[-1][0], 'strip seam would merge')
                require(not tail or first[-1][0] != tail[0][0], 'suffix seam would merge')
                deferred_marks = sum(word.count('1') * k for word, k in tail)
                deferred_marks += sum(
                    word.count('1') * (a * skip + slope * comb(skip, 2))
                    for (word, a), slope in zip(first, deriv)
                )
                tail = []
            budget((n - skip) * len(first) <= 100000)
            emitted = [entry for j in range(n, skip, -1) for entry in strip(j)]
            combined = ys[-1][cut] + emitted + tail
            require(all((x[0] != y[0] for x, y in zip(combined, combined[1:]))), 'uncanonical strip boundary')
        for x, y in zip(ends, ys):
            require(diff(y, x) == d, 'displacement changed')
        if kind == 'S':
            ys[-1] = ys[-1][:cut] + (combined,) + ys[-1][cut + 1:]
        if kind == 'P':
            total = n * sum(ts)
            require(total % 2 == 0, 'nonintegral time')
            return (ys[-1], total // 2)
        return (ys[-1], duration(ts, n, degree))
    pos = t = 0
    x = (start, 1, [], [])
    history = []
    chunks = []
    chunk = []
    for index, line in enumerate(lines[1:], start=1):
        k, *fields = line.split()
        require(k in ('R', 'D', 'I', 'O', 'P', 'Q', 'C', 'S'), 'unknown event')
        if k == 'S':
            require(len(fields) >= 5, 'missing guard position')

        if k in ('R', 'D'):
            p, new = map(decimal, fields)
            require(pos <= p <= N, 'invalid event position')
            budget(new <= MAX_WIDTH)
            if k == 'R':
                require(new > current and new % current == 0, 'bad width increase')
            (x,), (dt,) = walk([x], p - pos)
            t += dt
            require(x[0] != 'Z')
            x = widen(x, new // current) if k == 'R' else decrease(x, current, new)
            current = new
            walk = blocksim(code, new, charge=charge)
            pos = p
            history = []
            chunks = []
            chunk = []
            continue
        p, length, n, *extra = map(decimal, fields)
        require(pos <= p <= N and length >= 1 and (n > 0), 'invalid position, length or count')
        (x,), (dt,) = walk([x], p - pos)
        t += dt
        if p > pos:
            chunk.append(('W', p - pos))
        history.extend([None] * (p - pos))
        pos = p
        if k == 'I':
            budget(length <= MAX_ACTIONS)
            require(not extra, 'unexpected fields')
            (x,), (dt,) = power([x], [n], length)
            t += dt
            history.append((length, n))
            chunk.append(('I', length, n))
        elif k == 'O':
            require(length <= len(history), 'missing history')
            op = ('O', n, history[-length:], extra)
            (x,), (dt,) = nested([x], *op[1:])
            t += dt
            history = []
            chunk.append(op)
            chunks.append(chunk)
            chunk = []
        else:
            require((k != 'P' or not extra) and length <= len(chunks) and not history and not chunk,
                    'invalid top-level history')
            if k == 'S':
                walk = blocksim(code, current, extra[0], charge=charge)
            remaining = N - pos if index + 1 == len(lines) else None
            x, dt = fixed(x, n, chunks[-length:], extra, k, remaining)
            t += dt
            chunks = []
            if k == 'S':
                walk = blocksim(code, current, charge=charge)
    (x,), (dt,) = walk([x], N - pos)
    t += dt
    total = deferred_marks + sum((w.count('1') * n for side in x[2:] for w, n in side))
    require(x[0] == 'Z' and t == clock and (total == marks), "halt, clock or population mismatch")
    return tstr, pstr


def verify(text, expected_table, expected_start='A', *, max_work=10_000_000, stream_tail=True):
    """Return decimal (steps, ones) on success. Limits carry no verdict.

    The CLI additionally isolates replay in a worker with a time limit.
    """
    require(isinstance(text, str) and isinstance(expected_table, str)
            and isinstance(expected_start, str), 'expected text')
    require(type(max_work) is int and max_work > 0, 'positive work budget required')
    try:
        return _verify(text, expected_table, expected_start, max_work, stream_tail)
    except (Limit, InvalidTrace):
        raise
    except (IndexError, KeyError, ValueError) as exc:
        raise InvalidTrace('malformed block trace') from exc
