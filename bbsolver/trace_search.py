"""Bounded proposal generator for block traces.

The search propagates count differences through packed-word transitions.
Only a successful replay by block_trace can certify a proposed halt.
"""
from functools import lru_cache


def tab(m):
    return {(chr(65 + i), b): (int(r[b * 3]), 1 if r[b * 3 + 1] == 'R' else -1, r[b * 3 + 2]) for i, r in enumerate(m.split('_')) for b in (0, 1)}


def block(m, w):
    """Memoized literal crossings for one width. A local limit abandons this attempt."""
    t = tab(m)
    limit = min(200000, len(t) // 2 * w * (1 << w))

    @lru_cache(8192)
    def run(q, d, a):
        h = w - 1 if d else 0
        for i in range(1, limit + 1):
            z, r, q = t[q, a >> h & 1]
            a = a & ~(1 << h) | z << h
            h += r
            if h < 0 or h >= w or q == 'Z':
                return (q, int(h < 0), a, i)
        raise ArithmeticError('blocked')
    return run


class TM:
    """Untrusted integer-packed simulator. Nearest run last, lower bit first."""

    def __init__(self, m, w, start):
        self.t = 0
        self.a = [[], []]
        self.q = start
        self.d = 0
        self.w = w
        self.run = block(m, w)

    def step(self):
        s = self.a[self.d]
        empty = not s
        word, k = (0, 1) if empty else s[-1]
        q, d, b, t = self.run(self.q, self.d, word)
        full = q == self.q and d == self.d
        if full and empty:
            raise ArithmeticError('escape')
        r = k if full else 1
        if s:
            if k == r:
                s.pop()
            else:
                s[-1] = (word, k - r)
        u = self.a[1 - d]
        drop = int(not u and (not b))
        merge = bool(u and u[-1][0] == b)
        if merge:
            u[-1] = (b, u[-1][1] + r)
        elif not drop:
            u.append((b, r))
        action = (self.d, 1 - d, empty, k, full, drop, merge, t)
        self.q = q
        self.d = d
        self.t += r * t
        return action

    def key(self):
        """Candidate repetition key. Include singleton status because popping is a branch."""
        return (self.q, self.d, tuple((tuple(((b, k == 1) for b, k in s)) for s in self.a)))

    def cnt(self):
        return [[k for b, k in s] for s in self.a]

    def apply(self, old, acts):
        """Propose I using the count differences from a previous visit."""
        c = self.cnt()
        diff = [[x - y for x, y in zip(s, u)] for s, u in zip(c, old)]
        a = [z.copy() for z in diff]
        base = deriv = 0
        lim = None
        for d, p, empty, k, full, drop, merge, t in acts:
            r = 0 if empty else a[d][-1]
            if full:
                m = 1
            else:
                m = 2
                if k == 1 and r != 0:
                    return
            if r < 0:
                z = (k - m) // -r
                if not z:
                    return
                lim = min(z, lim) if lim is not None else z
            v = r if full else 0
            if not empty and (full or k == 1):
                a[d].pop()
            if merge:
                a[p][-1] += v
            elif not drop:
                a[p].append(v)
            base += t * (k if full else 1)
            deriv += t * v
        if a != diff:
            return
        if lim is None:
            raise ArithmeticError('infinite')
        if lim <= 1:
            return
        for d, s in enumerate(self.a):
            for j, (b, n) in enumerate(s):
                k = n + lim * diff[d][j]
                require(k > 0)
                s[j] = (b, k)
        self.t += base * lim + deriv * lim * (lim + 1) // 2
        return lim


class Reject(Exception):
    pass


def require(k):
    if not k:
        raise Reject


def _advance(machine, displacement, n):
    # A rejected candidate must leave the simulator untouched.
    updated = []
    for side, changes in zip(machine.a, displacement):
        result = [(word, k + n * d) for (word, k), d in zip(side, changes)]
        require(len(result) == len(side) and all(k > 0 for _, k in result))
        updated.append(result)
    require(len(updated) == 2)
    machine.a = updated


def delta(c, old):
    return [[x - y for x, y in zip(s, u)] for s, u in zip(c, old)]


def applyv(a, step):
    d, p, empty, k, full, drop, merge, t = step
    v = 0 if empty else a[d][-1]
    if not empty and (full or k == 1):
        a[d].pop()
    pval = v if full else 0
    if merge:
        a[p][-1] += pval
    elif not drop:
        a[p].append(pval)
    return (v, t * pval)


def guard(k, full):
    if full:
        return k - 1
    if k == 1:
        return None
    return k - 2


def _reuse(counts, rule):
    """Instantiate a learned I body when its growing runs restart.

    The stored actions describe copy zero. TM.apply and Outer.inner both
    start the skipped copies at one, so translate the actions back one
    displacement after checking the first real copy's guards.
    """
    old, change, actions = rule
    offset = delta(counts, old)
    # Avoid switching to a different phase halfway through a period.
    if any(v for side, slopes in zip(offset, change)
           for v, d in zip(side, slopes) if d > 0):
        return None
    shift = [side.copy() for side in offset]
    step = [side.copy() for side in change]
    result = []
    for x in actions:
        v, _ = applyv(shift, x)
        w, _ = applyv(step, x)
        k = x[3] + v
        if x[4]:
            if k < 1:
                return None
        elif x[3] == 1:
            if v or w:
                return None
        elif k < 2 or k - w < 2:
            return None
        result.append((*x[:3], k - w, *x[4:]))
    if shift != offset:
        return None
    return delta(counts, change), result


class Outer:
    """Lift inner repetitions with sloping counts. Track quadratic costs in binomial basis."""

    def __init__(self):
        self.bound = None
        self.coeff = []
        self.a = self.b = self.c = 0

    def check(self, k, d):
        if k is None:
            require(not d)
            return
        require(k >= 0)
        if d < 0:
            L = k // -d
            require(L > 0)
            if self.bound is None or L < self.bound:
                self.bound = L

    def act(self, s, x):
        k = x[3]
        full = x[4]
        v, cost = applyv(s, x)
        self.check(guard(k, full), v)
        self.a += x[-1] * (k if full else 1)
        self.b += cost

    def inner(self, s, entry):
        actions, ds, n = entry
        a = [p.copy() for p in s]
        b = [p.copy() for p in ds]
        g = []
        lim = []
        orig = dy = dz = 0
        for x in actions:
            v, t = applyv(a, x)
            w, u = applyv(b, x)
            k = guard(x[3], x[4])
            orig += x[-1] * (x[3] if x[4] else 1)
            dy += t
            dz += u
            if k is None:
                require(not v and (not w))
                continue
            if w < 0 and k + n * w >= 0 and (k + (n + 1) * w < 0):
                if v % w == 0:
                    lim.append(-v // w)
            g.append((k, v, w))
        require(a == s and b == ds and lim)
        m = min(lim)
        self.coeff.append(m)
        self.check(n - 1, m)
        for k, v, w in g:
            if w < 0:
                self.check(k + n * w, v + m * w)
            else:
                self.check(k + w, v)
        for q, r in zip(s, ds):
            for i, e in enumerate(r):
                q[i] += m * e

        def cost(y):
            z = n + m * y
            return z * (orig + y * dy) + dz * z * (z + 1) // 2
        self.a += cost(0)
        self.b += cost(1) - cost(0)
        self.c += cost(2) - 2 * cost(1) + cost(0)

    def prove(self, m, old, actions):
        c = m.cnt()
        d = delta(c, old)
        s = [q.copy() for q in d]
        for x in actions:
            if len(x) == 3:
                self.inner(s, x)
            else:
                self.act(s, x)
        require(s == d)
        n = self.bound
        if n is None:
            raise ArithmeticError('infinite outer')
        require(n >= 2)
        _advance(m, d, n)
        m.t += self.a * n + self.b * n * (n + 1) // 2 + self.c * n * (n + 1) * (n - 1) // 6
        return n


class CTop(Outer):
    """Try a third index with sloping bounds on both nested levels."""

    def __init__(self):
        super().__init__()
        self.cubic = 0

    def cascade(self, s, body, dy, Y, moves):
        ss = [v.copy() for v in s]
        y = [v.copy() for v in dy]
        broad = []
        lim = []

        def edge(k, u, v):
            if k is None:
                require(not u and (not v))
                return
            self.check(k + v, u)
            if v < 0 and k + v * Y >= 0 and (k + v * (Y + 1) < 0) and (u % v == 0):
                lim.append(-u // v)
            broad.append((k, u, v))
        count = len(moves)
        idx = 0
        plain = ds = dycost = 0
        terms = []
        for x in body:
            if len(x) == 3:
                ac, h, n = x
                m = moves[idx]
                b = self.coeff[-count + idx]
                idx += 1
                aa = [v.copy() for v in ss]
                hh = [v.copy() for v in h]
                yy = [v.copy() for v in y]
                edge(n - 1, b, m)
                orig = tx = ty = tz = 0
                for a in ac:
                    u, t = applyv(aa, a)
                    tx += t
                    v, t = applyv(yy, a)
                    ty += t
                    w, t = applyv(hh, a)
                    tz += t
                    orig += a[-1] * (a[3] if a[4] else 1)
                    k = guard(a[3], a[4])
                    if k is None:
                        require(not u and (not v) and (not w))
                    else:
                        edge(k + w, u, v)
                        edge(k + w * n, u + w * b, v + w * m)
                require(aa == ss and yy == y and (hh == h))
                for a, d in zip(y, h):
                    for i, q in enumerate(d):
                        a[i] += m * q
                for a, d in zip(ss, h):
                    for i, q in enumerate(d):
                        a[i] += b * q
                terms.append((orig, tx, ty, tz, n, b, m))
            else:
                u, t = applyv(ss, x)
                ds += t
                v, t = applyv(y, x)
                dycost += t
                edge(guard(x[3], x[4]), u, v)
                plain += x[-1] * (x[3] if x[4] else 1)
        require(ss == s and y == dy)
        a = min(lim) if lim else 0
        self.check(Y - 1, a)
        for k, u, v in broad:
            self.check(k + Y * v, u + a * v)
        self.coeff.append(a)
        for z, d in zip(s, dy):
            for i, q in enumerate(d):
                z[i] += a * q

        def cost(j):
            repeat = Y + a * j

            def single(i):
                t = plain + ds * j + dycost * i
                for orig, tx, ty, tz, n, b, m in terms:
                    count = n + b * j + m * i
                    t += count * (orig + tx * j + ty * i) + tz * count * (count + 1) // 2
                return t
            x, y, z = (single(1), single(2), single(3))
            return repeat * x + repeat * (repeat - 1) // 2 * (y - x) + repeat * (repeat - 1) * (repeat - 2) // 6 * (x - 2 * y + z)
        p, q, r, t = map(cost, range(4))
        self.a += p
        self.b += q - p
        self.c += r - 2 * q + p
        self.cubic += t - 3 * r + 3 * q - p

    def prove3(self, m, old, segments, t):
        d = delta(m.cnt(), old)
        s = [v.copy() for v in d]
        for plain, body, dy, Y, moves in segments:
            for x in plain:
                if len(x) == 3:
                    self.inner(s, x)
                else:
                    self.act(s, x)
            self.cascade(s, body, dy, Y, moves)
        require(s == d)
        n = self.bound
        if n is None:
            raise ArithmeticError('infinite top')
        require(n >= 2)
        require(self.a == m.t - t)
        _advance(m, d, n)
        m.t += self.a * n + self.b * n * (n + 1) // 2 + self.c * n * (n + 1) * (n - 1) // 6 + self.cubic * n * (n + 1) * (n - 1) * (n - 2) // 24
        return n


def triple(m, steps, events, early, width=50, oldmax=6, *, tails=None, reuse=False):
    """Search three finite histories. Only the explicit tails policy can propose S."""
    rules = {}
    hist = {}
    acts = []
    out = []
    outer = {}
    jumps = deep = 0
    seg = []
    upper = {}
    top = 0
    for i in range(steps):
        if m.q == 'Z' or (early and i > 0 and (i % 1024 == 0) and early(m, i)):
            return (i, jumps, deep, top)
        if tails is not None:
            if tails.terminal:
                m.step()
                continue
            if tails.prepare(m, width):
                hist, acts, out, outer, seg, upper = {}, [], [], {}, [], {}
        if len(m.a[0]) + len(m.a[1]) <= width:
            z = m.key()
            p = hist.get(z)
            c = m.cnt()
            hist[z] = (len(acts), c)
            candidate = (p[1], acts[p[0]:]) if p else None
            if rules and not p and z in rules:
                candidate = _reuse(c, rules[z])
            if candidate:
                old, ac = candidate
                n = m.apply(old, ac)
                if n:
                    change = delta(c, old)
                    # Short loops cost more to adapt than to rediscover.
                    if reuse and p and 5 <= len(ac) <= 256:
                        if len(rules) >= 64:
                            rules.pop(next(iter(rules)))
                        rules[z] = (old, change, ac)
                    jumps += 1
                    events.append(('I', i, len(ac), n))
                    out.extend(acts)
                    acts = []
                    hist = {}
                    out.append((ac, change, n))
                    z = m.key()
                    c = m.cnt()
                    for pos, old in outer.get(z, [])[::-1]:
                        try:
                            model = Outer()
                            u = model.prove(m, old, out[pos:])
                        except Reject:
                            continue
                        events.append(('O', i, len(out) - pos, u, *model.coeff))
                        deep += 1
                        seg.append((out, out[pos:], delta(c, old), u, model.coeff))
                        out = []
                        outer = {}
                        key = m.key()
                        for k, c0, t0 in upper.get(key, [])[::-1]:
                            try:
                                parent = CTop()
                                reps = parent.prove3(m, c0, seg[k:], t0)
                            except Reject:
                                continue
                            if any(parent.coeff):
                                events.append(('C', i, len(seg) - k, reps, *parent.coeff))
                            else:
                                events.append(('P', i, len(seg) - k, reps))
                            top += 1
                            seg = []
                            upper = {}
                            break
                        else:
                            if tails is not None and tails.emit(m, seg, events, i):
                                seg, upper = [], {}
                                break
                            lst = upper.setdefault(key, [])
                            lst.append((len(seg), m.cnt(), m.t))
                            if len(lst) > 16:
                                lst.pop(0)
                        if len(seg) > 80:
                            seg = []
                            upper = {}
                        break
                    else:
                        a = outer.setdefault(z, [])
                        a.append((len(out), c))
                        if len(a) > oldmax:
                            a.pop(0)
        if len(acts) > 5000:
            acts = []
            hist = {}
            out = []
            outer = {}
            seg = []
            upper = {}
        if len(out) > 5000:
            out = []
            outer = {}
            seg = []
            upper = {}
        acts.append(m.step())
        if tails is not None:
            tails.observe(m, acts[-1])
    return (steps, jumps, deep, top)


def expand(m, table, new):
    """Repack the tape at a larger width, preserving the gap."""
    w = m.w
    require(new % w == 0)
    r = new // w
    stacks = []
    for d, side in enumerate(m.a):
        out = []
        x = u = 0

        def push(y, n):
            if out and out[-1][0] == y:
                out[-1] = (y, out[-1][1] + n)
            else:
                out.append((y, n))
        for b, k in reversed(side):
            pair = ((1 << new) - 1) // ((1 << w) - 1) * b
            if u:
                n = min(k, r - u)
                partial = pair & (1 << n * w) - 1
                x |= partial << (r - u - n if d else u) * w
                k -= n
                u += n
                if u == r:
                    push(x, 1)
                    x = u = 0
            if k >= r:
                push(pair, k // r)
                k %= r
            if k > 0:
                require(not u)
                x = (pair & (1 << k * w) - 1) << (r - k if d else 0) * w
                u = k
        if x:
            push(x, 1)
        if out and (not out[-1][0]):
            out.pop()
        stacks.append(out[::-1])
    m.a = stacks
    m.w = new
    m.run = block(table, new)


def motif(side, w):
    """Guess a wider alignment from repeated runs. This never enters the proof."""
    if len(side) < 16:
        return (0, 0)
    best = (0, 0)
    for k in sorted({0, max(len(side) - 100, 0), max(len(side) // 2 - 50, 0)}):
        s = side[k:k + 100]
        for p in range(2, min(1 + len(s) // 2, 1 + 960 // w, 42)):
            n = 0
            for i in range(p, len(s)):
                n = n + 1 if s[i] == s[i - p] else 0
                if n >= max(6, p) and n > best[0]:
                    z = w * sum((t[1] for t in s[i - p + 1:i + 1]))
                    if z <= 960:
                        best = (n, z)
    return best


def _decimal(k):
    # Chunked decimal conversion leaves interpreter-wide integer limits intact.
    if k < 0:
        return '-' + _decimal(-k)
    if k.bit_length() > 27214:
        raise Reject
    chunks = []
    while k >= 10**512:
        k, suffix = divmod(k, 10**512)
        chunks.append(f'{suffix:0512d}')
    text = str(k) + ''.join(reversed(chunks))
    require(len(text) <= 8192)
    return text


def _attempt(table, start, initial, bound):
    normalized = table.replace('---', '1RZ')
    machine = TM(normalized, initial, start)
    width = initial
    position = changes = 0
    script = []

    def early(m, i):
        nonlocal proposed
        length = max(map(len, m.a))
        if length < 20:
            return False
        if i >= 2048 and changes < 6 and width <= 480:
            score, wider = max(motif(side, width) for side in m.a)
            if score >= 8 and (length >= 33 or score >= 18):
                proposed = wider
                return True
        return length >= 7500 or (length >= 800 and i >= 80000)

    while position < bound:
        proposed = None
        events = []
        count, *_ = triple(machine, bound - position, events, early, reuse=True)
        for name, pos, *args in events:
            script.append(' '.join([name, str(pos + position), *map(_decimal, args)]))
        position += count
        if machine.q == 'Z':
            marks = sum(word.bit_count() * k for side in machine.a for word, k in side)
            header = f'BBTRACE1 {table} {start} {initial} {position} {_decimal(machine.t)} {_decimal(marks)}'
            return '\n'.join([header, *script]) + '\n'
        if not proposed:
            return None
        expand(machine, normalized, proposed)
        changes += 1
        width = proposed
        script.append(f'R {position} {width}')
    return None


def propose(table, start='A', widths=(2, 6, 4), max_actions=90000):
    """Return an untrusted witness or None. The caller validates the table first."""
    for width in widths:
        try:
            result = _attempt(table, start, width, max_actions)
        except (ArithmeticError, Reject):
            continue
        if result is not None:
            return result
    return None
