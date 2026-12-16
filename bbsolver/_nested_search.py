"""Bounded proposals for NEST1. No clocks, population claims or verdicts.

This scanner uses integer words, with digit zero at the low end. It spots
recurring layouts and tries a linear fit to two flat programs.
An independent digit-string replay in nested.py decides whether to accept.
"""

from .labels import INSTRUCTION, state_label

_MAX_PERIOD = 4


class _Miss(Exception):
    """An attempted recurrence did not work."""


class _Exhausted(Exception):
    """Speculative work uses the same monotone budget as the main path."""


class _Runs:
    def __init__(self, state, side=1, left=None, right=None):
        self.state = state
        self.side = side
        self.words = [left or [], right or []]

    def copy(self):
        left, right = self.words
        return _Runs(self.state, self.side, left.copy(), right.copy())

    def key(self):
        return self.state, self.side, tuple(tuple((w, n == 1) for w, n in stack)
                                            for stack in self.words)

    def change(self, end):
        if (self.state, self.side) != (end.state, end.side):
            raise _Miss
        delta = []
        for a, b in zip(self.words, end.words):
            if len(a) != len(b):
                raise _Miss
            for (w, x), (v, y) in zip(a, b):
                if w != v:
                    raise _Miss
                delta.append(y - x)
        return tuple(delta)

    def move(self, delta, count):
        differences = iter(delta)
        out = _Runs(self.state, self.side)
        for src, dst in zip(self.words, out.words):
            for w, n in src:
                size = n + next(differences) * count
                if not 1 <= size <= 1 << 45:
                    raise _Miss
                dst.append((w, size))
        return out

    def bounds(self, other, minimum):
        # Stop before any shrinking run disappears. A final guard can
        # become false earlier, so also try one or two fewer copies.
        lengths = (n for stack in self.words for _, n in stack)
        n = min(((x - 1) // -dx for x, dx in zip(lengths, self.change(other)) if dx < 0),
                default=0)
        return range(n, max(n - 3, minimum - 1), -1)


def _fit(program, i, j):
    """A second copy of the same program supplies each inner stride."""
    if not 1 <= j - i == len(program) - j <= 256:
        return None
    body = []
    for a, b in zip(program[i:j], program[j:]):
        if len(a) != len(b) or len(a) > 2 or a[0] != b[0]:
            return None
        body.append(a if len(a) == 1 else [*a, b[1] - a[1]])
    return body if any(len(op) == 3 for op in body) else None


def _merge(program):
    """Plain actions were separated only to remember possible cuts."""
    out = []
    for op in program:
        if len(op) == 1 and out and len(out[-1]) == 1:
            out[-1] = [out[-1][0] + op[0]]
        else:
            out.append(op)
    return out


class _Scan:
    def __init__(self, table, width, actions, probes):
        self.rules = {state_label(i): INSTRUCTION.findall(row)
                      for i, row in enumerate(table.split("_"))}
        self.bits = (len(self.rules["A"]) - 1).bit_length()
        self.mask = (1 << self.bits) - 1
        self.width = width
        self.actions = actions
        self.probes = probes
        self.cache = {}

    def strip(self, q, side, word):
        index = 0 if side else self.width - 1
        for _ in range(200_000):
            if self.probes == 0:
                raise _Exhausted
            self.probes -= 1
            shift = self.bits * index
            symbol = (word >> shift) & self.mask
            rule = self.rules[q][symbol]
            if rule == "---" or rule[2:] == "Z":
                return None
            word ^= (symbol ^ int(rule[0])) << shift
            index += 1 if rule[1] == "R" else -1
            q = rule[2:]
            if not 0 <= index < self.width:
                return q, int(index >= self.width), word
        raise _Exhausted

    def step(self, a):
        if self.actions == 0:
            raise _Exhausted
        self.actions -= 1
        src = a.words[a.side]
        word, count = src[-1] if src else (0, 1)
        key = a.state, a.side, word
        if key not in self.cache:
            if len(self.cache) >= 32768:
                self.cache.clear()
            self.cache[key] = self.strip(*key)
        result = self.cache[key]
        if result is None:
            return None
        q, side, out = result
        uniform = (q, side) == (a.state, a.side)
        if not src and uniform:
            raise _Miss
        branch = 0 if not src else 1 if uniform else 2 if count == 1 else 3
        if src:
            src.pop()
            if not uniform and count > 1:
                src.append((word, count - 1))
        qty = count if uniform else 1
        dst = a.words[1 - side]
        if dst and dst[-1][0] == out:
            qty += dst.pop()[1]
        if qty > 1 << 45 or len(dst) >= 131072:
            raise _Miss
        if dst or out:
            dst.append((out, qty))
        a.state, a.side = q, side
        return branch

    def trial(self, a, span):
        decisions = bytearray()
        for _ in range(span):
            branch = self.step(a)
            if branch is None:
                raise _Miss
            decisions.append(branch)
        return decisions

    def repeat(self, a, span, count):
        if not 1 <= count <= 1 << 45 or sum(map(len, a.words)) > 64:
            raise _Miss
        end = a.copy()
        trace = self.trial(end, span)
        delta = a.change(end)
        last = a.move(delta, count - 1)
        end = last.copy()
        if self.trial(end, span) != trace or last.change(end) != delta:
            raise _Miss
        return end, (trace, delta)

    def trial_body(self, a, body, index):
        cur = a.copy()
        log = []
        for op in body:
            if len(op) == 1:
                log.append(self.trial(cur, op[0]))
            else:
                cur, entry = self.repeat(cur, op[0], op[1] + index * op[2])
                log.append(entry)
        return cur, log

    def extend(self, history, a, program, prefix):
        # A layout can recur before a whole cycle is complete. For example,
        # an alternating scan can leave different tails on odd and even passes.
        for period in range(1, len(history) // 2 + 1):
            base, i = history[-2 * period]
            middle, j = history[-period]
            body = _fit(program, i, j)
            if not body:
                continue
            delta = base.change(middle)
            if delta != middle.change(a):
                continue
            # For a longer cycle, aim to save work even after observing
            # two copies and sampling two more during the trial.
            counts = base.bounds(middle, 3 if period == 1 else 5)
            # With no shrinking run there is no natural last pass. Try a
            # single finite checkpoint only for an expanding live prefix.
            growing = (prefix and any(delta) and min(delta) >= 0
                       and any(len(op) == 3 and op[2] > 0 for op in body))
            if growing:
                counts = (1 << 30,)
            elif not counts:
                # A consistent short period with no room for an outer
                # repeat is common on endless sweeps. Skip its multiples.
                break
            for copies in counts:
                try:
                    first, trace = self.trial_body(base, body, 0)
                    last = base.move(delta, copies - 1)
                    end, final = self.trial_body(last, body, copies - 1)
                    if final == trace and base.change(first) == last.change(end) == delta:
                        program[i:] = [["N", copies, body]]
                        return end, growing
                except _Miss:
                    continue
        return None, False

    def scan(self, start, prefix=False):
        a = _Runs(start)
        program = self.program = []
        recent = {}
        fronts = {}
        last_flat = 0
        self.plain = 0
        threshold = self.actions - 2048
        across_blanks = False

        def flush():
            if self.plain:
                program.append([self.plain])
                self.plain = 0
            recent.clear()

        while len(program) < 65536:
            if not across_blanks and self.actions <= threshold:
                # No outer match so far. Preserve the tape and budgets, but
                # seek outer cuts after flat records instead of at fresh cells.
                across_blanks = True
                fronts.clear()
            if sum(map(len, a.words)) > 64:
                recent.clear()
                fronts.clear()
            else:
                shape = a.key()
                if ((not across_blanks and not a.words[a.side]) or
                        (across_blanks and not self.plain and program and len(program[-1]) == 2)):
                    flush()
                    history = fronts.setdefault(shape, [])
                    # Group consecutive visits that are equally spaced in
                    # program records. Their action counts can still vary.
                    if len(history) >= 2:
                        previous = history[-1][1]
                        if previous - history[-2][1] != len(program) - previous:
                            del history[:-1]
                    if len(history) >= 2 and last_flat > history[0][1]:
                        end, checkpoint = self.extend(history, a, program, prefix)
                        if checkpoint:
                            return _merge(program)
                        if end is not None:
                            threshold = -1  # keep the successful cut policy
                            a = end
                            last_flat = 0
                            fronts.clear()
                            continue
                    if len(history) == 2 * _MAX_PERIOD:
                        del history[0]
                    history.append((a.copy(), len(program)))
                    if len(fronts) >= 512:
                        fronts.clear()
                if shape in recent:
                    before, where = recent[shape]
                    span = self.plain - where
                    for copies in before.bounds(a, 2):
                        try:
                            a, _ = self.repeat(before, span, copies)
                        except _Miss:
                            continue
                        self.plain = where
                        flush()
                        program.append([span, copies])
                        last_flat = len(program)
                        break
                    if not recent:
                        continue
                if self.plain >= 1024:
                    flush()
                recent[shape] = a.copy(), self.plain
            if self.step(a) is None:
                if not prefix:
                    self.plain += 1
                flush()
                return _merge(program)
            self.plain += 1
        return None


def propose(table, start, width, max_actions, max_steps):
    """Return an untrusted program. Both undefined policies stop on the same read."""
    try:
        return _Scan(table, width, max_actions, max_steps).scan(start)
    except (_Miss, _Exhausted):
        return None


def propose_prefix(table, start, width, max_actions, max_steps):
    """Retain only completed live actions, even on a speculative work cutoff."""
    scan = _Scan(table, width, max_actions, max_steps)
    try:
        scan.scan(start, prefix=True)
    except (_Miss, _Exhausted):
        pass
    if scan.plain:
        scan.program.append([scan.plain])
    return _merge(scan.program)
