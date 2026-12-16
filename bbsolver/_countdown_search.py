"""Bounded, untrusted proposal search for the BBCOUNT1 checker."""

from itertools import product

from .labels import HALT, state_label


class _Exhausted(Exception):
    pass


def _cut(word, x, y):
    tokens = []
    while len(tokens) < 512:
        if word.startswith(y):
            tokens.append("Y")
            word = word[len(y):]
        elif word.startswith(x):
            tokens.append("X")
            word = word[len(x):]
        else:
            break
    return "".join(tokens), word


def _expand(tokens, x, y):
    return "".join(x if token == "X" else y for token in tokens)


def _digit_words(alphabet, x, seeds):
    """Try observed first digits before a potentially large product search."""
    observed = set()
    if len(alphabet) > 2:
        for _, word in seeds:
            end = 0
            while word.startswith(x, end):
                end += len(x)
            # A digit may itself start with one or more copies of X.
            for offset in range(0, min(8, end+1), len(x)):
                start = end - offset
                for width in range(1, min(8, len(word)-start)+1):
                    observed.add(word[start:start+width])
        yield from sorted(observed, key=lambda w: (len(w), w))
    for width in range(1, 9):
        for cells in product(alphabet, repeat=width):
            word = "".join(cells)
            if word not in observed:
                yield word


class _Search:
    def __init__(self, work):
        self.work = work
        self.best = None
        self.score = (0, 0)

    def charge(self):
        if not self.work:
            raise _Exhausted
        self.work -= 1

    def fragment(self, word, q, pos, goal):
        """Stay strictly inside the word up to the target return."""
        tape = list(word)
        for t in range(1, 97):
            self.charge()
            if not 0 <= pos < len(tape):
                return None
            op = self.tm.get((q, tape[pos]))
            if not op:
                return None
            tape[pos], step, q = op
            pos += step
            if goal(q, pos, tape):
                return t, "".join(tape)
        return None

    def forward(self, q, word):
        return self.fragment(word, q, 0, lambda r, i, _: r == q and i == len(word))

    def backward(self, z, guard, word):
        g = len(guard)
        return self.fragment(guard + word, z, g + len(word)-1,
                             lambda r, i, a: r == z and i == g-1 and "".join(a[:g]) == guard)

    def anchors(self, states):
        """Infer X from a blank-side return that never reads the old word."""
        tried = set()
        for z in states:
            tape = ["0"] * 48
            q, i = z, 47
            for cost in range(1, 49):
                self.charge()
                if not 0 <= i < len(tape):
                    break
                op = self.tm.get((q, tape[i]))
                if not op:
                    break
                tape[i], step, q = op
                i += step
                if not 40 <= i < len(tape) or tape[:i].count("0") != i:
                    continue
                x = "".join(tape[i:])
                if not x.strip("0") or (q, z, x) in tried:
                    continue
                tried.add((q, z, x))
                fwd = self.forward(q, x)
                if not fwd:
                    continue
                fx, f = fwd
                for pad in range(min(3, len(x)) + 1):
                    zeros = "0" * pad
                    if not f.endswith(zeros):
                        break
                    rev = self.backward(z, zeros, f)
                    if rev and rev[1] == zeros + x:
                        yield [q, z, x, cost, fx, f, pad, rev[0]]
                        break

    def digits(self, anchor, seeds):
        """Infer the high digit from the return on the low digit."""
        q, z, x, _, _, f, pad, _ = anchor
        for y in _digit_words(self.alphabet, x, seeds):
            if y == x:
                continue
            fwd = self.forward(q, y)
            if not fwd:
                continue
            fy, b = fwd
            for g in range(pad, min(3, len(f), len(y)) + 1):
                guard = f[len(f)-g:]
                if not b.endswith(guard):
                    break
                rev = self.backward(z, guard, b)
                if not rev:
                    continue
                by, tape = rev
                h = tape[g:]
                if h in (x, y):
                    continue
                down = self.fragment(guard + h, q, g, lambda r, i, a:
                                     r == z and i == g-1 and "".join(a) == guard + y)
                if down:
                    yield [y, h, guard, fy, b, by, down[0]]
                    break

    def launches(self, start, anchor):
        n = 2048
        tape = ["0"] * (2*n+1)
        q, _, x = anchor[:3]
        p, i = start, n
        seeds = []
        for t in range(n):
            self.charge()
            if p == q and "".join(tape[i:i+len(x)]) == x and tape[:i].count("0") == i:
                w = "".join(tape[i+len(x):]).rstrip("0")
                seeds.append((t, w))
                if len(seeds) == 128:
                    break
            op = self.tm.get((p, tape[i]))
            if not op:
                break
            tape[i], step, p = op
            i += step
        if not seeds:
            return []
        preferred = [seeds[-1], max(seeds, key=lambda pair: len(pair[1]))]
        return list(dict.fromkeys(preferred + seeds))[:6]

    def rewrite(self, q, z, guard, x, y, word):
        tokens, rem = _cut(word, x, y)
        g = len(guard)
        for _ in range(40):
            tape = list(guard + rem + "0" * 96)
            state, pos = q, g
            seen = {}
            for t in range(1001):
                self.charge()
                if t and state == z and pos == g-1 and "".join(tape[:g]) == guard:
                    suffix = "".join(tape[g:]).rstrip("0")
                    return tokens, t, word[:len(word)-len(rem)] + suffix, None
                if not 0 <= pos < len(tape):
                    break
                op = self.tm.get((state, tape[pos]))
                if not op:
                    return tokens, t, None, ["stop", tokens, t]
                key = state, pos, "".join(tape)
                if key in seen:
                    return tokens, t, None, ["cycle", tokens, t, seen[key]]
                seen[key] = t
                if t == 1000:
                    break
                tape[pos], step, state = op
                pos += step
            if not tokens:
                break
            rem = (x if tokens[-1] == "X" else y) + rem
            tokens = tokens[:-1]
        return None

    def chain(self, info, w, max_rewrites):
        _, anchor, digits, _ = info
        q, z, x = anchor[:3]
        y, _, guard = digits[:3]
        path, previous = [], []
        depth = elapsed_transfers = 0
        for _ in range(max_rewrites):
            event = self.rewrite(q, z, guard, x, y, w)
            if not event:
                break
            tokens, dt, after, conclusion = event
            if conclusion:
                return [*info, path, conclusion]
            if len(after) > 4096:
                break
            path.append([tokens, dt])
            previous.append([w, tokens, len(_expand(tokens, x, y))])
            w = after
            p = tokens.count("Y")
            depth = max(depth, p)
            elapsed_transfers += 1 << p
            if depth and (depth, elapsed_transfers) > self.score:
                self.score = (depth, elapsed_transfers)
                self.best = [*info, path.copy(), ["prefix"]]

            # Maintain the longest common token prefix from each earlier cut.
            for j, record in enumerate(previous):
                self.charge()
                old, common, size = record
                if not tokens.startswith(common):
                    n = 0
                    while n < min(len(tokens), len(common)) and tokens[n] == common[n]:
                        n += 1
                    common = record[1] = common[:n]
                    size = record[2] = len(_expand(common, x, y))
                if len(w) < len(old) or not w.endswith(old[size:]):
                    continue
                insertion, rest = _cut(w[size:size + len(w) - len(old)], x, y)
                if not rest:
                    return [*info, path, ["loop", j, len(common), insertion]]
        return None

    def search(self, machine, start, max_rewrites):
        states = [state_label(i) for i in range(machine.states)]
        # A word on a live blank run uses only blank and live writes.
        # Increasing the tape alphabet does not change the two digit roles.
        self.alphabet = sorted({"0"} | {str(op[0]) for row in machine.table for op in row
                                      if op is not None and op[2] != HALT})
        for side in (1, -1):
            self.tm = {}
            for state, row in zip(states, machine.table):
                for symbol, op in enumerate(row):
                    if op is not None and op[2] != HALT:
                        write, move, target = op
                        self.tm[state, str(symbol)] = (str(write), side * move, states[target])
            for anchor in self.anchors(states):
                seeds = self.launches(start, anchor)
                if not seeds:
                    continue
                for digits in self.digits(anchor, seeds):
                    for t, w in seeds:
                        proposal = self.chain([side, anchor, digits, t], w, max_rewrites)
                        if proposal:
                            return proposal
        return self.best


def propose(machine, start, max_rewrites, work):
    search = _Search(work)
    try:
        return search.search(machine, start, max_rewrites)
    except _Exhausted:
        return search.best
