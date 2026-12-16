"""Synthesize block languages and ranked return laws for a blank first visit.

All these choices are heuristic. The verifier replays from blank and checks
every case of the proposed grammar without importing this module.
"""

from .labels import INSTRUCTION, state_label


class _NoProof(Exception):
    pass


class _Budget(Exception):
    pass


def _need(condition):
    if not condition:
        raise _NoProof


def _blocks(word, b):
    for i in range(0, len(word), b):
        yield word[i:i+b]


class _Search:
    def __init__(self, table, target):
        self.goal = abs(target)
        sign = 1 if target >= 0 else -1
        self.tm = {}
        for i, row in enumerate(table.split("_")):
            for j, op in enumerate(INSTRUCTION.findall(row)):
                if op != "---" and op[2:] != "Z":
                    direction = sign if op[1] == "R" else -sign
                    self.tm[state_label(i), str(j)] = (op[0], direction, op[2:])
        self.remaining = 2_000_000
        self.cache = {}

    def charge(self):
        self.remaining -= 1
        if self.remaining < 0:
            raise _Budget

    def seeds(self, start, launch, max_steps):
        """Look for short left edges at a forward-facing head."""
        n = max_steps if launch is None else launch
        i = low = n
        q = start
        stop = n + self.goal
        tape = bytearray(b"0") * (stop+1)
        found = {}
        forward = True
        for t in range(n+1):
            if i == stop:
                return t, ()
            if launch is None:
                probe = forward and 1 <= i-low <= 32 and len(found) < 4096
            else:
                probe = t == launch
            if probe and stop-i <= 4096:
                left = tape[low:i].decode("ascii").lstrip("0")
                key = q, left, (stop-i) % 12
                if left and key not in found:
                    found[key] = t, q, left, tape[i:stop].decode("ascii")
            if t == n:
                break
            command = self.tm.get((q, chr(tape[i])))
            if not command:
                return None, ()
            symbol, delta, q = command
            tape[i] = ord(symbol)
            forward = delta > 0
            i += delta
            if i < low:
                low = i
        return None, found.values()

    def strip(self, w, i):
        key = self.q, w, i
        self.charge()
        if key not in self.cache:
            a = list(w)
            q = self.q
            self.cache[key] = None
            for _ in range(512):
                self.charge()
                if not 0 <= i < len(a):
                    break
                op = self.tm.get((q, a[i]))
                if not op:
                    break
                a[i], d, q = op
                i += d
                if not 0 <= i < len(a):
                    if q == self.q:
                        self.cache[key] = (i < 0, "".join(a))
                    break
            if len(self.cache) > 32768:
                raise _Budget
        return self.cache[key]

    def turns(self, stem, block):
        """Infer a wall transition from a single repeated symbol and a turn."""
        b = self.b
        rev = self.strip(block, b-1)
        if not rev or not rev[0]:
            return
        for pad in range(3):
            word = "0" * (b*pad) + stem
            turned = self.strip(word, len(word)-1)
            if not turned or turned[0]:
                continue
            v = turned[1]
            for carry in range(min(len(v)//b, 2) + 1):
                split = len(v) - carry*b
                guard = v[split:]
                out = self.strip(guard + rev[1], len(guard))
                if out and not out[0] and out[1][b:] == guard:
                    yield pad, carry, v[:split], out[1][:b], guard

    def orbits(self, stem, block, path=(), seeds=()):
        if len(path) >= 6:
            return
        seeds = seeds + ((stem, block),)
        for pad, carry, front, out, guard in self.turns(stem, block):
            row = stem, block, pad, carry
            for j, (head, symbol) in enumerate(seeds):
                extra = (len(front) - len(head)) // self.b
                if out == symbol and extra >= 0 and front == head + symbol*extra:
                    yield path + ((*row, j, guard),)
                    break
            else:
                if len(front) <= 4*self.b:
                    following = path + ((*row, len(seeds), guard),)
                    yield from self.orbits(front, out, following, seeds)

    def hypotheses(self, left):
        b = self.b
        left = "0" * (-len(left) % b) + left
        for i in range(0, min(len(left), b*5), b):
            block = left[i:i+b]
            power = 1
            while left.startswith(block, i+power*b):
                power += 1
            suffix = left[i+power*b:]
            if power > 4096 or len(suffix) > b*256:
                continue
            for orbit in self.orbits(left[:i], block):
                yield orbit, power, suffix
                # Prefer the shortest closing turn for this split.
                break

    def build(self, t, left, right):
        b = self.b
        # An ordinary pass must leave its own block in the cut state.
        for token in _blocks(right[:-12*b], b):
            if not self.strip(token, 0):
                return None
        for orbit, count, suffix in self.hypotheses(left):
            for tail in range(min(12, len(right)//b), -1, -1):
                word = right[len(right)-tail*b:]
                turns = 0
                while word and turns < 12:
                    r = self.strip(word, 0)
                    if not r:
                        break
                    if not r[0]:
                        word = ""
                        break
                    turns += 1
                    word = r[1]
                if word:
                    continue
                try:
                    grammar = _Grammar(self, orbit)
                    edges, laws = grammar.close(suffix, right[:len(right)-tail*b], turns)
                except _NoProof:
                    continue
                walls = [list(record[:5]) for record in orbit]
                return ["rank", t, b, count, suffix, tail, walls, edges, laws]
        return None

    def search(self, start, launch, width, max_steps):
        when, checkpoints = self.seeds(start, launch, max_steps)
        if when is not None:
            return ["literal", when]
        for t, self.q, left, right in checkpoints:
            for self.b in ((width,) if width is not None else (1, 2, 3, 4)):
                if len(right) % self.b:
                    continue
                result = self.build(t, left, right)
                if result:
                    return result
        return None


class _Grammar:
    """Saturate requested postconditions, then rank same-width dependencies."""

    def __init__(self, engine, orbit):
        self.b = engine.b
        self.strip = engine.strip
        self.charge = engine.charge
        self.walls = {f"W{i}": row for i, row in enumerate(orbit)}
        self.discount = set()
        for _, _, _, _, j, guard in orbit:
            if guard:
                self.discount.add((f"W{j}", guard[:self.b]))
        self.edges = {}
        self.pred = {}
        self.requests = {}
        self.deps = {}

    def push(self, src, word):
        cost = 0
        for token in _blocks(word, self.b):
            if src in self.walls and token == self.walls[src][1]:
                continue
            weight = int((src, token) not in self.discount)
            self.edges[src, token] = weight
            self.pred.setdefault(token, set()).add((src, weight))
            _need(len(self.edges) <= 256 and len(self.pred) + len(self.walls) <= 64)
            src, cost = token, cost+weight
        return src, cost

    def ask(self, src, op):
        self.charge()
        result = self.requests.setdefault((src, op), set())
        _need(len(self.requests) <= 256)
        return result.copy()

    def rule(self, node, op):
        post = set()

        def finish(src, word, offset):
            dest, cost = self.push(src, word)
            _need(offset + cost <= int(bool(op)))
            post.add(dest)

        def call(src, action, off):
            if off == 0:
                self.deps.setdefault((node, op), set()).add((src, action))
            return self.ask(src, action)

        def branch(src, token, pos, off):
            event = self.strip(token, pos)
            _need(event)
            back, output = event
            if not back:
                finish(src, output, off)
            elif src in self.walls or self.strip(src, self.b-1):
                _need(off+1 <= int(bool(op)))
                for next_node in call(src, "", off):
                    post.update(call(next_node, output, off))
            else:
                extra = self.strip(src + output, self.b-1)
                _need(extra and not extra[0] and src in self.pred)
                for prev, weight in sorted(self.pred[src]):
                    finish(prev, extra[1], off-weight)

        if op:
            branch(node, op, 0, 0)
        elif node in self.walls:
            j, output = self.walls[node][-2:]
            finish(f"W{j}", output, 0)
        else:
            _need(node in self.pred)
            for src, weight in sorted(self.pred[node]):
                branch(src, node, self.b-1, -weight)
        return post

    def close(self, suffix, right, turns):
        start, _ = self.push("W0", suffix)
        actions = list(_blocks(right, self.b)) + [""]*turns

        def size():
            return len(self.edges), len(self.requests), sum(map(len, self.requests.values()))

        for _ in range(96):
            before = size()
            current = {start}
            for action in actions:
                if not current:
                    break
                current = set().union(*(self.ask(s, action) for s in sorted(current)))
            for src, op in sorted(self.requests):
                self.requests[src, op].update(self.rule(src, op))
            if before == size():
                break
        else:
            raise _NoProof
        _need(current and all(self.requests.values()))

        todo = set(self.requests)
        phases = {}
        while todo:
            ready = {k for k in todo if not todo.intersection(self.deps.get(k, ()))}
            _need(ready)
            for key in sorted(ready):
                phases[key] = len(phases)
            todo -= ready
        rules = [[s, op, phases[s, op], sorted(post)]
                 for (s, op), post in sorted(self.requests.items())]
        edges = [[s, token, weight] for (s, token), weight in sorted(self.edges.items())]
        return edges, rules


def propose(table, target, start, launch, width, max_steps):
    try:
        return _Search(table, target).search(start, launch, width, max_steps)
    except _Budget:
        return None
