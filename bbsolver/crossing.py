"""Check finite edge insertions and inductive returns by independent replay."""

from itertools import accumulate

from .labels import HALT, dest_label
from .sync import MAX_STEPS, Run, _bounded, _same

KIND = "bbsolver.crossing.v1"
SYMBOL_KIND = "bbsolver.crossing.v2"
MAX_CUTS = 4
GOALS = ("local", "grow")
VIEWS = ("all", "suffix", "prefix")


def _limits(run, begin, end, goal):
    if type(run) is not Run or type(goal) is not str or goal not in GOALS:
        raise ValueError("expected a Run and local or grow")
    _bounded(begin, 0, MAX_STEPS - 1, "begin")
    _bounded(end, begin + 1, MAX_STEPS, "end")
    return run._parse("")


def _replay(parsed, begin, end):
    table, state, initial, _ = parsed
    marks, pos = initial.copy(), 0
    edges = {}
    for t in range(end):
        if state == HALT or (op := table[state][marks.get(pos, 0)]) is None:
            raise ValueError(f"no live move at {t}")
        if t == begin:
            first = (state, pos, marks.copy())
            low = high = pos
        w, d, state = op
        if t >= begin:
            low, high = min(low, pos), max(high, pos)
            edges.setdefault(max(pos, pos + d), []).append((d, state))
        if w:
            marks[pos] = w
        else:
            marks.pop(pos, None)
        pos += d
    return first, (state, pos, marks), edges, low, high + 1


def _snapshot(q, h, marks, binary):
    a, b = min(marks, default=0), max(marks, default=-1)
    word = "".join(str(marks.get(i, 0)) for i in range(a, b + 1))
    if binary:
        return dict(state=dest_label(q), head=h, left=a, bits=word, ones=len(marks))
    return dict(state=dest_label(q), head=h, left=a, word=word, ones=word.count("1"),
                nonblank=len(marks))


def _expanded(marks, cuts, n, head):
    """All nonblank symbols relative to the moved head, n extra copies per cut."""
    result = {}
    for p, symbol in marks.items():
        x = p - head
        for a, b in cuts:
            if p < a:
                break
            if p < b:
                for i in range(n):
                    result[x + i * (b - a)] = symbol
            x += n * (b - a)
        result[x] = symbol
    return result


def _induct(first, last, cuts, low, high, view, left0, left1):
    q, h, before = first
    r, k, after = last
    if q != r:
        raise ValueError("different control states")
    sums = list(accumulate((b - a for a, b in cuts), initial=0))
    # Only forget an exterior that no return can read again.
    d = k - h - left0
    if view != "all" and left0 != left1:
        raise ValueError("changing head shift needs a full tape")
    if view == "suffix":
        if d < 0:
            raise ValueError("left boundary retreats")
        lower = min(low, cuts[0][0] - d)
        before = {p: s for p, s in before.items() if p >= lower}
        after = {p: s for p, s in after.items() if p >= lower + d}
    if view == "prefix":
        d += sums[-1]
        if d > 0:
            raise ValueError("right boundary retreats")
        upper = max(high, cuts[-1][1] - d)
        before = {p: s for p, s in before.items() if p < upper}
        after = {p: s for p, s in after.items() if p < upper + d}
    # In Q(X), the sum of symbol * X^position relative to the head is a linear
    # combination of (X^s)^n for the exponents below. Vandermonde gives rank
    # len(exponents). Compare coefficients exactly, never evaluating X numerically.
    exponents = {s - left for s in sums for left in (left0, left1)}
    for n in range(len(exponents)):
        if (_expanded(before, cuts, n + 1, h + (n + 1) * left0)
                != _expanded(after, cuts, n, k + n * left1)):
            raise ValueError(f"return mismatch at n={n}")


def certify(run: Run, begin: int, end: int, cuts: list, *, goal: str, view="all") -> dict:
    """Replay a proposed segment. Cuts are absolute half-open intervals."""
    parsed = _limits(run, begin, end, goal)
    if type(view) is not str or view not in VIEWS or (goal == "local" and view != "all"):
        raise ValueError("invalid comparison domain")
    if type(cuts) is not list or not 1 <= len(cuts) <= MAX_CUTS:
        raise ValueError(f"supply 1..{MAX_CUTS} cuts")
    floor = -end
    for pair in cuts:
        if type(pair) is not list or len(pair) != 2:
            raise ValueError("expected pairs of edge coordinates")
        a, b = pair
        _bounded(a, floor, end, "left edge")
        _bounded(b, a + 1, end, "right edge")
        floor = b
    first, last, edges, low, high = _replay(parsed, begin, end)
    binary = len(parsed[0][0]) == 2
    effects = []
    for a, b in cuts:
        if any(a <= h < b for _, h, _ in (first, last)):
            raise ValueError("cut contains an endpoint head")
        if a not in edges or edges[a] != edges.get(b):
            raise ValueError("missing or unequal crossing histories")
        # Each transition crosses one edge. Duplicate [a,b) in that edge list.
        cost = sum(len(edges.get(i, ())) for i in range(a, b))
        heads = [b - a if h >= b else 0 for _, h, _ in (first, last)]
        counts = [sum(a <= p < b and s == 1 for p, s in marks.items())
                  for _, _, marks in (first, last)]
        effect = dict(cost=cost, heads=heads, ones=counts)
        if not binary:
            effect["nonblank"] = [sum(a <= p < b for p in marks) for _, _, marks in (first, last)]
        effects.append(effect)
    status = "LOCAL_CROSSING"
    if goal == "grow":
        shifts = [sum(e["heads"][i] for e in effects) for i in (0, 1)]
        _induct(first, last, cuts, low, high, view, *shifts)
        status = "NH_PREPARED" if run.ones or run.cells else "NH_CROSSING"
    return dict(kind=KIND if binary else SYMBOL_KIND, status=status, run=run._spec(), begin=begin, end=end,
                cuts=[p.copy() for p in cuts], goal=goal, view=view, reads=[low, high],
                first=_snapshot(*first, binary), last=_snapshot(*last, binary), effects=effects)


def check(run: Run, receipt: dict, *, goal: str) -> dict:
    """Recompute every field. A local lemma cannot satisfy a grow request."""
    if (type(receipt) is not dict or receipt.get("kind") not in (KIND, SYMBOL_KIND)
            or receipt.get("goal") != goal):
        raise ValueError("wrong receipt kind or goal")
    expected = certify(run, receipt.get("begin"), receipt.get("end"),
                       receipt.get("cuts"), goal=goal, view=receipt.get("view"))
    if not _same(receipt, expected):
        raise ValueError("crossing receipt differs from replay")
    return expected


def milestone(run: Run, receipt: dict, n: int) -> dict:
    """Exact time, head and whole-tape population after n proven transfers."""
    if type(n) is not int or n < 0:
        raise ValueError("expected a nonnegative iteration count")
    proof = check(run, receipt, goal="grow")
    first, last = proof["first"], proof["last"]
    pairs = n * (n - 1) // 2

    def measure(name, key):
        slope = sum(e[key][1] - e[key][0] for e in proof["effects"])
        return first[name] + n * (last[name] - first[name]) + pairs * slope

    cost = n * (proof["end"] - proof["begin"]) + pairs * sum(e["cost"] for e in proof["effects"])
    result = dict(time=proof["begin"] + cost, state=first["state"],
                  head=measure("head", "heads"), ones=measure("ones", "ones"))
    if "nonblank" in first:
        result["nonblank"] = measure("nonblank", "nonblank")
    return result
