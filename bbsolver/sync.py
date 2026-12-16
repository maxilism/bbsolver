"""Independent replay of finite landmark matches and same-table blank joins.

The witness records two clocks at every selected visit. Replay compares every
marked cell directly, allowing a translation by the difference in head positions.
No search code or assumption about the next sweep is used.
"""

from collections import deque
from dataclasses import dataclass
import re

from .labels import HALT, STATE_PATTERN, state_index, state_label
from .machine import parse_table

KIND = "bbsolver.sync.v1"
SYMBOL_KIND = "bbsolver.sync.v2"
GROUP_KIND = "bbsolver.sync.group.v1"
MAX_JOIN_CLOCK = 4096
MAX_JOIN_REPLAY = 1_000_000
MAX_STEPS = 100_000
MAX_COUNT = 1024
SITES = ("left", "right", "zero", "one", "any", *"0123456789")


def _bounded(value, lower, upper, name):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{name} must be an integer in {lower}..{upper}")


@dataclass(frozen=True)
class Run:
    """Start at zero. Supply either one positions or (position, symbol) pairs."""

    table: str
    start: str = "A"
    ones: tuple[int, ...] = ()
    cells: tuple[tuple[int, int], ...] = ()

    def _parse(self, states):
        if (type(self.table) is not str or not 6 <= len(self.table) <= 65536
                or not self.table.isascii() or self.table[0] not in "-0123456789"):
            raise ValueError("expected a compact table within 64 KiB")
        table = parse_table(self.table)
        if (type(self.start) is not str or len(self.start) > 6 or state_index(self.start) >= len(table)
                or any(len(s) > 6 or state_index(s) >= len(table) for s in states)):
            raise ValueError("start or landmark state outside table")
        if (type(self.ones) is not tuple or type(self.cells) is not tuple or self.ones and self.cells
                or len(self.ones) + len(self.cells) > 1024):
            raise ValueError("supply either ones or cells, at most 1024 marks")
        marks = {}
        floor = -8192
        for entry in self.cells or tuple((p, 1) for p in self.ones):
            if type(entry) is not tuple or len(entry) != 2:
                raise ValueError("expected a (position, symbol) tuple")
            offset, symbol = entry
            _bounded(offset, floor, 8192, "initial mark in increasing order")
            _bounded(symbol, 1, len(table[0])-1, "nonblank symbol")
            marks[offset] = symbol
            floor = offset + 1
        return table, state_index(self.start), marks, states

    def _spec(self):
        # The two CLI spellings of a tape containing only ones have the
        # same semantics. Retain the v1 tape representation for those.
        if any(s != 1 for _, s in self.cells):
            tape = dict(cells=[list(row) for row in self.cells])
        else:
            tape = dict(ones=list(self.ones) or [p for p, _ in self.cells])
        return dict(table=self.table, start=self.start, **tape,
                    input="prepared" if self.ones or self.cells else "blank")


@dataclass(frozen=True)
class Task:
    """Match consecutive selected visits, optionally after a candidate startup."""

    reference: Run
    candidate: Run
    states: str
    count: int
    site: str = "left"
    from_step: int = 0
    seek: bool = False
    absolute: bool = False

    def _parse(self):
        _bounded(self.count, 1, MAX_COUNT, "count")
        _bounded(self.from_step, 0, MAX_STEPS, "from_step")
        if type(self.site) is not str or self.site not in SITES:
            raise ValueError("invalid landmark site")
        if type(self.seek) is not bool or type(self.absolute) is not bool:
            raise ValueError("seek and absolute must be boolean")
        if type(self.reference) is not Run or type(self.candidate) is not Run:
            raise ValueError("expected two runs")
        if type(self.states) is not str or len(self.states) > 131072 or self.states.count(":") != 1:
            raise ValueError("supply paired state lists such as E:A or AB:CD")

        def labels(text):
            names = tuple(re.findall(STATE_PATTERN, text))
            if "".join(names) != text:
                raise ValueError("invalid state list")
            return names

        a, b = map(labels, self.states.split(":"))
        if not a or not len(a) == len(b) == len(set(a)) == len(set(b)):
            raise ValueError("state lists must be nonempty, equal in length and one-to-one")
        runs = self.reference._parse(a), self.candidate._parse(b)
        if self.site.isdigit() and any(int(self.site) >= len(t[0][0]) for t in runs):
            raise ValueError("site symbol outside table")
        return runs

    def _spec(self):
        return dict(reference=self.reference._spec(), candidate=self.candidate._spec(),
                    states=self.states, count=self.count, site=self.site, from_step=self.from_step,
                    seek=self.seek, absolute=self.absolute)


def _same(actual, expected):
    """JSON equality with strict types, including integer, float and bool."""
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return actual.keys() == expected.keys() and all(_same(actual[k], v) for k, v in expected.items())
    if type(expected) is list:
        return len(actual) == len(expected) and all(_same(a, b) for a, b in zip(actual, expected))
    return actual == expected


def _visits(run, site, lower, upper):
    """Yield the live map of nonblank cells. Consume it before advancing."""
    table, q, initial, states = run
    marks = initial.copy()
    selected = None if states is None else set(map(state_index, states))
    digit = int(site) if site.isdigit() else {"zero": 0, "one": 1}.get(site)
    head = 0
    left = sum(x < head for x in marks)
    for t in range(upper + 1):
        symbol = marks.get(head, 0)
        if (t >= lower and (selected is None or q in selected) and
                (site == "any" or symbol == digit
                 or site == "left" and not symbol and left == 0
                 or site == "right" and not symbol and left == len(marks))):
            yield t, head, state_label(q), marks
        instruction = table[q][symbol]
        if instruction is None or t == upper:
            return
        write, move, q = instruction
        if write:
            marks[head] = write
        else:
            marks.pop(head, None)
        head += move
        if q == HALT:
            return
        # Maintain the number of marks strictly left of the head in O(1).
        left += int(write != 0) if move == 1 else -int(head in marks)


def _translated(marks, other, shift):
    return (len(marks) == len(other)
            and all(other.get(p + shift) == s for p, s in marks.items()))


def check(task: Task, receipt: dict) -> dict:
    """Verify all selected visits through the two endpoints, or raise ValueError."""
    reference, candidate = task._parse()
    fields = {"kind", "task", "rows", "final"}
    kind = SYMBOL_KIND if max(len(reference[0][0]), len(candidate[0][0])) > 2 else KIND
    if type(receipt) is not dict or set(receipt) != fields or receipt["kind"] != kind:
        raise ValueError(f"expected a {kind} receipt")
    if not _same(receipt["task"], task._spec()):
        raise ValueError("runs or landmark requirements mismatch")
    rows = receipt["rows"]
    if type(rows) is not list or len(rows) != task.count:
        raise ValueError("wrong number of matched visits")
    for row in rows:
        if type(row) is not list or len(row) != 6:
            raise ValueError("expected two clocks, two heads, reference state and population")
        for t in row[:2]:
            _bounded(t, 0, MAX_STEPS, "clock")
    a = _visits(reference, task.site, task.from_step, rows[-1][0])
    b = _visits(candidate, task.site, rows[0][1] if task.seek else 0, rows[-1][1])
    mapping = dict(zip(reference[3], candidate[3]))
    for i, row in enumerate(rows, 1):
        x, y = next(a, None), next(b, None)
        if x is None or y is None:
            raise ValueError(f"missing landmark at pair {i}")
        t, h, q, marks = x
        u, k, r, other = y
        if not _same(row, [t, u, h, k, q, len(marks)]):
            raise ValueError(f"incorrect or skipped visit at pair {i}")
        if mapping[q] != r or (task.absolute and h != k):
            raise ValueError(f"state or head mismatch at pair {i}")
        if not _translated(marks, other, k - h):
            raise ValueError(f"full tape mismatch at pair {i}")
    lo, hi = min(marks, default=h), max(marks, default=h-1)
    word = "".join(str(marks.get(i, 0)) for i in range(lo, hi+1))
    if not _same(receipt["final"], [lo-h, word]):
        raise ValueError("incorrect final word or offset")
    return dict(status="MATCHED_LANDMARKS", **task._spec(), first=rows[0], last=rows[-1],
                final=receipt["final"])


def _group_inputs(code, starts):
    table = Run(code)._parse(())[0]
    if starts is None:
        starts = [state_label(i) for i in range(len(table))]
    elif type(starts) is not list or not 1 <= len(starts) <= len(table):
        raise ValueError("supply a nonempty list of starts")
    if any(type(s) is not str or len(s) > 6 or state_index(s) >= len(table) for s in starts):
        raise ValueError("start outside the table")
    if len(set(starts)) != len(starts):
        raise ValueError("duplicate start")
    return table, starts


def _join_rows(names, graph):
    """Orient the forest from the first requested member of each component."""
    rows = [None] * len(names)
    for root, label in enumerate(names):
        if rows[root] is not None:
            continue
        rows[root] = [label, label, 0, 0, 0, 0]
        todo = deque([(root, -1)])
        while todo:
            i, prev = todo.popleft()
            _, _, cut, _, dt, dx = rows[i]
            for j, a, b, shift, edge in graph[i]:
                if edge == prev:
                    continue
                if rows[j] is not None:
                    raise ValueError("cyclic join graph")
                # On the root's clock, i is known from cut onward and
                # reaches this new link at a - dt. Require both bounds.
                t = max(cut, a - dt)
                delta = dt + b - a
                rows[j] = [names[j], label, t, t + delta, delta, dx + shift]
                todo.append((j, edge))
    return rows


def check_group(code: str, starts: list[str] | None, receipt: dict) -> dict:
    """Replay same-table joins from blank. None selects all live states in order.

    Each row is [member, representative, root cut, member cut, dt, dx].
    From the root cut onward add dt and dx to its clock and coordinates.
    Separate components make no claim about each other.
    """
    table, names = _group_inputs(code, starts)
    n = len(names)
    if (type(receipt) is not dict or set(receipt) != {"kind", "table", "starts", "links"}
            or receipt["kind"] != GROUP_KIND or receipt["table"] != code
            or not _same(receipt["starts"], names)):
        raise ValueError("group task mismatch")
    links = receipt["links"]
    if type(links) is not list or not 1 <= len(links) < n:
        raise ValueError("need one or more joins in a forest")
    moves = 0
    for edge in links:
        if type(edge) is not list or len(edge) != 4:
            raise ValueError("join needs two indices and two clocks")
        i, a, j, b = edge
        for x in (i, j):
            _bounded(x, 0, n - 1, "start index")
        for t in (a, b):
            _bounded(t, 0, MAX_JOIN_CLOCK, "clock")
        moves += a + b
    if moves > MAX_JOIN_REPLAY:
        raise ValueError("too many replay steps")

    def at(index, clock):
        run = table, state_index(names[index]), {}, None
        visit = next(_visits(run, "any", clock, clock), None)
        if visit is None:
            raise ValueError("join after last live read")
        return visit

    graph = [[] for _ in names]
    for k, (i, a, j, b) in enumerate(links):
        _, x, q, left = at(i, a)
        _, y, r, right = at(j, b)
        if q != r or not _translated(left, right, y - x):
            raise ValueError("state or full tape mismatch")
        graph[i].append((j, a, b, y - x, k))
        graph[j].append((i, b, a, x - y, k))
    return dict(status="JOINED_STARTS", table=code, rows=_join_rows(names, graph), replay=moves)
