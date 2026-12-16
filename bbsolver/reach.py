"""A first live visit to a signed position, by literal or ranked block replay."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Literal

from . import Machine
from .labels import state_index, state_label

__all__ = ["ReachResult", "check", "discover"]

MAX_BYTES = 128 * 1024
DEFAULT_STEPS = 2_500_000
MAX_STEPS = 5_000_000


@dataclass(frozen=True, slots=True)
class ReachResult:
    """An inductive proof establishes finite arrival without giving its time."""

    verdict: Literal["ARRIVED", "UNKNOWN", "REJECTED"]
    reason: str
    kind: Literal["literal", "rank"] | None = None
    head: int | None = None
    state: str | None = None
    read: int | None = None
    next_kind: Literal["live", "halt", "undefined"] | None = None
    steps: int | None = None
    behind: str | None = None
    launch_steps: int | None = None
    launch_head: int | None = None
    width: int | None = None
    certificate: str | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return dict(verdict=self.verdict, reason=self.reason, kind=self.kind,
                    head=self.head, state=self.state, read=self.read, next_kind=self.next_kind,
                    steps=self.steps, behind=self.behind, launch_steps=self.launch_steps,
                    launch_head=self.launch_head, width=self.width,
                    sha256=hashlib.sha256(self.certificate.encode("ascii")).hexdigest()
                    if self.certificate else None)


def _require(test, message):
    if not test:
        raise ValueError(message)


def _number(x, lo, hi):
    _require(type(x) is int and lo <= x <= hi, "integer outside accepted limits")
    return x


def _array(x, lo, hi=None):
    _require(type(x) is list and lo <= len(x) <= (lo if hi is None else hi), "wrong array shape")
    return x


def _validate(table, target, start, max_steps):
    _require(type(table) is str and 6 <= len(table) <= 65536 and table.isascii()
             and table[0] in "0123456789-", "expected compact table")
    machine = Machine.from_text(table)
    _require(machine.to_text(compact=True) == table, "expected compact table with 2..10 symbols")
    _require(type(start) is str and len(start) <= 6 and state_index(start) < machine.states,
             "expected a live start state")
    _number(target, -MAX_STEPS, MAX_STEPS)
    _number(max_steps, 0, MAX_STEPS)
    return machine


def _encode(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n"


def _decode(data):
    def integer(s):
        _require(len(s) <= 8, "integer too large")
        return int(s)

    def invalid(_):
        raise ValueError("unexpected JSON type")

    _require(type(data) is str and len(data) <= MAX_BYTES and data.isascii(), "invalid receipt size")
    row = json.loads(data, parse_int=integer, parse_float=invalid, parse_constant=invalid,
                     object_pairs_hook=invalid)
    _require(_encode(row) == data, "expected a canonical BBREACH1 line")
    return _array(row, 6, 13)


def _prefix(machine, start, sign, goal, steps):
    """The whole prefix, including its previously blank tape, is untrusted."""
    origin = steps
    cells = bytearray(steps + goal + 1)
    state = state_index(start)
    pos = origin
    stop = origin + goal
    for _ in range(steps):
        _require(pos < stop, "earlier arrival")
        move = machine.table[state][cells[pos]]
        _require(move is not None and move[2] >= 0, "non-live prefix")
        cells[pos], delta, state = move
        pos += sign * delta
    return cells, pos, state


def _digits(cells):
    return "".join(map(str, cells))


class _Induction:
    """Prove return and one-block advance for every word allowed by the graph.

    Each stack starts with a wall followed by ordinary pushes. W0, W1, ...
    name walls. An ordinary node is the literal top block. Width is the sum
    of edge weights. A law's phase breaks ties at equal width.
    """

    def __init__(self, machine, sign, state, width, walls, edges, laws):
        self.machine = machine
        self.sign = sign
        self.state = state
        self.b = _number(width, 1, 4)
        self.cache = {}
        _array(walls, 1, 8)
        self.walls = {}
        for i, row in enumerate(walls):
            stem, block, pad, carry, dest = _array(row, 5)
            self.word(stem, 0, 8)
            self.word(block)
            _number(pad, 0, 4)
            _number(carry, 0, 2)
            _number(dest, 0, len(walls)-1)
            self.walls[f"W{i}"] = stem, block, pad, carry, f"W{dest}"

        self.returns = {}
        for node, wall in self.walls.items():
            self.returns[node] = self.wall_return(*wall)

        self.edges = {}
        self.parents = {}
        for row in _array(edges, 0, 256):
            src, token, weight = _array(row, 3)
            self.word(token)
            _require(type(src) is str and (src, token) not in self.edges, "invalid or duplicate push")
            _number(weight, 0, 1)
            _require(not self.absorbs(src, token), "cannot override a wall absorption")
            self.edges[src, token] = weight
            self.parents.setdefault(token, []).append((src, weight))

        # Every possible decomposition of a non-wall word must participate
        # in the proof. No precondition may be discharged by an empty case.
        self.nodes = set(self.walls)
        while True:
            before = len(self.nodes)
            self.nodes.update(t for s, t in self.edges if s in self.nodes)
            _require(len(self.nodes) <= 64, "too many stack nodes")
            if len(self.nodes) == before:
                break
        _require(all(s in self.nodes for s, _ in self.edges), "disconnected push")
        self.laws = {}
        for row in _array(laws, 0, 256):
            node, op, phase, outputs = _array(row, 4)
            _require(type(node) is str and node in self.nodes, "unknown source")
            self.word(op, 0, 1)
            _number(phase, 0, 255)
            _array(outputs, 1, 64)
            _require(all(type(s) is str and s in self.nodes for s in outputs), "unknown output")
            _require(len(set(outputs)) == len(outputs) and (node, op) not in self.laws,
                     "duplicate law or output")
            self.laws[node, op] = phase, frozenset(outputs)
        for key, (phase, outputs) in self.laws.items():
            self.obligation(*key, phase, outputs)

    def word(self, w, low=1, high=1):
        _require(type(w) is str and self.b*low <= len(w) <= self.b*high and len(w) % self.b == 0
                 and all(c in "0123456789"[:self.machine.symbols] for c in w),
                 "invalid block word")

    def exit(self, w, entry, left=None):
        """First exit with the cut state, reading only this known strip."""
        _require(0 <= entry < len(w), "unknown strip entry")
        key = w, entry
        if key not in self.cache:
            tape = bytearray(map(int, w))
            q, pos = self.state, entry
            for _ in range(512):
                action = self.machine.table[q][tape[pos]]
                _require(action is not None and action[2] >= 0, "halt in strip")
                tape[pos], step, q = action
                pos += step * self.sign
                if not 0 <= pos < len(w):
                    _require(q == self.state, "wrong exit state")
                    self.cache[key] = (pos < 0, _digits(tape))
                    break
            else:
                raise ValueError("strip exceeded bound")
        side, result = self.cache[key]
        _require(left is None or side == left, "wrong exit direction")
        return side, result

    def wall_return(self, stem, block, pad, carry, dest):
        # From stem block^k, k >= 1, sweep k copies left, turn using fresh
        # blanks, then carry the same short word across each converted copy.
        _, flipped = self.exit(block, self.b-1, True)
        padded = "0" * (self.b * pad) + stem
        _, turned = self.exit(padded, len(padded)-1, False)
        split = len(turned) - self.b * carry
        _require(split >= 0, "unavailable carry")
        front, guard = turned[:split], turned[split:]
        _, output = self.exit(guard + flipped, len(guard), False)
        target, repeat = self.walls[dest][:2]
        _require(output == repeat + guard, "carry not restored")
        extra = len(front) - len(target)
        _require(extra >= 0 and front == target + repeat * (extra // self.b),
                 "unproved wall transition")
        return dest, guard

    def absorbs(self, node, token):
        return node in self.walls and self.walls[node][1] == token

    def push(self, node, w):
        cost = 0
        for i in range(0, len(w), self.b):
            token = w[i:i+self.b]
            if not self.absorbs(node, token):
                _require((node, token) in self.edges, "missing ordinary push")
                cost += self.edges[node, token]
                node = token
        return node, cost

    def obligation(self, node, op, phase, outputs):
        # Return ("") preserves the width bound. Pass (a block) may add one.
        allowance = int(bool(op))

        def finish(src, word, offset):
            dest, added = self.push(src, word)
            _require(offset + added <= allowance and dest in outputs, "false stack postcondition")

        def call(src, action, offset):
            _require((src, action) in self.laws, "absent recursive law")
            rank, post = self.laws[src, action]
            _require(offset < 0 or (offset == 0 and rank < phase), "no strict rank decrease")
            return post

        def handle(src, token, entry, offset):
            left, image = self.exit(token, entry)
            if not left:
                finish(src, image, offset)
                return
            if (src, "") in self.laws:
                # A return uses no right cells and cannot increase width.
                # The pass then consumes the emitted block at that same bound.
                _require(offset + 1 <= allowance, "pass could exceed width bound")
                for middle in call(src, "", offset):
                    _require(call(middle, image, offset) <= outputs, "missing pass outcome")
            else:
                # No assumed behavior on an arbitrary predecessor. Expose
                # exactly one more known ordinary block in every possible case.
                _require(src in self.parents, "cannot expose a wall as an ordinary token")
                _, full = self.exit(src + image, self.b-1, False)
                for parent, weight in self.parents[src]:
                    finish(parent, full, offset-weight)

        if op:
            handle(node, op, 0, 0)
        elif node in self.walls:
            dest, suffix = self.returns[node]
            finish(dest, suffix, 0)
        else:
            _require(node in self.parents, "missing predecessor cases")
            for src, weight in self.parents[node]:
                handle(src, node, self.b-1, -weight)

    def scan(self, cells, pos, goal, power, suffix, tail):
        """Use the checked contracts below the target, then exit exactly there."""
        b = self.b
        _number(power, 1, 4096)
        self.word(suffix, 0, 256)
        stem, token = self.walls["W0"][:2]
        left = stem + token * power + suffix
        start = pos - len(left)
        expected = bytearray(map(int, left))
        if start < 0:
            _require(not any(expected[:-start]), "unreached nonblank cell")
            expected = expected[-start:]
            start = 0
        _require(not any(cells[:start]) and cells[start:pos] == expected,
                 "stack does not match blank replay")
        length = goal-pos
        _require(0 < length <= 4096 and length % b == 0, "unaligned target")
        _number(tail, 0, min(length // b, 12))
        nodes = {self.push("W0", suffix)[0]}

        def use(op):
            post = set()
            for src in nodes:
                _require((src, op) in self.laws, "unproved step in final scan")
                post.update(self.laws[src, op][1])
            return post

        final = goal-b*tail
        for i in range(pos, final, b):
            nodes = use(_digits(cells[i:i+b]))
        if not tail:
            return ""
        w = _digits(cells[final:goal])
        for _ in range(12):
            back, w = self.exit(w, 0)
            if not back:
                return w
            nodes = use("")
        raise ValueError("unfinished terminal strip")


def check(
    table: str, certificate: str, target: int, start: str = "A", *,
    max_steps: int = DEFAULT_STEPS,
) -> ReachResult:
    """Verify a BBREACH1 proof from blank. max_steps bounds literal launch replay."""
    machine = _validate(table, target, start, max_steps)
    try:
        row = _decode(certificate)
        tag, source, initial, bound, kind, steps = row[:6]
        _require(type(bound) is int and (tag, source, initial, bound) ==
                 ("BBREACH1", table, start, target), "wrong table, start or target")
        _require(kind in ("literal", "rank"), "unknown proof type")
        _array(row, 6 if kind == "literal" else 13)
        _number(steps, 0, MAX_STEPS)
        if steps > max_steps:
            return ReachResult("UNKNOWN", "literal prefix exceeds replay budget")
        sign = -1 if target < 0 else 1
        cells, pos, state = _prefix(machine, start, sign, abs(target), steps)
        goal = steps + abs(target)
        if kind == "literal":
            _require(pos == goal, "target not reached")
            behind = _digits(cells[max(pos-64, 0):pos])
            timing = dict(steps=steps)
        else:
            _require(pos < goal, "ranked launch must strictly precede target")
            width, power, suffix, tail, walls, edges, laws = row[6:]
            proof = _Induction(machine, sign, state, width, walls, edges, laws)
            behind = proof.scan(cells, pos, goal, power, suffix, tail)
            timing = dict(launch_steps=steps, launch_head=sign*(pos-steps), width=width)
        command = machine.table[state][0]
        next_kind = "undefined" if command is None else "halt" if command[2] < 0 else "live"
        return ReachResult("ARRIVED", "checked first live arrival", kind, target, state_label(state),
                           0, next_kind, behind=behind, certificate=certificate, **timing)
    except (ValueError, RecursionError):
        return ReachResult("REJECTED", "invalid receipt or first-arrival proof")


def discover(
    table: str, target: int, start: str = "A", *,
    launch: int | None = None, width: int | None = None, max_steps: int = DEFAULT_STEPS,
) -> ReachResult:
    """Try literal replay, then infer a finite grammar for a ranked proof."""
    _validate(table, target, start, max_steps)
    if launch is not None:
        _number(launch, 0, max_steps)
    if width is not None:
        _number(width, 1, 4)
    from ._reach_search import propose
    proposal = propose(table, target, start, launch, width, max_steps)
    if proposal is not None:
        certificate = _encode(["BBREACH1", table, start, target, *proposal])
        result = check(table, certificate, target, start, max_steps=max_steps)
        if result.verdict == "ARRIVED":
            return result
    return ReachResult("UNKNOWN", "no checked arrival within the search limits")
