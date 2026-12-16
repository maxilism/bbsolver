"""Replay a frontier certificate without invoking any search code.

The prefix uses physical-order strings. For the proposed period, two stacks
follow the scanned cell. Reaching the boundary of the unknown suffix fails.
"""

from __future__ import annotations

from functools import lru_cache

from ..api import Machine
from ..labels import dest_label, state_label
from .model import VERSION, Bounds, Result, read_table

_FIELDS = frozenset(
    "version table start width actions time population state side marker period shift gain".split()
)


class _Reject(Exception):
    pass


def _require(test, reason):
    if not test:
        raise _Reject(reason)


def _integer(x, lo, hi, name):
    _require(type(x) is int and lo <= x <= hi, name)


def _rules(source):
    try:
        text, machine = read_table(source)
    except ValueError as error:
        raise _Reject("table") from error
    rules = {}
    for index, row in enumerate(machine.table):
        state = state_label(index)
        for symbol, step in enumerate(row):
            if step is None:
                token = ("-", "-", "-")
            else:
                write, move, target = step
                token = (str(write), "R" if move == 1 else "L", dest_label(target))
            rules[state, str(symbol)] = token
    return text, rules


def _state(rules, state):
    _require(type(state) is str and (state, "0") in rules, "state")


def _params(rules, state, side, marker, period, limits):
    _state(rules, state)
    _require(type(side) is str and side in ("L", "R"), "side")
    _require(
        type(marker) is str
        and len(marker) <= limits.max_marker
        and all((state, digit) in rules for digit in marker),
        "marker",
    )
    _integer(period, 1, limits.max_period, "period")


def _period(rules, state, side, marker, period):
    # Beyond 'front' the tape is blank. Beyond 'back' it is arbitrary.
    front, back = [], list(reversed(marker))
    q, scan, shift = state, "0", 0
    for _ in range(period):
        write, move, q = rules[q, scan]
        _require(q not in ("-", "Z"), "period_stops")
        if move == side:
            back.append(write)
            scan = front.pop() if front else "0"
            shift += 1
        else:
            _require(back, "suffix_reached")
            front.append(write)
            scan = back.pop()
            shift -= 1
    _require(q == state and shift > 0, "no_outward_return")
    _require(scan == "0" and front.count("0") == len(front), "exterior_changed")
    _require(
        len(back) == shift + len(marker) and back[shift:] == list(reversed(marker)), "marker_changed"
    )
    return {
        "side": side,
        "state": state,
        "period": period,
        "shift": shift,
        "gain": shift - back[:shift].count("0"),
    }


def check_local(
    table: str | Machine,
    state: str,
    side: str,
    marker: str,
    period: int,
    *,
    bounds: Bounds = Bounds(),
) -> Result:
    """Check a local translation only. The scanned frontier blank is implicit."""
    try:
        _, rules = _rules(table)
        _params(rules, state, side, marker, period, bounds)
        _require(period <= bounds.max_work, "work_limit")
        details = _period(rules, state, side, marker, period)
    except _Reject as error:
        return Result("REJECTED", str(error))
    return Result("LOCAL_ONLY", "prefix_unchecked", details=details)


def _prefix(rules, c, bounds):
    width = c["width"]
    work = bounds.max_work - c["period"]
    _require(work >= 0, "work_limit")

    @lru_cache(maxsize=32768)
    def cross(q, direction, word):
        nonlocal work
        cells = list(word)
        head = 0 if direction == "R" else width - 1
        for cost in range(1, bounds.max_crossing + 1):
            work -= 1
            _require(work >= 0, "work_limit")
            b, move, q = rules[q, cells[head]]
            _require(q not in ("Z", "-"), "prefix_stops")
            cells[head] = b
            head += 1 if move == "R" else -1
            if head == width or head < 0:
                return q, move, "".join(cells), cost
        raise _Reject("crossing_limit")

    stacks = {"L": [], "R": []}
    blank = "0" * width
    q, direction, elapsed = c["start"], "R", 0
    for _ in range(c["actions"]):
        src = stacks[direction]
        word, n = src[-1] if src else (blank, 1)
        new_q, move, result, time = cross(q, direction, word)
        # The other equal words ahead cannot affect a crossing confined
        # to this word. Reuse it only on identical control and heading.
        count = n if (q, direction) == (new_q, move) else 1
        if src:
            if n > count:
                src[-1] = word, n - count
            else:
                src.pop()
        dst = stacks["L" if move == "R" else "R"]
        if dst and dst[-1][0] == result:
            dst[-1] = result, dst[-1][1] + count
        elif dst or result != blank:
            dst.append((result, count))
        q, direction = new_q, move
        elapsed += count * time
    cross.cache_clear()

    pop = sum(n * (width - word.count("0")) for side in stacks.values() for word, n in side)
    _require((elapsed, pop, q) == (c["time"], c["population"], c["state"]), "prefix_measurements")
    # On a completely blank initial tape the two entry conventions agree.
    if c["actions"] == 0:
        direction = c["side"]
    _require(direction == c["side"] and not stacks[direction], "not_frontier")
    target = c["marker"]
    missing = len(target)
    reverse = direction == "R"
    marker = []
    for word, n in reversed(stacks["L" if reverse else "R"]):
        if not missing:
            break
        word = word[::-1] if reverse else word
        part = (word * min(n, (missing + width - 1) // width))[:missing]
        marker.append(part)
        missing -= len(part)
    _require("".join(marker) + "0" * missing == target, "prefix_marker")


def check(
    table: str | Machine, start: str, certificate: dict, *, bounds: Bounds = Bounds()
) -> Result:
    """Bind the witness to an exact table and start. Reject invalid or over-budget claims."""
    try:
        text, rules = _rules(table)
        _state(rules, start)
        _require(
            type(certificate) is dict
            and len(certificate) == len(_FIELDS)
            and all(type(key) is str for key in certificate)
            and frozenset(certificate) == _FIELDS,
            "schema",
        )
        c = certificate.copy()
        _require(
            all(type(c[name]) is str for name in ("version", "table", "start"))
            and (c["version"], c["table"], c["start"]) == (VERSION, text, start),
            "identity",
        )
        _params(rules, c["state"], c["side"], c["marker"], c["period"], bounds)
        _integer(c["width"], 1, 64, "width")
        _integer(c["actions"], 0, bounds.max_actions, "actions")
        _integer(c["time"], 0, (1 << 63) - 1, "time")
        _integer(c["population"], 0, c["time"], "population")
        _integer(c["shift"], 1, c["period"], "shift")
        _integer(c["gain"], 0, c["shift"], "gain")
        _prefix(rules, c, bounds)
        measured = _period(rules, c["state"], c["side"], c["marker"], c["period"])
        _require((c["shift"], c["gain"]) == (measured["shift"], measured["gain"]), "period_measurements")
    except _Reject as error:
        return Result("REJECTED", str(error))
    return Result("NH_FRONTIER", "blank_and_period_checked", certificate=c)
