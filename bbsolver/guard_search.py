"""Propose sparse delayed conditions. Only guard.check accepts a receipt."""

from __future__ import annotations

from collections import deque
from itertools import combinations

from .guard import (
    DEFAULT_NODES, KIND, MAX_DELAY, MAX_OFFSET, MAX_STEPS, MAX_WINDOWS,
    _collisions, _default_radius, _inputs, _integer, _Replay, _window_count, check,
)
from .labels import HALT, state_label


def _windows(table, start, radius):
    """Flood the finite graph, forgetting the departing edge at every step."""
    size = _window_count(table, radius)
    symbols = len(table[0])
    if symbols == 2:
        return _binary_windows(table, start, radius, size)

    center = symbols**radius
    # Mark bits in mutable rows. Replacing a large integer for each new
    # window would make the flood quadratic in the number of windows.
    rows = [bytearray((size+7)//8) for _ in table]
    rows[start][:] = ((1 << size) - 1).to_bytes(len(rows[start]), "little")
    queue = deque((start, i) for i in range(size))
    while queue:
        q, i = queue.popleft()
        read = (i // center) % symbols
        op = table[q][read]
        if op is None or op[2] == HALT:
            continue
        write, move, dest = op
        i += (write-read)*center
        if move == 1:
            shifted, stride = (i*symbols) % size, 1
        else:
            shifted, stride = i // symbols, size // symbols
        for edge in range(symbols):
            j = shifted + edge*stride
            byte, offset = divmod(j, 8)
            bit = 1 << offset
            if not rows[dest][byte] & bit:
                rows[dest][byte] |= bit
                queue.append((dest, j))
    return [format(int.from_bytes(row, "little"), "x") for row in rows]


def _binary_windows(table, start, radius, size):
    center = 1 << radius
    masks = [0] * len(table)
    masks[start] = (1 << size) - 1
    queue = deque((start, i) for i in range(size))
    while queue:
        q, i = queue.popleft()
        op = table[q][int(bool(i & center))]
        if op is None or op[2] == HALT:
            continue
        write, move, dest = op
        i = (i | center) if write else (i & ~center)
        if move == 1:
            shifted, entering = (i << 1) & (size-1), 1
        else:
            shifted, entering = i >> 1, size >> 1
        for j in (shifted, shifted | entering):
            bit = 1 << j
            if not masks[dest] & bit:
                masks[dest] |= bit
                queue.append((dest, j))
    return [format(mask, "x") for mask in masks]


def _sites(table, source, lo, hi):
    """Carry only forced symbols. Stop as soon as the scanned cell is unknown."""
    q, cells = source
    for delay in range(1, hi+1):
        op = table[q][cells[0]]
        if op is None or op[2] == HALT:
            return
        write, move, q = op
        cells = {k-move: (v if k else write) for k, v in cells.items()}
        if 0 not in cells:
            return
        if delay >= lo:
            yield delay, q, cells


def _events(sites, radius, max_extra):
    # Prefer few cells, then a small radius, then an early observation.
    for count in range(max_extra+1):
        for extent in (range(1, radius+1) if count else [0]):
            for delay, q, cells in sites:
                pool = sorted(k for k in cells if 0 < abs(k) <= extent)
                for extra in combinations(pool, count):
                    if count and max(map(abs, extra)) != extent:
                        continue
                    yield delay, (q, {k: cells[k] for k in (0, *extra)})


def _render(q, cells):
    def word(lo, hi):
        return "".join(str(cells.get(k, "?")) for k in range(lo, hi))
    return f"{state_label(q)}:{word(min(cells), 0)}[{cells[0]}]{word(1, max(cells)+1)}"


def discover(code, start, target, *, delay=None, max_delay=None, radius=None,
             event_radius=3, max_extra=2, blank_steps=2048, max_nodes=DEFAULT_NODES):
    """Return a replayed receipt, or None if this proposal family missed.

    Specify delay for one exact offset, or max_delay for a range starting
    at one. The default searches through eight moves. The default window
    radius is two or the largest smaller radius that fits the bitmap cap.
    """
    if delay is not None and max_delay is not None:
        raise ValueError("set only one of delay and max_delay")
    lo = 1 if delay is None else _integer(delay, 1, MAX_DELAY, "delay")
    hi = delay if delay is not None else (8 if max_delay is None else max_delay)
    _integer(hi, 1, MAX_DELAY, "max_delay")
    _integer(max_nodes, 1, 10_000_000, "max_nodes")
    _integer(event_radius, 0, MAX_OFFSET, "event_radius")
    _integer(max_extra, 0, 4, "max_extra")
    _integer(blank_steps, 0, MAX_STEPS, "blank_steps")
    table, initial, source = _inputs(code, start, target)
    if radius is None:
        radius = _default_radius(table, 2, MAX_WINDOWS)
    rows = _windows(table, initial, radius)
    replay = _Replay(table, initial, source, radius, rows, max_nodes)
    sites = list(_sites(table, source, lo, hi))
    for t, event in _events(sites, event_radius, max_extra):
        if replay.proves(event, t):
            receipt = dict(kind=KIND, table=code, start=start, target=target,
                           event=_render(*event), delay=t, windows=rows, radius=radius,
                           blank_steps=blank_steps,
                           collisions=_collisions(table, initial, event, blank_steps))
            check(code, start, target, receipt, max_nodes=max_nodes)
            return receipt
    return None
