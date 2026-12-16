"""Bounded translated-frontier discovery, with mandatory independent replay."""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache

from ..api import Machine
from ..labels import state_index, state_label
from .checker import check
from .model import VERSION, Bounds, Result, read_table


class _Miss(Exception):
    pass


def _compile(machine, start):
    if type(start) is not str or len(start) > len(str(machine.states)) + 2:
        raise ValueError("expected a live start label")
    initial = state_index(start)
    if initial >= machine.states:
        raise ValueError("start is outside the table")
    rules = []
    for row in machine.table:
        for step in row:
            if step is None:
                rules.append((0, False, -2))
            else:
                write, move, target = step
                rules.append((write, move == 1, target))
    return rules, initial


def _probe(rules, symbols, state, right, marker, limit):
    # Coordinate zero is the scanned blank. Negative means outward
    # regardless of physical heading. Marker symbols are numeric bytes.
    cells = bytearray(limit + 1)
    cells.extend(marker)
    q, head, low, far = state, limit, limit, limit
    for i in range(1, limit + 1):
        if head >= len(cells):
            return None, i - 1
        if head > far:
            far = head
        if head < low:
            low = head
        write, go, q = rules[symbols * q + cells[head]]
        if q < 0:
            return None, i
        cells[head] = write
        head += -1 if go == right else 1
        if q == state and head < low:
            # A first visit beyond all previous cells guarantees the
            # exterior is blank. Closer returns may also work but are skipped.
            length = far - limit
            if cells[head + 1 : head + 1 + length] == marker[:length]:
                shift = limit - head
                added = shift - cells.count(0, head + 1 + length, far + 1)
                return (length, shift, added), i
    return None, limit


def _context(interior, right, width, bits, size):
    result = bytearray()
    mask = (1 << bits) - 1
    order = range((width - 1) * bits, -1, -bits) if right else range(0, width * bits, bits)
    for word, n in reversed(interior):
        missing = size - len(result)
        if not missing:
            break
        cells = bytes((word >> i) & mask for i in order)
        result.extend((cells * min(n, (missing + width - 1) // width))[:missing])
    result.extend(bytes(size - len(result)))
    return bytes(result)


def detect(table: str | Machine, start: str = "A", *, bounds: Bounds = Bounds()) -> Result:
    """Try to prove perpetual outward translation of a blank-tape run.

    An invalid table or start raises ValueError. Failure to discover a proof
    is UNKNOWN, including encounters with undefined or halting transitions.
    """
    table, machine = read_table(table)
    rules, initial = _compile(machine, start)
    symbols = machine.symbols
    width = bounds.width
    bits = (symbols - 1).bit_length()
    mask = (1 << bits) - 1
    word_bits = width * bits
    low_bits = ((1 << word_bits) - 1) // mask
    work = 0

    def population_of(word):
        # Fold each digit onto its low bit, then count one per nonzero cell.
        folded = word
        for offset in range(1, bits):
            folded |= word >> offset
        return (folded & low_bits).bit_count()

    @lru_cache(maxsize=32768)
    def crossing(q, right, word):
        nonlocal work
        # Use one bit per binary cell and 2–4 bits otherwise. The low
        # field is physically leftmost. Only observed words are cached.
        before = word
        x = 0 if right else word_bits - bits
        for cost in range(1, bounds.max_crossing + 1):
            if work >= bounds.max_work:
                raise _Miss("work_limit")
            work += 1
            b, go, q = rules[symbols * q + ((word >> x) & mask)]
            if q < 0:
                raise _Miss("prefix_halts" if q == -1 else "prefix_undefined")
            word = (word & ~(mask << x)) | (b << x)
            x += bits if go else -bits
            if x < 0 or x >= word_bits:
                if bits == 1:
                    delta = word.bit_count() - before.bit_count()
                else:
                    delta = population_of(word) - population_of(before)
                return q, go, word, cost, delta
        raise _Miss("crossing_limit")

    stacks = [[], []]
    q, right = initial, True
    time = population = 0
    recent = OrderedDict()
    tried = set()

    def attempt(direction, j):
        nonlocal work
        if work + bounds.max_marker > bounds.max_work:
            raise _Miss("work_limit")
        work += bounds.max_marker
        marker = _context(stacks[not direction], direction, width, bits, bounds.max_marker)
        key = (q, direction, marker)
        if key in tried:
            return None
        # Sample a few early frontiers. Later, require a repeated window
        # to spend a literal trial. Neither test forms part of the proof.
        if len(tried) >= min(6, max(2, bounds.max_trials // 4)) and key not in recent:
            recent[key] = None
            if len(recent) > 2048:
                recent.popitem(last=False)
            return None
        if len(tried) == bounds.max_trials:
            raise _Miss("trial_limit")
        tried.add(key)
        limit = min(bounds.max_period, bounds.max_work - work)
        if limit < 1:
            raise _Miss("work_limit")
        proposal, period = _probe(rules, symbols, q, direction, marker, limit)
        work += period
        if proposal is None:
            return None
        length, shift, gain = proposal
        return {
            "version": VERSION,
            "table": table,
            "start": start,
            "width": width,
            "actions": j,
            "time": time,
            "population": population,
            "state": state_label(q),
            "side": "R" if direction else "L",
            "marker": "".join(str(b) for b in marker[:length]),
            "period": period,
            "shift": shift,
            "gain": gain,
        }

    try:
        for j in range(bounds.max_actions + 1):
            incoming = stacks[right]
            if not incoming:
                cert = attempt(right, j)
                if cert is None and j == 0:
                    cert = attempt(False, 0)
                if cert is not None:
                    verified = check(table, start, cert, bounds=bounds)
                    if verified.verdict != "NH_FRONTIER":
                        raise RuntimeError("frontier replay failed: " + verified.reason)
                    return verified
            if j == bounds.max_actions:
                raise _Miss("action_limit")
            word, n = incoming[-1] if incoming else (0, 1)
            state, heading, output, clock, delta = crossing(q, right, word)
            scanning = state == q and heading == right
            count = n if scanning else 1
            if incoming:
                if count == n:
                    incoming.pop()
                else:
                    incoming[-1] = word, n - count
            target = stacks[not heading]
            if target and target[-1][0] == output:
                target[-1] = output, target[-1][1] + count
            elif target or output:
                target.append((output, count))
            time += clock * count
            population += delta * count
            q, right = state, heading
    except _Miss as miss:
        return Result("UNKNOWN", str(miss), details={"actions": j, "trials": len(tried), "work": work})
    finally:
        crossing.cache_clear()
