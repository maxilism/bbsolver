"""Find finite landmark matches or same-table joins of blank starts."""

from .labels import HALT, state_index
from .sync import (
    GROUP_KIND, KIND, SYMBOL_KIND, MAX_JOIN_CLOCK, MAX_JOIN_REPLAY, MAX_STEPS,
    Task, _bounded, _group_inputs, check, check_group,
)

_MAX_SITES = 131072
_MAX_TAPE_BYTES = 16 << 20


def _move(left, right, write, direction, bits, mask):
    if direction == 1:
        return (left << bits) | write, right >> bits
    return left >> bits, ((right & ~mask) | write) << bits | (left & mask)


def _film(run, task, lower, steps, bits):
    """Two packed stacks. The right stack includes the scanned cell."""
    table, q, marks, states = run
    slots = {state_index(s): i for i, s in enumerate(states)}
    requested = {"zero": "0", "one": "1"}.get(task.site, task.site)
    mask = (1 << bits) - 1
    head = 0
    left = sum(s << (bits*(-p-1)) for p, s in marks.items() if p < 0)
    right = sum(s << (bits*p) for p, s in marks.items() if p >= 0)
    for t in range(steps + 1):
        symbol = right & mask
        if t >= lower and q in slots:
            if (task.site == "any" or task.site == "left" and left == symbol == 0
                    or task.site == "right" and right == 0
                    or requested == str(symbol)):
                yield (slots[q], left, right, head if task.absolute else None), t, head
        op = table[q][symbol]
        if op is None or t == steps:
            return
        w, d, q = op
        if q == HALT:
            return
        left, right = _move(left, right, w, d, bits, mask)
        head += d


def _population(word, bits):
    if bits == 1:
        return word.bit_count()
    # OR all four bit planes down into the low bit of each cell.
    occupied = word | (word >> 2)
    occupied |= occupied >> 1
    mask = ((1 << ((word.bit_length()+3) // 4 * 4)) - 1) // 15
    return (occupied & mask).bit_count()


def discover(task: Task, *, steps: int = 10_000) -> dict | None:
    """Return an independently replayed receipt or None within the step bound."""
    _bounded(steps, 0, MAX_STEPS, "steps")
    reference, candidate = task._parse()
    # A common packing also permits exact comparisons between alphabets.
    bits = 1 if max(len(reference[0][0]), len(candidate[0][0])) == 2 else 4
    a = _film(reference, task, task.from_step, steps, bits)
    b = _film(candidate, task, 0, steps, bits)
    rows = []
    for i in range(task.count):
        target = next(a, None)
        if target is None:
            return None
        key, t, h = target
        # The first hit suffices. Any later hit of this complete key has
        # the same deterministic continuation up to translation and less
        # time left. Absolute matching includes the head in the key.
        for other, u, k in b:
            if other == key:
                break
            if i or not task.seek:
                return None
        else:
            return None
        slot, left, right, _ = key
        count = _population(left, bits) + _population(right, bits)
        rows.append([t, u, h, k, reference[3][slot], count])
    encode = bin if bits == 1 else hex
    before = encode(left)[2:] if left else ""
    word = before + (encode(right)[2:][::-1] if right else "")
    start = len(word) - len(word.lstrip("0"))
    final = [start - len(before), word.strip("0")]
    receipt = dict(kind=KIND if bits == 1 else SYMBOL_KIND, task=task._spec(), rows=rows, final=final)
    check(task, receipt)
    return receipt


def _joins(table, names, steps):
    bits = (len(table[0]) - 1).bit_length()
    mask = (1 << bits) - 1
    seen, links = {}, []
    live = [(i, state_index(s), 0, 0) for i, s in enumerate(names)]
    parents = list(range(len(names)))
    space, fuel = _MAX_TAPE_BYTES, MAX_JOIN_REPLAY

    def owner(j):
        # A stored configuration can belong to an already retired start.
        while parents[j] != j:
            parents[j] = parents[parents[j]]
            j = parents[j]
        return j

    for t in range(steps + 1):
        active = []
        for i, q, left, right in live:
            item = q, left, right
            other = seen.get(item)
            if other is not None:
                # The earlier visit has at least as much horizon remaining.
                # A collision in our own component needs no extra edge.
                j, u = other
                previous = owner(j)
                if i != previous:
                    if t + u > fuel:
                        return links
                    parents[i] = previous
                    links.append([i, t, j, u])
                    fuel -= t + u
                continue
            space -= (left.bit_length()+7)//8 + (right.bit_length()+7)//8
            if len(seen) == _MAX_SITES or space < 0:
                return links
            seen[item] = i, t
            op = table[q][right & mask]
            if op is None or op[2] == HALT or t == steps:
                continue
            w, d, dest = op
            left, right = _move(left, right, w, d, bits, mask)
            active.append((i, dest, left, right))
        if not active:
            break
        live = active
    return links


def group(code: str, starts: list[str] | None = None, *, steps: int = 512) -> dict | None:
    """Find and check a partial forest of blank joins on one exact table.

    None for starts selects all live states in order. Return None when no
    join is proved within the bounds. Unlinked starts can still meet later.
    """
    _bounded(steps, 0, MAX_JOIN_CLOCK, "steps")
    table, names = _group_inputs(code, starts)
    links = _joins(table, names, steps)
    if not links:
        return None
    receipt = dict(kind=GROUP_KIND, table=code, starts=names.copy(), links=links)
    check_group(code, starts, receipt)
    return receipt
