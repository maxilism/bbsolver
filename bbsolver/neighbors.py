"""Stream local changes while preserving the number and kind of stop slots."""

from itertools import combinations, product

from .api import Machine
from .discovery import MAX_STATES, _bounded
from .labels import HALT, state_index, state_label
from .machine import _compact_token


def rooted_key(machine, start):
    """Ignore state names and unreachable states. Identify reflected tables."""
    q = _bounded(state_index(start), 0, machine.states - 1, "start index")
    return _rooted_key(machine, q, compact=False)


def _rooted_key(machine, start, *, compact):
    """The CLI has already checked start and the 256-state limit."""
    queue = [start]
    names = [None] * (machine.states + 1)
    names[start] = 0
    names[HALT] = HALT
    instructions = []
    orientation = None
    for q in queue:
        for op in machine.table[q]:
            if op is None:
                instructions.append(40 if compact else None)
                continue
            write, direction, target = op
            if orientation is None:
                orientation = direction
            name = names[target]
            if name is None:
                name = names[target] = len(queue)
                queue.append(target)
            if compact:
                # Ten writes x two relative directions. Tags 0..19 take one
                # target byte, 20..39 halt and 40 denotes a missing slot.
                tag = 2 * write + (direction == orientation)
                if name == HALT:
                    instructions.append(tag + 20)
                else:
                    instructions.append(tag)
                    instructions.append(name)
            else:
                instructions.append((write, orientation * direction, name))
    if compact:
        instructions.append(machine.symbols)
        return bytes(instructions)
    return machine.symbols, tuple(instructions)


def neighbors(machine, *, radius=1, move_halt=False):
    """Yield each edited table once, with the labels of the changed slots."""
    machine = machine if isinstance(machine, Machine) else Machine.from_text(machine)
    _bounded(machine.states, 1, MAX_STATES, "states")
    _bounded(radius, 1, 2, "radius")
    # Keep one fragment per instruction. A destination such as [51] can
    # change the byte length of a table without changing these indices.
    parts, live, stops = [], [], []
    names = {}
    for q, row in enumerate(machine.table):
        if q:
            parts.append("_")
        label = state_label(q)
        for s, op in enumerate(row):
            i = len(parts)
            names[i] = label + str(s)
            if op is None or op[2] == HALT:
                stops.append(i)
            else:
                live.append(i)
            parts.append(_compact_token(op))
    if move_halt and (radius != 2 or len(stops) != 1):
        raise ValueError("--move-halt requires radius 2 and one explicit or missing stop")
    if not live:
        return
    options = tuple(map(_compact_token, product(range(machine.symbols), (-1, 1), range(machine.states))))

    def edits(i, labels):
        # Factor out every fragment that stays fixed in this inner loop.
        prefix, suffix = "".join(parts[:i]), "".join(parts[i+1:])
        original = parts[i]
        for token in options:
            if token != original:
                yield f"{prefix}{token}{suffix}", labels

    for i in live:
        yield from edits(i, [names[i]])
    if radius == 2:
        for i, j in combinations(live, 2):
            labels = [names[i], names[j]]
            original = parts[i]
            for token in options:
                if token != original:
                    parts[i] = token
                    yield from edits(j, labels)
            parts[i] = original
    if move_halt:
        stop, = stops
        for i in live:
            original = parts[i]
            parts[i] = parts[stop]
            yield from edits(stop, [names[stop], names[i]])
            parts[i] = original
