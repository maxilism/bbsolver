"""Find mixed-word first-return rules on a bounded blank prefix."""
from .crossing import Run, _limits, certify
from .crossing_search import _histories
from .labels import HALT
from .restoration import restoration

PREFIX = 5000
MAX_WORK = 64 * PREFIX


def discover(run: Run) -> dict | None:
    """Return an ordinary local receipt after checking the restoration rule."""
    table, q, marks, _ = _limits(run, 0, PREFIX, "local")
    if marks:
        raise ValueError("automatic marker discovery requires blank input")
    # Positions from -PREFIX to PREFIX have distinct Python indices.
    tape = bytearray(2 * PREFIX + 1)
    last, film = {}, []
    h = 0
    remaining = MAX_WORK
    for t in range(PREFIX):
        symbol = tape[h]
        if q == HALT or (op := table[q][symbol]) is None:
            return None
        w, d, r = op
        begin = last.get(h)
        # Three matching edges each need an outward and a return crossing.
        if begin is not None and t - begin >= 6 and symbol != w and film[begin][1] == w:
            # Successive visits enclose a one-sided excursion. Charge its
            # transitions before looking back, even for nested excursions.
            if t - begin > remaining:
                return None
            remaining -= t - begin
            history, first = _histories(table), {}
            for pos, read, edge, token in film[begin:]:
                first.setdefault(pos, read)
                history[edge].append(token)
            groups = {}
            for edge in range(min(history), max(history) + 1):
                groups.setdefault(bytes(history[edge]), []).append(edge)
            for edges in groups.values():
                if len(edges) < 3:
                    continue
                # Distinct histories can span overlapping cells. Bound this
                # work separately from the number of transitions in the film.
                width = edges[-1] - edges[0]
                if width > remaining:
                    return None
                remaining -= width
                words = {bytes(first[x] for x in range(a, b))
                         for a, b in zip(edges, edges[1:])}
                if len(words) > 1:
                    cut = [edges[0], edges[-1]]
                    proof = certify(run, begin, t, [cut], goal="local")
                    rule = restoration(run, proof)
                    return proof if len(rule["glyphs"]) > 1 else None

        last[h] = t
        film.append((h, symbol, max(h, h + d), 2 * (r + 1) + (d > 0)))
        tape[h] = w
        h += d
        q = r
    return None
