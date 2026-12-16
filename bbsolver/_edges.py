"""Optional C implementation of the inner loop of a bounded tape walk."""

from functools import lru_cache

from . import _cbuild


@lru_cache(maxsize=4)
def _bind(lib):
    import ctypes as ct

    i = ct.c_int32

    class Walk(ct.Structure):
        # Keep in sync with edges.c. Pointer fields pin the arrays and tape.
        _fields_ = [("rules", ct.POINTER(i)), ("tape", ct.POINTER(ct.c_uint8)),
                    ("states", i), ("symbols", i), ("size", i), ("cursor", i * 6)]

    f = lib["bb_walk_edge"]
    f.argtypes = [ct.POINTER(Walk)]
    f.restype = i
    return f, Walk


def prepare(table, tape):
    import ctypes as ct

    try:
        walk, Walk = _bind(_cbuild.load_library("edges.c"))
    except AttributeError as exc:
        raise _cbuild.BuildError("missing native edge walker") from exc
    states, symbols = len(table), len(table[0])
    values = [x for row in table for op in row for x in (op or (0, 1, -2))]
    rules = (ct.c_int32 * len(values))(*values)
    cells = (ct.c_uint8 * len(tape)).from_buffer(tape)
    context = Walk(rules, cells, states, symbols, len(tape))
    cursor = context.cursor

    def advance(q, h, t, lo, hi, budget):
        cursor[:] = q, h, t, lo, hi, budget
        if walk(context):
            raise ValueError("invalid tape walk")
        return cursor[:3]

    return advance
