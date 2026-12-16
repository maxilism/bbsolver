"""Compiled literal simulator (``csrc/tmsim.c``) behind the same result format as ``machine.simulate``.

Any state count, 2..10 symbols, arbitrary initial tape / head / start state.
tests/test_portable_public_api.py compares the compiled backend with the
Python reference interpreter. The library builds on first use.

    from bbsolver._csim import FastSim, simulate_fast
    simulate_fast(table, 10**9)                # dict(status, steps, head, state, ones, nonblank)
    sim = FastSim(table); sim.run(10**6); sim.run(10**6); sim.stats()     # resumable
"""
import ctypes
from operator import index

from . import _cbuild
from .labels import HALT, dest_label

_STATUS = {0: "STEP_LIMIT", 1: "HALT", 2: "UNDEFINED", 3: "TAPE_LIMIT"}
DEFAULT_MAX_CELLS = 1 << 31
_MAX_I64 = (1 << 63) - 1
_DIGITS = bytes.maketrans(b"0123456789", bytes(range(10)))

_lib = None


def _budget(steps):
    # ctypes narrows Python integers modulo 2**64 without an error.
    steps = index(steps)
    if not 0 <= steps <= _MAX_I64:
        raise ValueError("step budget exceeds the compiled simulator's range")
    return steps


def _load():
    global _lib
    lib = _cbuild.load_library("tmsim.c")
    if _lib is not lib:
        i32p, u8p, i64 = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64
        lib.tm_new.argtypes = [ctypes.c_int, ctypes.c_int, i32p, i32p, i32p, u8p, i64, i64, ctypes.c_int32, i64]
        lib.tm_new.restype = ctypes.c_void_p
        lib.tm_free.argtypes = [ctypes.c_void_p]
        lib.tm_free.restype = None
        lib.tm_run.argtypes = [ctypes.c_void_p, i64]
        lib.tm_run.restype = ctypes.c_int
        lib.tm_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(i64)]
        lib.tm_stats.restype = None
        lib.tm_read.argtypes = [ctypes.c_void_p, i64, i64, u8p]
        lib.tm_read.restype = None
        _lib = lib
    return _lib


def available():
    """True if the compiled simulator can be built and loaded on this machine."""
    try:
        _load()
    except (_cbuild.BuildError, OSError):
        return False
    return True


class FastSim:
    """One resumable run.  ``table`` is the parsed form used everywhere in the package: rows of ``None`` or
    ``(write, +1 | -1, next state index | HALT)``."""

    def __init__(self, table, word="", head=0, start=0, max_cells=DEFAULT_MAX_CELLS):
        states, symbols = len(table), len(table[0])
        head, start, max_cells = index(head), index(start), index(max_cells)
        if not -2**63 <= head <= _MAX_I64 or not 1 <= max_cells <= _MAX_I64:
            raise ValueError("tape position or size exceeds the compiled simulator's range")
        if not 0 <= start < states:
            raise ValueError("invalid start state")
        n = states * symbols
        if n >= 2**31:
            raise ValueError("table exceeds the compiled simulator's range")
        if not 2 <= symbols <= 10 or any(len(row) != symbols for row in table):
            raise ValueError("the compiled simulator needs a rectangular table with 2..10 symbols")
        if not isinstance(word, str):
            word = "".join(word)
        if word.strip("0123456789"[:symbols]):
            raise ValueError("initial tape contains a symbol outside the alphabet")
        wr, mv, nx = (ctypes.c_int32 * n)(), (ctypes.c_int32 * n)(), (ctypes.c_int32 * n)()
        for q, row in enumerate(table):
            for s, tr in enumerate(row):
                i = q * symbols + s
                if tr is None:
                    wr[i], mv[i], nx[i] = 0, 1, -2
                else:
                    write, move, target = tr
                    if not (0 <= write < symbols and move in (-1, 1) and HALT <= target < states):
                        raise ValueError("invalid compiled simulator transition")
                    wr[i], mv[i], nx[i] = write, move, target
        # Decode in bulk. A blank launch needs no initial buffer.
        init = None
        if word:
            data = word.encode("ascii").translate(_DIGITS)
            init = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        self._lib = _load()
        self._ctx = self._lib.tm_new(states, symbols, wr, mv, nx, init, len(word), head, start, max_cells)
        if not self._ctx:
            raise ValueError("the compiled simulator rejected this table or initial configuration "
                             "(for example a head position too far from the tape word)")

    def __del__(self):
        ctx, self._ctx = getattr(self, "_ctx", None), None
        if ctx:
            self._lib.tm_free(ctx)

    def run(self, steps):
        """Execute at most ``steps`` further transitions; returns the status string."""
        status = self._lib.tm_run(self._ctx, _budget(steps))
        if status < 0:
            raise ValueError("cumulative budget exceeds the compiled simulator's range")
        return _STATUS[status]

    def _raw(self):
        out = (ctypes.c_int64 * 10)()
        self._lib.tm_stats(self._ctx, out)
        return list(out)

    def read(self, lo, n):
        """Cells lo .. lo+n-1 as a list of ints."""
        lo, n = index(lo), index(n)
        if not -2**63 <= lo <= _MAX_I64 or not 0 <= n <= _MAX_I64 or lo + n - 1 > _MAX_I64:
            raise ValueError("read interval exceeds the compiled simulator's range")
        buf = (ctypes.c_uint8 * max(1, n))()
        self._lib.tm_read(self._ctx, lo, n, buf)
        return buf[:n]

    def stats(self, tape_word=False):
        st, state, steps, head, mn, mx, ones, nonblank, wlo, wlen = self._raw()
        res = dict(status=_STATUS[st], steps=steps, head=head, state=dest_label(HALT if state < 0 else state),
                   state_index=(HALT if state < 0 else state), ones=ones, nonblank=nonblank,
                   min_head=mn, max_head=mx)
        if tape_word:
            res["tape_word"] = "".join(map(str, self.read(wlo, wlen)))
            res["tape_lo"] = wlo
        return res


def simulate_fast(table, steps, word="", head=0, start=0, max_cells=DEFAULT_MAX_CELLS):
    """Drop-in for ``machine.simulate`` using the compiled simulator.  Raises MemoryError if the run needs
    more than ``max_cells`` tape cells."""
    steps = _budget(steps)
    sim = FastSim(table, word, head, start, max_cells)
    sim.run(steps)
    res = sim.stats()
    if res["status"] == "TAPE_LIMIT":
        raise MemoryError(f"tape grew beyond {max_cells} cells after {res['steps']} steps")
    return {k: res[k] for k in ("status", "steps", "head", "state", "ones", "nonblank")}
