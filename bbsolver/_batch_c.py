"""Run each chunk of blank-tape machines in a single call to C."""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from functools import lru_cache
from struct import Struct
from typing import Literal

from . import _cbuild
from .api import Machine, RunResult
from .batch import CUDA_MAX_STATES, MAX_BATCH_SIZE, MAX_SLOTS, MAX_STATES, MAX_STEPS
from .labels import dest_label

# Signed 16-bit targets encode live states 0 through 255, halt as -1
# and missing slots as -2 so C can distinguish the two kinds of halt.
_MISSING = (0, 1, -2)
_OUTCOMES = {
    0: ("STEP_LIMIT", None),
    1: ("HALT", "explicit"),
    2: ("UNDEFINED", None),
    3: ("HALT", "normalized"),
}
_OBSERVATION = Struct("=6i")


@lru_cache(maxsize=8)
def _bind(library, filter_only=False):
    # The loader handles missing ctypes on Python builds without libffi.
    import ctypes as ct

    if array("h").itemsize != 2:
        raise _cbuild.BuildError("C batch simulation needs 16-bit shorts")

    class Observation(ct.Structure):
        _fields_ = [(name, ct.c_int32) for name in
                    ("status", "steps", "state", "head", "ones", "nonblank")]

    name = "bb_filter_batch" if filter_only else "bb_run_batch"
    item = ct.c_uint8 if filter_only else Observation
    try:
        execute = library[name]
    except AttributeError as exc:
        raise _cbuild.BuildError(f"missing {name} in native library") from exc
    execute.argtypes = [
        ct.POINTER(ct.c_int16), ct.c_int32, ct.c_int32,
        ct.c_int32, ct.c_int32, ct.POINTER(item),
    ]
    execute.restype = ct.c_int32
    return execute, item


def _load(filter_only=False):
    return _bind(_cbuild.load_library("batch.c"), filter_only)


def available() -> bool:
    """Check whether auto mode can load the C interpreter."""
    try:
        _load()
    except _cbuild.BuildError:
        return False
    return True


def _pack(machines: Sequence[Machine], *, cuda: bool = False) -> array:
    """Write each table's dimensions, then its transition triples in row order."""
    max_states, max_symbols = (CUDA_MAX_STATES, 2) if cuda else (MAX_STATES, 10)
    data = array("h")
    words = []
    extend = words.extend
    slots = 0
    for machine in machines:
        if not isinstance(machine, Machine):
            raise TypeError("expected a Machine in the native batch")
        table = machine.table
        states, symbols = len(table), len(table[0])
        if not 1 <= states <= max_states or not 2 <= symbols <= max_symbols:
            if cuda:
                raise ValueError(f"CUDA requires binary tables with at most {max_states} states")
            raise ValueError("unsupported machine dimensions in C batch")
        slots += states * symbols
        if slots > MAX_SLOTS:
            raise ValueError(f"C batch exceeds {MAX_SLOTS} transition slots")
        extend((states, symbols))
        if symbols == 2:
            for zero, one in table:
                extend(zero or _MISSING)
                extend(one or _MISSING)
        else:
            for row in table:
                for transition in row:
                    extend(transition or _MISSING)
        # Convert to native shorts in bounded blocks, independent of batch size.
        if len(words) >= 16384:
            data.frombytes(Struct(f"{len(words)}h").pack(*words))
            words.clear()
    if words:
        data.frombytes(Struct(f"{len(words)}h").pack(*words))
    return data


def run_batch(
    machines: Sequence[Machine], step_limit: int, *, undefined: Literal["stop", "1RZ"] = "stop",
    filter_only: bool = False,
) -> list[RunResult] | bytes:
    """Return observations or a byte per machine indicating STEP_LIMIT."""
    if type(step_limit) is not int or not 0 <= step_limit <= MAX_STEPS:
        raise ValueError(f"step_limit must be an integer from 0 to {MAX_STEPS}")
    if undefined not in ("stop", "1RZ"):
        raise ValueError("undefined must be 'stop' or '1RZ'")
    count = len(machines)
    if count > MAX_BATCH_SIZE:
        raise ValueError(f"C batch exceeds {MAX_BATCH_SIZE} machines")

    execute, observation = _load(filter_only)
    if count == 0:
        return b"" if filter_only else []

    import ctypes as ct

    data = _pack(machines)
    output = (observation * count)()
    code = execute(ct.c_int16.from_buffer(data), len(data), count, step_limit,
                   int(undefined == "1RZ"), output)
    if code == 2:
        raise MemoryError("could not allocate C batch tape")
    if code:
        raise ValueError("C batch interpreter rejected its inputs")

    return bytes(output) if filter_only else _results(output)


def _results(output) -> list[RunResult]:
    """Decode the observation format shared by the native batch engines."""
    results = []
    for code, steps, state, head, ones, nonblank in _OBSERVATION.iter_unpack(output):
        status, kind = _OUTCOMES[code]
        results.append(RunResult(status, steps, dest_label(state), state,
                                 head, ones, nonblank, kind))
    return results
