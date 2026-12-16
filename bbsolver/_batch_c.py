"""Run each chunk of blank-tape machines in a single call to C."""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from functools import lru_cache
from typing import Literal

from . import _cbuild
from .api import Machine, RunResult
from .batch import MAX_BATCH_SIZE, MAX_SLOTS, MAX_STATES, MAX_STEPS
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


@lru_cache(maxsize=8)
def _bind(library):
    # The loader handles missing ctypes on Python builds without libffi.
    import ctypes as ct

    if array("h").itemsize != 2:
        raise _cbuild.BuildError("C batch simulation needs 16-bit shorts")

    class Observation(ct.Structure):
        _fields_ = [(name, ct.c_int32) for name in
                    ("status", "steps", "state", "head", "ones", "nonblank")]

    try:
        execute = library["bb_run_batch"]
    except AttributeError as exc:
        raise _cbuild.BuildError("missing bb_run_batch in native library") from exc
    execute.argtypes = [
        ct.POINTER(ct.c_int16), ct.c_int32, ct.c_int32,
        ct.c_int32, ct.c_int32, ct.POINTER(Observation),
    ]
    execute.restype = ct.c_int32
    return execute, Observation


def _load():
    return _bind(_cbuild.load_library("batch.c"))


def available() -> bool:
    """Check whether auto mode can load the C interpreter."""
    try:
        _load()
    except _cbuild.BuildError:
        return False
    return True


def _pack(machines: Sequence[Machine]) -> array:
    """Write each table's dimensions, then its transition triples in row order."""
    data = array("h")
    words = []
    extend = words.extend
    slots = 0
    for machine in machines:
        if not isinstance(machine, Machine):
            raise TypeError("expected a Machine in the native batch")
        states, symbols = machine.states, machine.symbols
        if not 1 <= states <= MAX_STATES or not 2 <= symbols <= 10:
            raise ValueError("unsupported machine dimensions in C batch")
        slots += states * symbols
        if slots > MAX_SLOTS:
            raise ValueError(f"C batch exceeds {MAX_SLOTS} transition slots")
        extend((states, symbols))
        for row in machine.table:
            for transition in row:
                extend(_MISSING if transition is None else transition)
        # Bulk conversion avoids three Python calls per slot. Flush large
        # chunks periodically to bound the temporary list of references.
        if len(words) >= 16384:
            data += array("h", words)
            words.clear()
    data += array("h", words)
    return data


def run_batch(
    machines: Sequence[Machine], step_limit: int, *, undefined: Literal["stop", "1RZ"] = "stop"
) -> list[RunResult]:
    """Run a chunk in C, checking library availability even for empty input."""
    if type(step_limit) is not int or not 0 <= step_limit <= MAX_STEPS:
        raise ValueError(f"step_limit must be an integer from 0 to {MAX_STEPS}")
    if undefined not in ("stop", "1RZ"):
        raise ValueError("undefined must be 'stop' or '1RZ'")
    count = len(machines)
    if count > MAX_BATCH_SIZE:
        raise ValueError(f"C batch exceeds {MAX_BATCH_SIZE} machines")

    execute, observation = _load()
    if count == 0:
        return []

    import ctypes as ct

    data = _pack(machines)
    output = (observation * count)()
    code = execute(ct.c_int16.from_buffer(data), len(data), count, step_limit,
                   int(undefined == "1RZ"), output)
    if code == 2:
        raise MemoryError("could not allocate C batch tape")
    if code:
        raise ValueError("C batch interpreter rejected its inputs")

    results = []
    for end in output:
        status, kind = _OUTCOMES[end.status]
        state = end.state
        results.append(RunResult(status, end.steps, dest_label(state), state,
                                 end.head, end.ones, end.nonblank, kind))
    return results
