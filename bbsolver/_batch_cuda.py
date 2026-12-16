"""Optional native CUDA batch runner. Native state is local to one process."""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from functools import lru_cache
from typing import Literal

from . import _batch_c, _cbuild
from .api import Machine, RunResult
from .batch import CUDA_MAX_BATCH_SIZE, MAX_STEPS


@lru_cache(maxsize=8)
def _bind(library, filter_only=False):
    import ctypes as ct

    execute, observation = _batch_c._bind(library, filter_only)
    try:
        probe = library["bb_cuda_probe"]
        error = library["bb_cuda_error"]
        device = library["bb_cuda_device"]
    except AttributeError as exc:
        raise _cbuild.BuildError(f"missing CUDA batch entry point ({exc})") from exc
    for function, result in ((probe, ct.c_int32), (error, ct.c_char_p), (device, ct.c_char_p)):
        function.argtypes = []
        function.restype = result
    return execute, observation, probe, error, device


def _load(filter_only=False):
    # Check the process and native settings before looking up cached symbols.
    return _bind(_cbuild.load_cuda(), filter_only)


def _check(code, error):
    if code:
        detail = (error() or b"unknown error").decode("utf-8", errors="replace")
        if code == 2:
            raise MemoryError(f"CUDA batch allocation failed ({detail})")
        raise _cbuild.BuildError(f"CUDA batch unavailable ({detail})")


def device_name() -> str:
    """Initialize the worker on the caller's active device and return its name."""
    _, _, probe, error, device = _load()
    _check(probe(), error)
    return (device() or b"CUDA").decode("utf-8", errors="replace")


def available() -> bool:
    """Check the toolchain and device, including a cold build if necessary."""
    try:
        device_name()
    except (_cbuild.BuildError, MemoryError):
        return False
    return True


def _execute(data: array, count: int, step_limit: int, undefined: str,
             filter_only: bool = False) -> list[RunResult] | bytes:
    # Nonempty calls initialize the native workspace themselves.
    execute, observation, _, error, _ = _load(filter_only)
    import ctypes as ct

    output = (observation * count)()
    code = execute(ct.c_int16.from_buffer(data), len(data), count, step_limit,
                   int(undefined == "1RZ"), output)
    if code == 1:
        raise ValueError("CUDA batch interpreter rejected its inputs")
    _check(code, error)
    return bytes(output) if filter_only else _batch_c._results(output)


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
    if count > CUDA_MAX_BATCH_SIZE:
        raise ValueError(f"CUDA batch exceeds {CUDA_MAX_BATCH_SIZE} machines")
    if not count:
        device_name()
        return b"" if filter_only else []
    data = _batch_c._pack(machines, cuda=True)
    return _execute(data, count, step_limit, undefined, filter_only)
