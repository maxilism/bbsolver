"""Screen a stream of machines on blank tape using Python, C or JAX."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Literal

from .api import Machine, RunResult, run

__all__ = ["device_info", "run_batch"]

BACKENDS = ("auto", "python", "c", "jax-cpu", "jax-gpu", "jax-tpu")
DEFAULT_BATCH_SIZE = 128
MAX_BATCH_SIZE = 4096
MAX_STEPS = 1_000_000
MAX_STATES = 256
MAX_SLOTS = 1_048_576
MAX_LINE = 65_536
_AUTO_STEPS = 100_000


def device_info() -> dict[str, object]:
    """Query the default local JAX devices, initializing the runtime if needed."""
    from ._batch_jax import local_devices

    try:
        devices = local_devices()
        return {
            "available": True,
            "platform": devices[0].platform,
            "count": len(devices),
            "kinds": [device.device_kind for device in devices],
        }
    except ValueError as exc:
        return {"available": False, "error": str(exc)}


def _machines(source: Iterable[Machine | str]) -> Iterator[Machine]:
    if isinstance(source, (str, bytes)):
        raise TypeError("expected an iterable of tables, such as [table]")
    for number, item in enumerate(source, 1):
        if isinstance(item, str):
            if len(item) > MAX_LINE:
                raise ValueError(f"record {number} exceeds {MAX_LINE} characters")
            try:
                item = Machine.from_text(item)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"record {number} has an invalid table ({str(exc)[:160]})") from exc
        if not isinstance(item, Machine):
            raise TypeError(f"record {number} must be a Machine or table text")
        if item.states > MAX_STATES:
            raise ValueError(f"record {number} exceeds {MAX_STATES} live states")
        yield item


def _chunks(machines: Iterable[Machine], batch_size: int) -> Iterator[list[Machine]]:
    chunk = []
    slots = 0
    for machine in machines:
        size = machine.states * machine.symbols
        if slots + size > MAX_SLOTS:
            yield chunk
            chunk, slots = [], 0
        chunk.append(machine)
        slots += size
        if len(chunk) == batch_size:
            yield chunk
            chunk, slots = [], 0
    if chunk:
        yield chunk


def _runs(
    source: Iterable[Machine | str], steps: int, *, backend: str, batch_size: int,
    undefined: Literal["stop", "1RZ"],
) -> Iterator[tuple[str, RunResult]]:
    """Pair each observation with the backend that produced it."""
    if type(steps) is not int or not 0 <= steps <= MAX_STEPS:
        raise ValueError(f"steps must be an integer from 0 to {MAX_STEPS}")
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise ValueError(f"batch_size must be an integer from 1 to {MAX_BATCH_SIZE}")
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(BACKENDS)}")
    if undefined not in ("stop", "1RZ"):
        raise ValueError("undefined must be 'stop' or '1RZ'")

    machines = _machines(source)
    if backend == "python" or (backend == "auto" and batch_size * steps < _AUTO_STEPS):
        for machine in machines:
            yield "python", run(machine, steps, undefined=undefined)
        return

    if backend.startswith("jax-"):
        from ._batch_jax import make_runner

        execute = make_runner(backend[4:], steps, batch_size, undefined)
        for chunk in _chunks(machines, batch_size):
            for result in execute(chunk):
                yield backend, result
        return

    # A short first chunk can stay in Python without loading the C toolchain.
    # Explicit C requests still check that the library loads on empty input.
    chunks = _chunks(machines, batch_size)
    chunk = next(chunks, [])
    if backend == "auto" and len(chunk) * steps < _AUTO_STEPS:
        backend = "python"
    else:
        from . import _batch_c

        if backend == "auto":
            backend = "c" if _batch_c.available() else "python"

    while chunk is not None:
        if backend == "python":
            for machine in chunk:
                yield "python", run(machine, steps, undefined=undefined)
        else:
            for result in _batch_c.run_batch(chunk, steps, undefined=undefined):
                yield "c", result
        chunk = next(chunks, None)


def run_batch(
    machines: Iterable[Machine | str],
    steps: int,
    *,
    backend: str = "python",
    batch_size: int = DEFAULT_BATCH_SIZE,
    undefined: Literal["stop", "1RZ"] = "stop",
) -> Iterator[RunResult]:
    """Run each table from A on blank tape and yield observations in input order.

    Validation begins when you start iterating over the results. The default
    Python interpreter uses only the standard library, while backend="auto"
    can choose C for larger batches. An explicit request for C or a JAX
    device fails if the selected backend is unavailable.

    A STEP_LIMIT result leaves halting undecided.
    """
    for _, result in _runs(
        machines, steps, backend=backend, batch_size=batch_size, undefined=undefined
    ):
        yield result
