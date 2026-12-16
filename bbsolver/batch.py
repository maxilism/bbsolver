"""Screen a stream of machines on blank tape using Python, C, CUDA or JAX."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import compress, repeat
from typing import Literal

from .api import Machine, RunResult, run

__all__ = ["device_info", "run_batch"]

CUDA_BACKENDS = ("cuda", "cuda-auto")
EXECUTION_BACKENDS = ("python", "c", "jax-cpu", "jax-gpu", "jax-tpu", "cuda")
BACKENDS = ("auto", *EXECUTION_BACKENDS, "cuda-auto")
DEFAULT_BATCH_SIZE = 128
MAX_BATCH_SIZE = 4096
CUDA_MAX_BATCH_SIZE = 65_536
CUDA_MAX_STATES = 8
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


def _batch_size(backend: str, size: int | None) -> int:
    cuda = backend in CUDA_BACKENDS
    limit = CUDA_MAX_BATCH_SIZE if cuda else MAX_BATCH_SIZE
    if size is None:
        return CUDA_MAX_BATCH_SIZE if cuda else DEFAULT_BATCH_SIZE
    if type(size) is not int or not 1 <= size <= limit:
        raise ValueError(f"batch_size must be an integer from 1 to {limit}")
    return size


def _cuda_auto(
    chunks: Iterable[list[Machine]], steps: int, undefined: Literal["stop", "1RZ"],
    *, filter_only: bool = False,
) -> Iterator[tuple[str, RunResult] | int]:
    """Keep supported rows on CUDA, preserving input order across fallbacks."""
    from . import _batch_c, _batch_cuda, _cbuild

    use_cuda = True
    use_c = None

    def execute(module, name, rows):
        if filter_only:
            return iter(module.run_batch(rows, steps, undefined=undefined, filter_only=True))
        return zip(repeat(name), module.run_batch(rows, steps, undefined=undefined))

    def cpu(machines):
        nonlocal use_c
        if use_c is None:
            use_c = _batch_c.available()
        # The enclosing chunk already respects MAX_SLOTS.
        for i in range(0, len(machines), MAX_BATCH_SIZE):
            part = machines[i:i + MAX_BATCH_SIZE]
            if use_c:
                try:
                    results = execute(_batch_c, "c", part)
                except (_cbuild.BuildError, MemoryError):
                    use_c = False
                else:
                    yield from results
                    continue
            for machine in part:
                result = run(machine, steps, undefined=undefined)
                yield (result.status == "STEP_LIMIT") if filter_only else ("python", result)

    def dispatch(chunk):
        nonlocal use_cuda
        eligible = [m.symbols == 2 and m.states <= CUDA_MAX_STATES for m in chunk]
        supported = chunk if all(eligible) else list(compress(chunk, eligible))
        if not supported:
            return cpu(chunk)
        try:
            native = execute(_batch_cuda, "cuda", supported)
        except (_cbuild.BuildError, MemoryError):
            use_cuda = False
            return cpu(chunk)
        if supported is chunk:
            return native
        fallback = cpu([m for m, ok in zip(chunk, eligible) if not ok])
        return (next(native) if ok else next(fallback) for ok in eligible)

    for chunk in chunks:
        yield from dispatch(chunk) if use_cuda else cpu(chunk)
        del chunk  # Release large tables before reading the next chunk.


def _survival_mask(machines: Iterable[Machine], steps: int, *, backend: str,
                   undefined: Literal["stop", "1RZ"]) -> Iterator[int]:
    """Keep only rows that exhausted the prefix without a terminal event."""
    if backend not in ("c", *CUDA_BACKENDS):
        for result in run_batch(machines, steps, backend=backend, undefined=undefined):
            yield result.status == "STEP_LIMIT"
        return

    chunks = _chunks(_machines(machines), _batch_size(backend, None))
    if backend == "cuda-auto":
        yield from _cuda_auto(chunks, steps, undefined, filter_only=True)
        return
    if backend == "cuda":
        from . import _batch_cuda as native
    else:
        from . import _batch_c as native

    # An explicit engine checks availability even for an empty stream.
    chunk = next(chunks, [])
    while chunk is not None:
        yield from native.run_batch(chunk, steps, undefined=undefined, filter_only=True)
        del chunk
        chunk = next(chunks, None)


def _runs(
    source: Iterable[Machine | str], steps: int, *, backend: str, batch_size: int | None,
    undefined: Literal["stop", "1RZ"],
) -> Iterator[tuple[str, RunResult]]:
    """Pair each observation with the backend that produced it."""
    if type(steps) is not int or not 0 <= steps <= MAX_STEPS:
        raise ValueError(f"steps must be an integer from 0 to {MAX_STEPS}")
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(BACKENDS)}")
    batch_size = _batch_size(backend, batch_size)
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

    chunks = _chunks(machines, batch_size)
    if backend == "cuda-auto":
        yield from _cuda_auto(chunks, steps, undefined)
        return

    # A short first chunk can stay in Python without loading the C toolchain.
    # Explicit C and CUDA requests check availability even on empty input.
    chunk = next(chunks, [])
    if backend == "cuda":
        from . import _batch_cuda as native
    elif backend == "auto" and len(chunk) * steps < _AUTO_STEPS:
        backend = "python"
    else:
        from . import _batch_c as native

        if backend == "auto":
            backend = "c" if native.available() else "python"

    while chunk is not None:
        if backend == "python":
            for machine in chunk:
                yield "python", run(machine, steps, undefined=undefined)
        else:
            yield from zip(repeat(backend), native.run_batch(chunk, steps, undefined=undefined))
        del chunk
        chunk = next(chunks, None)


def run_batch(
    machines: Iterable[Machine | str],
    steps: int,
    *,
    backend: str = "python",
    batch_size: int | None = None,
    undefined: Literal["stop", "1RZ"] = "stop",
) -> Iterator[RunResult]:
    """Run each table from A on blank tape and yield observations in input order.

    Validation begins when you start iterating over the results. The default
    Python interpreter uses only the standard library, while backend="auto"
    can choose C for larger batches. "cuda-auto" tries CUDA for binary tables
    with up to eight states and falls back to C or Python. Explicit C, CUDA
    and JAX requests fail if the selected backend is unavailable.

    CUDA modes default to 65,536 machines per chunk. Other modes default to 128.

    A STEP_LIMIT result leaves halting undecided.
    """
    for _, result in _runs(
        machines, steps, backend=backend, batch_size=batch_size, undefined=undefined
    ):
        yield result
