"""Simulate independent blank-tape machines on one local JAX device."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from functools import lru_cache
from typing import Any

from .api import Machine, RunResult
from .batch import MAX_SLOTS
from .labels import HALT, dest_label

_MAX_TAPE_CELLS = 16_777_216


def local_devices(platform: str | None = None) -> list[Any]:
    """Load the optional runtime only for an explicit request."""
    try:
        import jax
    except (ImportError, OSError, RuntimeError) as exc:
        raise ValueError("JAX is unavailable. Install the [jax] extra or use Python.") from exc
    try:
        devices = jax.local_devices(backend=platform)
    except RuntimeError as exc:
        raise ValueError(f"JAX could not initialize {platform or 'the default platform'} ({exc})") from exc
    if not devices or (platform and any(d.platform != platform for d in devices)):
        raise ValueError(f"no local JAX device for {platform or 'the default platform'}")
    return devices


@lru_cache(maxsize=4)
def _kernel(steps: int):
    import jax
    import jax.numpy as jnp

    @jax.jit
    def simulate(tables):
        size = tables.shape[0]
        rows = jnp.arange(size, dtype=jnp.int32)
        tape = jnp.zeros((size, 2 * steps + 1), dtype=jnp.int32)
        head = jnp.full(size, steps, dtype=jnp.int32)
        zero = jnp.zeros(size, dtype=jnp.int32)

        def read(tape, head, state):
            return tables[rows, state, tape[rows, head]]

        def running(carry):
            _, _, _, clock, instruction = carry
            return jnp.any((instruction[:, 1] != 0) & (clock < steps))

        def advance(carry):
            tape, head, _, clock, instruction = carry
            write, move, state = instruction.T
            # Active machines advance together, while stopped machines
            # rewrite the current symbol and move zero cells so their
            # tape, head and clock stay unchanged.
            tape = tape.at[rows, head].set(write, unique_indices=True)
            head = head + move
            clock = clock + jnp.abs(move)
            return tape, head, state, clock, read(tape, head, state)

        # Probe the next slot even when no steps remain.
        initial = tape, head, zero, zero, read(tape, head, zero)
        tape, head, state, clock, instruction = jax.lax.while_loop(running, advance, initial)
        ones = jnp.sum(tape == 1, axis=1, dtype=jnp.int32)
        nonblank = jnp.sum(tape != 0, axis=1, dtype=jnp.int32)
        return jnp.stack((clock, head - steps, state, instruction[:, 1], ones, nonblank), axis=1)

    return simulate


def _pack(chunk: Sequence[Machine], width: int, states: int, symbols: int, undefined: str):
    import numpy as np

    # Separate rows record explicit and normalized halts, while a missing
    # instruction in stop mode keeps the original live state.
    tables = np.zeros((width, states + 2, symbols, 3), dtype=np.int32)
    for stop in (states, states + 1):
        tables[:, stop, :, 0] = np.arange(symbols)
        tables[:, stop, :, 2] = stop
    for i, machine in enumerate(chunk):
        for q, row in enumerate(machine.table):
            for s, transition in enumerate(row):
                if transition is None:
                    transition = (s, 0, q) if undefined == "stop" else (1, 1, states + 1)
                elif transition[2] == HALT:
                    transition = (transition[0], transition[1], states)
                tables[i, q, s] = transition
    return tables


def make_runner(
    platform: str, steps: int, batch_size: int, undefined: str
) -> Callable[[Sequence[Machine]], Iterator[RunResult]]:
    """Build a runner that reuses one JIT function throughout the stream."""
    if batch_size * (2 * steps + 1) > _MAX_TAPE_CELLS:
        raise ValueError("JAX tape exceeds 16,777,216 cells. Reduce batch_size or steps.")
    device = local_devices(platform)[0]
    import jax

    simulate = _kernel(steps)

    def execute(chunk: Sequence[Machine]) -> Iterator[RunResult]:
        # Pad to a few common sizes so different tables can share compiled code.
        largest = max(m.states for m in chunk)
        states = max(8, 1 << (largest - 1).bit_length())
        alphabet = max(m.symbols for m in chunk)
        symbols = 2 if alphabet == 2 else 4 if alphabet <= 4 else 10
        width = min(batch_size, MAX_SLOTS // ((states + 2) * symbols))
        for start in range(0, len(chunk), width):
            part = chunk[start:start + width]
            tables = _pack(part, width, states, symbols, undefined)
            try:
                output = simulate(jax.device_put(tables, device))
                if output.devices() != {device}:
                    raise ValueError("JAX returned data from an unexpected device")
                results = jax.device_get(output).tolist()
            except RuntimeError as exc:
                raise ValueError(f"JAX execution on {platform} failed ({exc})") from exc
            for clock, head, q, move, ones, nonblank in results[:len(part)]:
                if q >= states:
                    kind = "explicit" if q == states else "normalized"
                    yield RunResult("HALT", clock, "Z", HALT, head, ones, nonblank, kind)
                else:
                    status = "STEP_LIMIT" if move else "UNDEFINED"
                    yield RunResult(status, clock, dest_label(q), q, head, ones, nonblank, None)

    return execute
