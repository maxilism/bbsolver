# Extend trace discovery

[Overview](../README.md) · [BBTRACE1 replay](block-traces.md) · [Contributing](../CONTRIBUTING.md)

A proposer searches for a compact proof that a machine halts on blank
tape. If it finds a candidate, it returns an ASCII trace for the solver
to check against the requested input before saving. This interface
accepts binary tables with 1–8 states and interprets every missing
instruction as `1RZ`.

## Try the built-in proposers

```sh
python3 -m bbsolver plugins
python3 -m bbsolver propose builtin:bulk 1RB---_1LZ--- --out bulk.trace
python3 -m bbsolver check-trace 1RB---_1LZ--- --certificate bulk.trace
```

The `plugins` command reads installed entry points from package metadata
without importing the plugins. Two built-in proposers are also available.
Use `builtin:bulk` to try changes in block width during discovery or
`builtin:tails` to look for growth behind a protected part of the tape.

**Run only proposers you trust.** Each plugin runs Python code with your
account's permissions. The solver can limit worker time and memory and
independently check a trace, but a malicious plugin could still access
your files. To review someone else's proof, ask for the trace alone
and use `check-trace`.

## Implement a proposer

Save this example as `one_move.py`. It handles halts in the first
step and returns `None` for every other case.

```python
from bbsolver import Machine


def propose(table: str, start: str) -> str | None:
    machine = Machine(table)
    row = ord(start) - ord("A")
    move = machine.table[row][0]
    if move is None:
        ones = 1
    else:
        write, _, destination = move
        if destination != -1:
            return None
        ones = write
    return f"BBTRACE1 {table} {start} 1 1 1 {ones}\n"
```

In the header, keep the exact table text and validated start letter
supplied by the worker. The last four fields give the width, number
of plain actions, step count and final ones. The checker reconstructs
the write and halt, so a false claim fails even if the proposer returns
normally.

You can test the function directly before packaging it.

```python
from bbsolver.block_trace import verify
from one_move import propose

assert propose("1RA---", "A") is None
for table in ("0LZ---", "1RZ---", "------"):
    trace = propose(table, "A")
    assert trace is not None
    assert verify(trace, table, "A") == ("1", "0" if table == "0LZ---" else "1")
```

The `verify` function checks a trace in the current process. Use the
CLI when you want a separate worker with resource controls.

## Register and run it

Include the module in your own installable package and add this entry
to its `pyproject.toml`.

```toml
[project.entry-points."bbsolver.proposers.v1"]
one-move = "one_move:propose"
```

Choose a unique, case-sensitive name of at most 64 characters. Start
with an ASCII letter and use only ASCII letters, digits, underscores or
hyphens. The solver refuses duplicate names.

Install the package in the same Python environment as the solver,
then try a one-step halt.

```sh
python3 -m bbsolver plugins
python3 -m bbsolver propose one-move 0LZ--- --out single.trace
python3 -m bbsolver check-trace 0LZ--- --certificate single.trace
```

Expect a halt after one step with zero ones. Since the worker ignores
printed messages, return a single `str` of at most 4 MiB or `None`.
The default 10-second deadline covers proposal and replay together.
Where supported, `--mem-mib` defaults to 384 per worker.

Only a checked `HALT` creates a result file. If the proposer declines
or runs out of time, expect `UNKNOWN`. A `REJECTED` verdict signals
invalid evidence, while `ERROR` indicates a worker or plugin failure.
