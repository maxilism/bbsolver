# bbsolver

Explore Busy Beaver candidates and check proofs of halting or nonhalting.

## Quickstart

Install from the source directory with Python 3.10 or later.

```sh
python3 -m pip install .
```

Run the two-state Busy Beaver champion.

```sh
bbsolver run 1RB1LB_1LA1RZ
```

It halts after 6 steps with 4 ones on the tape.

[Usage](docs/usage.md) · [Examples](docs/examples.md) · [Python API](docs/machines.md#use-the-public-python-api)

## Working with machines

* `run` counts steps and ones on the tape. By default it starts in state A on a blank tape.
* `score` verifies the number of steps, ones and nonblank cells at a halt.
* `analyze` tries to prove whether a machine halts. If a blank tape run stays open, it looks for growth patterns.
* `search` generates nearby machines by changing instructions. It can rank candidates by observed growth.
* `prove` skips the growth scan. Choose a proof method or let the solver try several.
* `verify` replays a saved claim from the original input.

`UNKNOWN` leaves halting open. Save a [result](docs/results.md) as a `.bbc` file to inspect it, share a proof or try a larger budget.

[Batch runs](docs/batch.md) · [Methods](docs/methods.md)

[Contributing](CONTRIBUTING.md)
