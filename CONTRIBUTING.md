# Contributing

## Report a problem

Include the command, `bbsolver --version`, expected result and actual output. For a disputed proof, include the original input and witness.

## Test a change

For a bug, reproduce it with the smallest machine that fails. Add the case to the test for that behavior, watch it fail, then fix it. Keep the original input when size or timing triggers the bug.

```sh
python3 -m unittest discover -s tests -v
```

Check skipped tests. Run `python3 -m bbsolver selftest` for native changes. For performance changes, compare identical inputs and outputs. Report startup and sustained throughput separately.

### Test generated machines

```sh
python3 tools/fuzz.py --seed 0 --cases 100
```

The test compares short runs and resumed results with an independent simulator and replays proofs. Include the seed and case number with a failure.

## Add a method

Define the input, claim and limits. Keep replay independent of search. Test valid proofs, altered inputs, corrupted evidence and exhausted budgets under Python and `python3 -O`.

Register the command in [registry.py](bbsolver/cli/registry.py). Load optional dependencies on demand. Add a [worked example](docs/examples.md) and update the [method guide](docs/methods.md).
