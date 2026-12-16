# Saved results

[Usage](usage.md) · [Examples](examples.md)

```text
bbsolver inspect FILE
bbsolver verify FILE
bbsolver resume FILE [--effort LEVEL] [--method METHOD] [--steps N] [--out NEW_FILE]
```

`--out` writes a new `.bbc` file. Each file holds one JSON record. `inspect` displays the saved claim. `verify` checks the input, replays the observation and checks the proof independently.

| Status | Meaning |
| --- | --- |
| VERIFIED | A checker confirmed HALT or NONHALT for this input. |
| OBSERVED | The run reached a missing instruction. |
| DISCOVERED | A growth scan found a pattern. Halting remains open. |
| UNKNOWN | The search found no proof within its limits. |
| REJECTED | The file or proof failed a check. |

`verify` exits with 0 for a proof, 1 for rejection, 2 for an input or execution error and 3 for no proof. It reports an unchecked growth signal as UNKNOWN.

## Read a score

Use the top-level counts from [`score`](usage.md#score) when `status` is `VERIFIED` and `verdict` is `HALT`. The final write and move count as one step. `ones` counts cells containing 1 and `nonblank` counts cells containing any nonzero digit. They agree on binary tapes.

With `--undefined stop`, a literal run that reaches `---` reports `OBSERVED` and `UNDEFINED`. Its counts describe the tape before that instruction. A compressed search that reaches the same missing read leaves the result open. Choose `--undefined 1RZ` to count a replacement write, move and halt.

For `NONHALT` and `UNKNOWN`, all three counts are `null`. The `observation` field can still describe a literal prefix.

## Limits

| Effort | Literal steps | Frontier actions | Trace actions per width |
| --- | ---: | ---: | ---: |
| quick | 10,000 | 1,000 | 5,000 on request |
| standard | 100,000 | 20,000 | 90,000 |
| exhaustive | 1,000,000 | 550,000 | 300,000 |

Automatic search uses the quick, standard or wide [decider stages](deciders.md) when available. It skips the billion-step stage. Use `run` or `deep` for longer simulations.

Prepared tapes and nonzero heads use literal replay. Trace and decider proofs require binary machines with at most eight states. For a partial table, these proofs require `--undefined 1RZ`.

### Compressed scores

With a blank tape and the head at cell 0, `score` can also try these [compressed methods](block-traces.md). They accept tables with 2 to 10 symbols and a compact encoding of at most 64 KiB.

* `nested` checks repeats whose inner count can change on each pass. See the [Python example](machines.md#score-a-machine).
* `packed` checks repeated crossings of fixed-width words. Search and replay need [C++17](native.md) with 128-bit integers. Quick automatic searches skip this method.
* `paired` looks for carries on opposite sides of the head. For a halt, its proof reaches the final read. The checker applies the last transition and updates both tape counts. A verified drift gives `NONHALT`.

A single action can cover many machine steps. The `packed` deadline covers search and checking after compilation. See `attempts` in the JSON output for width settings and any `UNAVAILABLE` methods.

| Limit | quick | standard | exhaustive |
| --- | ---: | ---: | ---: |
| `nested` actions per width | 16,000 | 32,000 | 100,000 |
| `nested` transition probes per width | 20,000 | 100,000 | 2,000,000 |
| `packed` actions per attempt | 16,384 | 4,194,304 | 8,000,000 |
| `packed` seconds | 1 | 2 | 15 |
| `paired` actions | 8,192 | 60,000 | 120,000 |
| `paired` work units per phase | 500,000 | 2,000,000 | 8,000,000 |

Use `inspect` to confirm that the saved input matches your table, start and missing instruction policy. Then run `verify` to recompute the verdict and counts from the saved evidence. Replay allows 100,000 actions and 2,000,000 probes for `nested`, 15 seconds after compilation for `packed` and 8,000,000 work units for `paired`.

## Resume a search

`resume` retries an open input from its initial configuration and keeps earlier observations and attempts. By default it raises effort one level or multiplies a literal budget by ten. Use `--steps N` for a literal run.

Only `score` results can resume with `--method nested`, `packed` or `paired`. Increase the effort or change the method after an inconclusive search. A method marked `UNAVAILABLE` can be retried once its requirements are met.

The solver skips decider settings that already returned UNKNOWN in the same version. If no settings remain for the selected method and effort, it reports this and leaves the output file untouched. After a quick RepWL search, try `--effort exhaustive`. After FAR, choose another method.

## Format

`analyze` and `prove` write `bbsolver/1`. It stores the input, solver version, options, attempts, elapsed nanoseconds, observation, signal, history, proof, status, verdict, steps and ones.

`score` writes `bbsolver/2` with `options.command` set to `score` and an additional top-level `nonblank` field. The signal is always `null`.

In both formats, `trace` proofs store their certificate text in `proof.witness` and use decimal strings for all halt counts. The same applies to `nested`, `packed` and `paired` in `bbsolver/2`. Other halt counts are integers.

The SHA-256 checksum covers the JSON object without `sha256`, with sorted keys, ASCII escapes and no whitespace between tokens. It detects file changes. Verification certifies only the current claim. Files may contain up to 32 MiB and literal replays up to 10 million steps.
