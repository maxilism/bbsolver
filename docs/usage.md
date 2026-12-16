# Usage

[Examples](examples.md) · [Tables and tapes](machines.md) · [Python](machines.md#use-the-public-python-api) · [Methods](methods.md)

```text
bbsolver run TABLE
bbsolver score TABLE [--method METHOD] [--out FILE]
bbsolver analyze TABLE [--out FILE]
bbsolver search nearby TABLE
bbsolver prove TABLE [--method METHOD] [--out FILE]
bbsolver verify FILE
```

From source, replace `bbsolver` with `python3 -m bbsolver`.

## Run

`run` starts in A on a blank tape at cell 0. Use `--start`, `--tape` and `--head` to change the input. `---` stops before the missing instruction. With `--undefined 1RZ`, it writes 1, moves right and halts.

## Score

`score` accepts `--start`, `--tape`, `--head` and `--undefined` as in `run`. For a verified halt it reports how many steps the machine took and how many ones and nonblank cells it left. See the [six-symbol example](examples.md#score-a-halt).

By default the solver runs the machine literally, then tries compatible proofs if it reaches the step limit. Choose `--effort quick`, `standard` (default) or `exhaustive` to set the [limits](results.md#limits). Use `--steps N` alone for a literal run or add `--method auto` to try proofs after N steps.

To select a single method, choose one from [`prove`](#prove) or use `--method nested`, `packed` or `paired` for [compressed runs](results.md#compressed-scores).

## Analyze

`analyze` tries compatible proofs and scans open blank starts for growth. `--steps N` selects a literal run. Choose `--effort quick`, `standard` (default) or `exhaustive` for a bounded search.

## Search

[Generate neighbors, scan or rank](search.md). Pipe `TABLE [START]` lines to `score -`, `analyze -` or `prove -`. An omitted start means A and `--start` overrides all starts. Use `--json` for one result per line. The `--out` option requires a single table argument.

For many machines, use [batch simulation](batch.md) to give each the same step budget. For binary tables, [`decide --exact`](deciders.md#choose-the-starts) tries to prove one case per row.

## Prove

`prove` skips growth scans. Use `--method` to select `literal`, `frontier`, `trace`, `ngram`, `repwl` or `far`. The last three need a [C compiler](native.md).

## Verify

[Save, inspect or resume a result](results.md). `verify` replays the claim from the original input.

Use `--json` for scripts, `--human` for text and `bbsolver help COMMAND` for options. `bbsolver methods` lists all commands.
