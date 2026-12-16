# Decide and replay binary machines

[Overview](../README.md) · [Native setup](native.md) · [Block traces](block-traces.md)

Use this workflow for compact **binary tables with 1 to 8 live states**
starting on a blank two-way tape. To search, you need a
[C compiler](native.md). To check someone else's proof, you can
use Python alone.

The deciders replace every missing instruction `---` with `1RZ`,
so the final write and move count as a step. For a literal comparison,
use `run --undefined 1RZ`.

## Classify a file

```sh
python3 -m bbsolver selftest
python3 -m bbsolver decide examples/pairs.txt --effort quick --cert-out claims.tsv
python3 -m bbsolver check-cert --certificate claims.tsv --checker both
```

The first command runs small checks of the native simulators, deciders
and verifiers. The next two classify the three inputs in the
[example file](../examples/pairs.txt) and replay the saved evidence.

You should see two `HALT` verdicts at step 2 with two ones each, one
`NH_GRAPH` and three `OK` records on replay. The first halt executes an
explicit transition into Z, while the other executes a replacement for a
missing entry.

* Write `TABLE START` on each line with one live letter for `START`.
  Blank lines and lines starting with `#` are ignored. Use `-` to read
  standard input. [Choose the starts](#choose-the-starts) before
  passing bare tables to `decide`.
* Use `--out` for results and **`--cert-out` for replay**. The certificate
  stream includes each prover claim with its evidence, even a rejected
  proposal. It omits unknowns and can follow stage order. Choose separate
  paths for the input, results and evidence because the solver replaces
  existing output files.
* The `decide` command defaults to `--checker c` and needs C even if you
  choose a Python checker. By default, `check-cert` selects `auto` and
  reports the actual choice in its summary. It uses both checkers when
  C builds and Python alone otherwise. Use `--checker both` to require
  both implementations.

To replay the proof on a machine without a compiler, copy the claim
stream and use the Python checker.

```sh
python3 -m bbsolver check-cert --certificate claims.tsv --checker py
```

An `OK` record means every selected checker accepted the claim.
`FAIL` means a rejection and causes exit code 1, while `UNK` means
the record makes no claim.

Compare the table, start, verdict, arguments and record count with your
expected results. A search may leave every input unresolved, in which
case an empty file is valid. Empty files and files containing only
comments report zero claims. The checker can skip unrelated text between
claims and cannot detect omitted claims from the remaining evidence.
If it finds other data but no verdict records, it exits with code 2.
Make sure you passed the file saved by `--cert-out`.

## Choose the starts

By default, `decide` runs a bare table or `TABLE *` from every live
state. Use `--exact` for one run per input row. It keeps explicit
starts, uses A for a bare table and rejects `*`. Input order and
duplicates are preserved.

```sh
printf '%s\n' '1RB---_1LZ---' '1RB---_1LZ--- B' | python3 -m bbsolver decide - --exact --effort quick --human
```

The first run starts in A and halts after two steps. The second
starts in B and halts after one. With a single table on the command
line, you can also choose a state with `--start B`.

## Choose a result format

Both commands print readable results in a terminal. Pipes, redirected
output and `decide --out` default to tab-separated rows. To select a
format explicitly, use `--human`, `--tsv` or `--json`. With TSV and JSON,
the summary goes to standard error.

```sh
python3 -m bbsolver decide examples/pairs.txt --effort quick --json
python3 -m bbsolver check-cert --certificate claims.tsv --json
```

With `--json`, `decide` writes one object per input pair in order.
Its `status` is `HALT`, `NONHALT` or `UNKNOWN`. The `verdict` field names
the method and `args` contains its values as strings. For `HALT` the
step count comes first and ones second. On replay, `check-cert` reports
each record's outcome in `tag`. For a malformed header it can return
the raw `fields` instead of a table and verdict.

## Choose an effort level

| `decide --effort` | Work attempted on unresolved pairs |
| --- | --- |
| `quick` | Graph and cycle checks, up to 100,000 literal steps and a short n-gram search |
| `standard` (default) | Adds repeated words, history and position tags, and finite automata with up to five states |
| `deep` | Adds a billion-step stage and automata with up to seven states |
| `wide` | Extends standard with more word lengths, thresholds, n-gram settings and the billion-step stage |

After `quick`, the stronger presets try small repeated-word and n-gram
searches before simulating a million steps. The stage appears as
`short-closures` in results.

For batches of edits, keep related tables together. A worker can reuse
its last small result for the same start if every instruction read by
simulation and proof search agrees. The checker still verifies each
claim against its own table.

Start with a small sample because the larger profiles can increase
runtime and memory use sharply. The default is one prover thread.
Increasing `--threads` requires OpenMP and uses additional memory.
For large collections, split the input into files and retain the
corresponding list of inputs with each stream.

## What the checker verifies

Each header begins with the tab-separated fields `V TABLE START VERDICT`
followed by the arguments below. Write numeric arguments as unsigned
decimal integers below 2⁶³ without leading zeros. Use LF or CRLF line
endings and place any evidence lines immediately after the header.

| Verdict | Arguments | Additional lines |
| --- | --- | --- |
| `HALT` | `steps ones` | None |
| `NH_GRAPH` | None | None |
| `NH_CYCLER` | `t0 t1` | None |
| `NH_TC` | `side t0 t1` | None |
| `NH_NGRAM` | `n k countL countR countM [B]` | `L`, `R`, `M` |
| `NH_REPWL` | `length threshold nodes` | `W` |
| `NH_FAR` | `orientation N` | `F` |

The checker requires the declared number of entries on each `L`, `R`,
`M` and `W` line and rejects duplicates. Write hexadecimal fields as
unsigned values below 2⁶⁴ using only hexadecimal digits. Leading zeros
are allowed in those fields, but signs, prefixes and digit separators
are invalid.

### Direct replay and repetition

For `HALT`, the checker runs from blank to the first halt and counts
ones. For `NH_GRAPH`, it explores both outgoing edges of every reachable
state, even if one symbol never occurs there. If no edge enters Z, no
run from the given state can halt.

For `NH_CYCLER`, the checker runs to two distinct times with identical
live state, head and full tape. Determinism then makes the intervening
segment repeat forever.

For `NH_TC`, the head sets new records in the same direction at both
times. The checker compares the live state and all cells back from
the two frontiers as far as the period reads. Because each exterior
is blank, the next period follows exactly the same moves translated by
the distance between frontiers. Induction repeats this translation.

### Closed position sets

`NH_NGRAM` describes each local position by the state, scanned symbol
and nearest `n` cells on both sides. Lines `L` and `R` list the possible
side words, while `M` lists triples of the packed control field and
two words. Entries use hexadecimal with colons between the components
of a triple.

Optional tags encode position modulo `B` and a rolling summary of
recent visits. Each cell reserves four bits per history slot. With
eight states, the code for H reading 1 takes five bits, so distinct
histories can share a tag. The checker uses the live state and the
exact symbol bit to select each instruction. It must cover all
compatible extensions even when tags coincide.

The limits are `0 ≤ k ≤ 4` history slots and `1 ≤ B ≤ 15`. Each word
uses `n × (1 + 4k)` bits, at most 60 without position tags or 56 with
them.

The checker requires the blank initial data, excludes halting transitions
and checks each move with every compatible overlapping extension of the
newly exposed side. Such an extension always exists for the real run
because the checker also verifies the new word on the opposite side at
each push. The closed sets therefore continue to cover every actual
position.

### Repeated words

`NH_REPWL` partitions the tape into blocks of 1 to 24 cells. A `W` line
lists configurations of the form `state-direction|left|right`, such as
`A>||` for the blank start. The direction `>` enters the right stack
and `<` enters the left.

Each stack lists comma-separated `word:count` runs, nearest first.
The C checker accepts up to 96 runs per stack. Use the Python checker
alone for longer stacks. An exact count is a positive decimal integer
below 2⁶³. Both checkers allow leading zeros here. A `+` means at least the threshold.
Removing a block from such a run can leave it above or at the threshold,
or bring it exactly one block below.

The checker tests both possibilities and executes each block until
exit, halt or a forced internal repeat. Every exit must lead to a
listed configuration and no case may halt. This covers the concrete
run, including an infinite loop confined to one block.

### Finite automata reduction

`NH_FAR` describes a set containing every configuration that could
eventually halt. A deterministic automaton summarizes the tape left
of the head. A nondeterministic automaton starts at `q × Q + f`, where
`q` is the summary, `Q` the number of live machine states and `f` the
current state. It reads from the head to the right. Orientation `R`
mirrors the machine first.

Line `F` contains the deterministic transition digits, two comma-separated
rows of hexadecimal transition masks and an acceptance mask. State
`N × Q` is an accepting sink, with limits `1 ≤ N ≤ 10` and
`N × Q + 1 ≤ 64`.

The checker verifies blank padding, inclusion of halting steps and
closure under predecessors in both directions. Following a hypothetical
halting computation backward would put its initial configuration in
this set. The checker requires the blank start to lie outside the set,
ruling out that computation.

## Accelerate one run

```sh
python3 -m bbsolver accel 1RB---_1LZ--- --seconds 2 --replay-cap 1000 --json
```

`accel` saves the result of entering a block in a given state from a
given side and builds larger blocks from smaller ones. The command
tries C when available. To force a choice, use `--native` or `--python`
and check `engine` in the output.

The example requests JSON to expose the replay details. By default
`accel` gives a short summary in a terminal and JSON when redirected.
Use `--human` to save the summary instead.

**For a strict step limit, use `run --steps`.** The accelerated simulator
checks `--max-steps` between block transitions. Even the first crossing
or a cached one can carry the run past the requested threshold, and
the two engines may stop at different times. Read `steps_simulated`
for the actual count or the second observation time of a detected cycle.

The `--mem-mib` option budgets the native tables, with 64 MiB by default.
The simulation time budget excludes compilation, literal verification
and optional cross-checking.

A `HALT` or `NH_CYCLER` with `check=replay` has passed literal replay.
Beyond the replay cap the verdict can end in `_UNVERIFIED`. Even
`xcheck:agree` records only agreement with a second simulation.
Set `--replay-cap` for a realistic replay cost and `--xcheck-seconds 0`
to skip that extra comparison. A [block trace](block-traces.md) can
sometimes verify a run beyond the literal cap.

## Resume a staged run

```sh
python3 -m bbsolver deep examples/pairs.txt --out session --stages 1000 5000 --method raw
```

The `deep` command accepts explicit `TABLE START` pairs or tab-separated
`ID TABLE START` rows. Supply a unique, stable ID for each case or let
the solver use the line number for plain pairs. To resume, repeat the
same command with the same directory and case list. The solver rejects
a reused ID with a different table or start. Allow only one process to
write each run directory.

The default `auto` method tries literal and accelerated execution as
needed. Each stage budget counts literal steps or sets a comparable
time allowance for acceleration. Use `--jobs 1` to run one case at a time.
Only unresolved cases advance. On restart, the solver skips
completed stages and starts an interrupted case from step zero for
that stage.

Inspect `results.tsv` for the method (`m=`) and check (`c=`) on each row.
A budget of zero marks the initial probe. While `status.json` tracks
progress and `DONE` marks the end of the schedule, the final summary
can still contain errors, unknowns and unverified claims.

Use `--trace-seconds` to enable trace discovery, which saves files in
`traces` and records attempts in `trace-results.tsv`. To replay saved
positive traces, add `--check-traces` with the same case file and
directory.
