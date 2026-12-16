# Replay compressed runs

[Overview](../README.md) · [Methods](methods.md) · [Trace plugins](plugins.md)

These methods start at cell 0 on a blank tape, in A unless you supply
`--start`. Save the discovery result in a fresh file and give the matching
checker the original table, start state and policy for missing instructions.
A successful replay verifies the result for those inputs.

| Method | Compact tables | Evidence | Engine |
| --- | --- | --- | --- |
| `discover-trace` | Binary, 1–8 states | `BBTRACE1` | Python |
| `sweep` | Binary, 1–8 states | `BBSWEEP1` | C++17 |
| `packed` | 2–10 symbols, up to 64 KiB | `BBPACK1`, `BBPACK2` | C++17 |
| `nested` | 2–10 symbols, up to 64 KiB | `NEST1`, `NESTP1` | Python |
| `paired` | 2–10 symbols, up to 64 KiB | `PAIR1` | Python |

Try `sweep` for periodic runs, `packed` for repeated fixed-width blocks,
and `nested` when the number of inner repetitions varies. For a binary
run that needs changes of block width, try `discover-trace`. The
`paired` method targets binary carries on opposite sides of the head.
If a search fails to find a proof, the question remains open.

## A binary halt with BBTRACE1

```sh
python3 -m bbsolver discover-trace 1RB---_1LZ--- --out halt.trace
python3 -m bbsolver check-trace 1RB---_1LZ--- --certificate halt.trace
```

Expect a halt after two steps with two ones. Here and in the
[proposer interface](plugins.md), missing instructions always execute
as `1RZ`.

To see the full record, add `--json` to either command. In this example
you should find `verdict=HALT`, `check=block-trace` and `args=["2","2"]`.
The two strings give the exact step count and final number of ones.

This complete trace uses just one block action. The machine enters a
two-cell word in A, executes both instructions and reaches Z.

```text
BBTRACE1 1RB---_1LZ--- A 2 1 2 2
```

An ASCII header gives the tag, table, start, initial width, number of
plain actions, total steps and final ones. Optional event lines insert
work at nondecreasing positions in the plain action sequence. Event
bodies add to the physical clock without advancing that sequence.

| Event | Interpretation |
| --- | --- |
| `R p w`, `D p w` | At position `p`, regroup to a multiple or divisor of the current width. Clear history. |
| `I p length copies` | Repeat a body of plain actions with fixed changes in run counts. |
| `O p length copies slopes…` | Reuse the last `length` plain actions and inner events in the current history, counting each inner event once. The slopes vary the inner counts. |
| `P`, `Q`, `C` | Repeat completed groups ending in outer events. These allow fixed counts, varying inner counts, or varying inner and outer counts respectively. |
| `S` | Repeat groups while protecting part of one stack and tracking newly emitted runs. |

The last four event types use position, history length in groups and
copy count. Both `Q` and `C` add slopes, while `S` takes a side
(0 left, 1 right) and a protected length before the slopes. Counts
are positive and slopes may be signed. See
[the replay implementation](../bbsolver/block_trace.py) for the
exact grammar and branch checks.

### Why replay can skip work

The checker keeps two stacks of fixed-width words, nearest first,
with the cells of each word in physical order. One action runs the
machine until the head leaves the word or halts. If the exit state
and direction match the entry, the same crossing applies to every
adjacent identical word in that finite run.

At a loop boundary the checker fixes the state, direction and word
sequence, leaving only the positive repetition counts free to vary.
If each iteration changes a count by a fixed amount, that count is an
affine function of the iteration number.

The checker replays the first and last iterations together. At each
branch they must expose the same word and agree on whether to consume
one word, the last word or the entire run. Because these tests are
equalities or inequalities on affine counts, agreement at both ends
enforces the same branch throughout. The checker also verifies the
proposed change after the body, so induction gives every intermediate
configuration.

For nested loops, counts can depend affinely on surrounding indices.
The checker applies the same tests at the boundary combinations for
the nested ranges. Summing affine costs over an affine number of copies
gives at most quadratic costs, and another level gives at most cubic
costs. Once the branches are verified, the checker sums these costs
with finite differences.

For `S`, replay prevents reads into the protected tail and accounts for
its final population. To accept the proof, the checker must recover
the first halt at the exact step and with the exact number of ones
declared in the header.

### Limits

* Choose widths from 1 to 4,096 with `--widths`. By default discovery
  tries 2, 6 and 4, allowing 90,000 plain actions per initial width.
  A header can specify at most 2,000,000 actions, and each literal
  block crossing has a 200,000-step ceiling.
* `--max-work` counts plain actions across all tested loop boundaries
  and defaults to 10,000,000. The file limit is 4 MiB and 100,000
  lines, with at most 8,192 digits per integer.
* The CLI uses a worker with a default deadline of 10 seconds and a
  384 MiB address-space limit where supported. Inspect `memory_limited`
  when present and increase `--seconds` or `--mem-mib` for larger replays.

## Native sweeps and packed words

These methods use separate [C++17 programs](native.md) for discovery
and replay. The default `--undefined stop` reports `UNDEFINED` before
executing a missing instruction. Use `--undefined 1RZ` on both commands
for a normalized halt. Explicit halts always include the final write
and move.

```sh
python3 -m bbsolver sweep discover 1RB---_1LZ--- --out sweep.txt
python3 -m bbsolver sweep check 1RB---_1LZ--- --certificate sweep.txt
```

`BBSWEEP1` records the table, start, policy, period width, terminal kind,
slot, clock, ones and head. The verifier receives only the setup and
width, reconstructs the observation and compares it with the claim.
Widths range from 1 to 8, with a default budget of 48,000,000 actions
and a 10-second deadline after compilation. The file limit is 256 bytes
and the maximum clock is 2⁶⁰.

For a tape with three symbols, use `packed`.

```sh
python3 -m bbsolver packed discover 2RB------_1LZ------ --out packed.txt
python3 -m bbsolver packed check 2RB------_1LZ------ --certificate packed.txt
```

Here the tape ends with one digit 1 and two nonblank cells.
`BBPACK1` covers binary tables, while `BBPACK2` adds the nonblank count
for larger alphabets. Each single-line record names the table, start,
policy, terminal kind, width, actions, clock and population fields.
Any repeat triples follow with the starting action, body length and
copy count. The verifier requires identical branch choices in the first
and last iterations and checks the exact time and population.

Words fit in 64 bits using the minimum whole number of bits per cell.
The checker accepts at most 8 MiB, 8,000,000 actions and 262,144 repeat
events, with clocks below 2¹²⁰. Use `--extended` for a larger discovery
budget and a 15-second deadline instead of 2 seconds. Checking defaults
to 10 seconds and compilation time is separate.

## Nested repeats and live checkpoints

```sh
python3 -m bbsolver nested discover 1RB---_1LZ--- --out terminal.json
python3 -m bbsolver nested check 1RB---_1LZ--- --certificate terminal.json
python3 -m bbsolver nested discover 1RB---_1LZ--- --prefix --out live.json
python3 -m bbsolver nested check 1RB---_1LZ--- --certificate live.json --prefix
```

The first pair checks a halt at step 2. The second checks a `PREFIX`
at step 1, in B with the head at cell 1 and the next instruction still
unexecuted. A checkpoint includes the full nonblank extent in word runs,
with `origin` giving the coordinate of the first stored word.

Both formats use one canonical JSON line with tag, table, start,
policy, width, endpoint and program. `NEST1` requires a terminal
observation and `NESTP1` requires a live boundary. Plain records advance
a specified number of word crossings, while repeat records use a fixed
body or a nested body whose inner copy counts vary by a fixed stride.
The checker validates branch choices and sums changes to both clock
and position. Missing instructions follow the same options as `packed`.

Discovery can group up to four returns to the same layout into one
outer repeat. With `--prefix`, a growing run can give a finite
checkpoint even when no run shrinks. Halting remains open.

The width defaults to one cell and must fit in a 64-bit word. Each
file can be up to 1 MiB, with clocks below 2¹²⁰. Each phase allows up
to 1,000,000 actions and 2,000,000 literal transition probes. The
`--max-steps` option counts those probes, so a checked run can be
longer.

## Paired carries

```sh
python3 -m bbsolver paired discover 1RB---_1LZ--- --out before.json
python3 -m bbsolver paired check 1RB---_1LZ--- --certificate before.json
```

Here `EXPLICIT` means the head is about to execute `B0` after one step,
with one mark on the tape and the head at cell 1. A literal run then
executes `1LZ` as step 2. Similarly, `MISSING` identifies the first
missing read. Both observations are **before** the terminal action.
For the counts after the write and move, use
[`score --method paired`](results.md#compressed-scores) on the table.

A `PAIR1` JSON line contains the table, start, carry rules, prefix,
optional period and claim. The verifier checks the digit and spacer
transitions on both sides, the restored middle and the cost and read
extent of each skipped carry. For `NH_DRIFT` it also checks a nonzero
translation preserving the whole half-line needed by the next period.
In that case the reported coordinates and population describe the start
of the period.

Discovery allows up to 120,000 actions, with a file limit of 1 MiB and
clocks of at most 4,096 bits. The `--max-work` option defaults to
2,000,000 units per phase and is capped at 8,000,000.
