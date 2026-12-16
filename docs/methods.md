# Choose a method

[Usage](usage.md) · [Results](results.md) · [Notation](machines.md) · [Performance](#measure-throughput)

Use `analyze` for one machine and `verify` for a saved proof.

Browse commands with `python3 -m bbsolver help`. For a worked example
and the available options, give the command name and any action.

```sh
python3 -m bbsolver help run
python3 -m bbsolver help nested discover
```

You can also put `--help` at the end, as in `nested discover --help`.
Use `python3 -m bbsolver commands --json` for a list of methods and
their requirements. Both `doctor` and `hardware` provide the same
[environment checks](native.md).

| Question | Method | What success establishes |
| --- | --- | --- |
| What happens within a fixed budget? | [run](machines.md), [batch](batch.md) | One observation per supplied input |
| How long does it run and what remains on the tape? | [score](usage.md#score), [verify](results.md) | Exact steps, ones and nonblank cells at a halt |
| Which machines should I try first? | [search](search.md), [deep priorities](deep-priority.md) | An order for further work based on observed growth |
| Does a binary machine halt from blank? | [decide, check-cert](deciders.md) | A checked halt or one of several nonhalting proofs |
| Can I run longer by reusing blocks? | [accel, deep](deciders.md) | A replayed result or an observation marked as unverified |
| Can I save a compact proof of a long run? | [discover-trace, sweep, packed, nested](block-traces.md) | A checked terminal result or an explicitly requested checkpoint |
| Does a pattern drift? Where is the head just before a halt? | [paired](block-traces.md#paired-carries) | A repeatable shift or a read before the final move |
| Does the head reach a cell? | [reach](#first-arrival) | First live arrival |
| Does an outward pattern repeat forever? | [frontier](#outward-motion) | A repeating shift reachable from blank tape |
| Does a segment repeat with extra cells? | [crossing](#repeated-edge-crossings) | A local rewrite or an inductive return |
| Can a sequence of binary decrements be skipped? | [countdown](#binary-countdowns) | A terminal result, loop or verified prefix |
| Can I test fewer cells later? When does a pattern occur? | [guard](#events-and-delayed-tests) | An all-tapes equivalence or exact blank event times |
| Do two runs meet? | [sync](#compare-runs) | Finite matches across tables or a common future on one table |
| What happens across a block of variable length? | [sym-run](#symbolic-windows) | A symbolic rule with finite literal tests |
| Can I supply my own trace search? | [plugins, propose](plugins.md) | A block trace accepted by the built-in checker |

## Save results for a script

The certificate examples below and in the [block trace guide](block-traces.md)
show a short summary in a terminal. For the full record, add `--json` or
redirect the output. Choose `--human` to keep the summary when piping to
another program.

For `decide` and `check-cert`, redirected results default to
[tab-separated rows](deciders.md#choose-a-result-format).
To save proof files for replay, use the output options below.

## Check the assumptions

The binary tools `decide`, `check-cert`, `deep`, `accel`, `discover-trace`,
`check-trace`, `propose` and `sweep` use compact tables with 1–8 live
states. The methods below support 2–10 symbols, with these limits on
table size.

| Methods | Table format and limit |
| --- | --- |
| `reach`, `crossing`, `countdown`, `sync` | Compact, up to 64 KiB |
| `guard` | Compact, up to 8,192 ASCII characters |
| `frontier` | Compact or [JSON rows](machines.md), up to 60,000 bytes after JSON escaping |
| `sym-run` | Compact or JSON rows |

Unless specified, the examples start in A at cell 0 on blank tape.
Keep the original inputs with the certificate, especially if you
provide a different start, a prepared tape or just a window.

* **Check the missing instructions.** The binary deciders, `deep`, `accel`
  and the `BBTRACE1` tools always replace `---` with `1RZ`. Commands
  offering `--undefined` default to stopping before a missing instruction.
  Both `paired` and `sym-run` observe terminal reads before the final action.
* **Save the evidence.** The examples below use `--out FILE` to write a
  certificate. For [binary deciders](deciders.md) use `--cert-out FILE`.
  Choose a fresh file and preserve its exact contents, including the final
  newline. A digest identifies the bytes you received.
* **Replay the certificate.** Give the checker `--certificate FILE` along
  with the original table, start, policy and goal. A positional filename
  also works. If the output encodes large numbers as decimal strings,
  compare them as integers. Set budgets when checking unfamiliar inputs,
  as replay can take substantial time and memory.
* **Read the result.** Inspect `verdict` or `status` because an inconclusive
  command may exit with code 3 or return zero. Both `STEP_LIMIT` and
  `UNKNOWN` leave the question open. A `REJECTED` result means the
  submitted evidence failed verification.

## First arrival

```sh
python3 -m bbsolver reach discover 1LA--- --target -7 --out arrival.json
python3 -m bbsolver reach check 1LA--- --certificate arrival.json --target -7
```

`ARRIVED` means the head reached −7 in a live state for the first time,
after seven moves here. Moving into Z would leave no live state at the
destination. Once the head arrives, its next instruction may still be
missing or halting.

Choose a target from −5,000,000 to 5,000,000 and use `--max-steps` to
bound the literal prefix. A result with `kind=rank` uses induction after
that prefix and may omit the total step count.

## Outward motion

This one-state machine writes 1 and moves right on every blank cell.
To prove it runs forever, first save a certificate and check it against
the table. The third command explores just one period.

```sh
python3 -m bbsolver frontier discover 1RA--- --out outward.json
python3 -m bbsolver frontier check 1RA--- --certificate outward.json
python3 -m bbsolver frontier local 1RA--- --state A --side R --period 1
```

The first two commands should give `NH_FRONTIER`. The checker verifies
how the machine reaches a fresh cell from blank and returns to the
same state farther out. Here each period takes one step to the right.
The next cell is blank, so the same argument applies again.

The `--out` file contains the certificate alone. The checker also
accepts the full JSON result from `frontier detect`, which remains
available for scripts. If no proof is found, `discover` reports
`UNKNOWN` and exits with code 3.

The `local` command skips the prefix. Its `LOCAL_ONLY` result assumes the
proposed starting context, with `--marker` supplied nearest cell first.
Increase `--max-marker` if the period reads farther back or
`--max-period` if the return takes longer. The `--max-work` option bounds
total work for each command.

## Repeated edge crossings

```sh
python3 -m bbsolver crossing prove 1LB1RA_0RA1LB --goal grow --begin 6 --end 12 --cut 1,2 --out grow.json
python3 -m bbsolver crossing check 1LB1RA_0RA1LB --certificate grow.json --goal grow --iterations 10
```

At time 6 the head is in A at cell 0 on a run of two ones. It returns
there at time 12 with three ones. The two edges of the interval
`[1,2)` have the same sequence of crossing directions and states, so
duplicating the cell between them adds two moves to the next round trip.
The checker verifies that the expanded endpoints link up for every
iteration, giving `NH_CROSSING`. Ten transfers from time 6 yield
12 ones at time 156.

To find cuts on a blank run, try `crossing discover TABLE --auto --out FILE`.
If you know the times, replace `--auto` with `--begin T --end U`. A manual
proof allows up to four ordered, disjoint cuts and an end time up to
100,000.

Choose `--goal local` for a family of segments. Both `LOCAL_CROSSING`
and the optional `--restore` check concern only the local change.
A growth proof starting on supplied marks gives `NH_PREPARED` for
that input.

## Binary countdowns

```sh
python3 -m bbsolver countdown discover 2LB1RA2RA2LB_1LC1LB3LB---_0RA--------- --start B --out counter.json
python3 -m bbsolver countdown check 2LB1RA2RA2LB_1LC1LB3LB---_0RA--------- --certificate counter.json --start B
```

Here two of the four tape symbols encode bit values. The checker replays
the launch from blank, verifies how individual blocks transform on each
pass and counts repeated traversals in groups. The example proves
`NONHALT` by showing that the same rewrite remains possible as the tape
grows. Other conclusions include a repeated configuration, `HALT` or
`UNDEFINED`.

If the solver saves a finite frontier with `UNKNOWN`, the certificate
verifies only that prefix. Both commands accept `--max-rewrites` up to
320.

## Events and delayed tests

Use a label, a colon and a pattern with the scanned digit in brackets.
A question mark can stand for an unspecified neighbor. Quote the pattern
to avoid shell expansion.

```sh
python3 -m bbsolver guard discover 1RB---_1LZ--- 'A:[0]0' --delay 1 --out test.json
python3 -m bbsolver guard check 1RB---_1LZ--- 'A:[0]0' --certificate test.json --event 'B:[0]' --delay 1
```

In this example, the test looks for a zero under the head and a zero
to its right in A. It succeeds exactly one move before the machine reads
a zero in B. The `GUARD_EQUIVALENT` verdict establishes both directions
for every initial tape from the requested start, ruling out any earlier
occurrence of the delayed event. You can choose a delay of 1 to 24 moves.

To find out how often a pattern occurs on blank tape, ask for its exact
event times.

```sh
python3 -m bbsolver guard blank 1RB---_1RB--- --event 'A:[0]' --prefix 1 --out times.json
python3 -m bbsolver guard check-blank 1RB---_1RB--- --certificate times.json --event 'A:[0]'
```

The `BLANK_EVENTS` result lists every occurrence of each requested
event. Here A reads zero only at time 0. The checker replays the prefix
and rules out later hits using a closed set of possible positions,
unless the prefix already covers every live observation. Specify up to
eight distinct events and a prefix of at most 10,000 observations.

## Compare runs

```sh
python3 -m bbsolver sync discover 1RA--- 1RB---_1RB--- --candidate-start B --states A:B --site right --count 4 --out match.json
python3 -m bbsolver sync check 1RA--- 1RB---_1RB--- --certificate match.json --candidate-start B --states A:B --site right --count 4
```

In this `MATCHED_LANDMARKS` example, the checker compares the entire
tape at four consecutive selected visits. State A corresponds to B and
the head is strictly right of the nonblank cells. The two tables may
still behave differently after these visits.

The comparison allows translation by default. Use `--absolute` to require
identical head positions or `--seek` to allow unmatched early candidate
visits. Limits are 1,024 visits and 100,000 moves per run.

For `sync` and `crossing`, supply sorted marked positions with
`--ones=-2,3` or digit assignments with `--cells=-2=2,3=1` on an appropriate
alphabet. Use at most 1,024 distinct cells from −8,192 through 8,192.
`sync` also accepts `--candidate-ones` or `--candidate-cells`.

```sh
python3 -m bbsolver sync group 1RB---_1RB--- --out joins.json
python3 -m bbsolver sync check-group 1RB---_1RB--- --certificate joins.json
```

`JOINED_STARTS` compares blank runs on **one table**. In this example A
and B join after one move. Once the state and head-relative tape agree,
determinism gives a common continuation.

Each row lists the member, representative, representative cut time,
member cut time, clock offset and position offset. Add the offsets to
the representative from its cut onward. Different groups may still meet
later.

## Symbolic windows

```sh
python3 -m bbsolver sym-run 1RA1RA '[A] 0 1^N 0' --max-n 4
```

Place the state marker before a literal cell. Here the machine changes
both zeros to ones and exits right with `1^(N+2)`. To cross a block of
unknown length, each move must preserve the symbol, direction and
state. This restriction justifies induction on the block length.

The separate literal check covers five assignments here. With several
names, the number of tests is `(max_n + 1)^names`. Inspect `replay_ok`
and any `mismatch`. The symbolic argument depends on the implementation,
and testing finitely many lengths alone cannot establish a universal
result.

In this command `HALT` means the head read a Z transition or `---` and
stopped before writing or moving. The `halt_cell` field counts input
tokens from zero, excluding the marker and counting each block once.

## Measure throughput

Run the source benchmark with the backends you want to compare.

```sh
python3 tools/benchmark.py --backends python,c --size 128 --steps 1024
```

The benchmark compares each backend with Python on the same inputs.
Choose a workload with `--workload mixed`, `scan` or `both`. Timings cover
`run_batch` on parsed machines and collection of the output list.

The first call may include compilation or device setup, and existing
caches can affect the result. To measure startup for each workload,
run the two workloads in separate processes. Compare those first calls
separately from the median of warm runs.

Use `--json` to save samples and hashes of the inputs and results.
When reporting measurements, include the version, seed, batch size,
workload, step limit and actual backend. The total number of transitions
executed matters when some machines stop early.
