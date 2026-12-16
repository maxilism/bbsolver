# Search nearby machines

Start with a table you understand. Change one instruction at a time
and keep the five most interesting runs for a closer look.

```sh
python3 -m bbsolver search neighbors 1RB1LB_1LA1RZ --tables > nearby.txt
python3 -m bbsolver search rank nearby.txt --top 5 --steps 10000 --human
```

The first command writes 21 tables. The second runs each from blank
tape. It keeps runs that reach a budget and orders them by observed
growth. When all scores are zero, you get the first five such runs in
input order. A growing machine can run forever.

## Vary a table

By default, `neighbors` changes one working instruction and leaves
every halt and missing instruction in place. Use `--radius 2` for
one or two edits. Add `--move-halt` to also try moving a single
stop (`---` or an instruction ending in Z) to a working slot. The old
stop becomes a working instruction. The seed is always excluded.
Try `--limit 1000` before generating a large neighborhood.

## Keep every observation

```sh
python3 -m bbsolver search scan nearby.txt --start all --json > scan.jsonl
python3 -m bbsolver search rank scan.jsonl --top 3 --tables
```

Both commands take a compact table, a file or `-` for standard input.
Use one table per line with an optional start, as in `1RB1LB_1LA1RZ B`.
The default start is A. An explicit `--start` overrides the file.
The commands can also read their own JSON Lines. They take the table
and start, then rerun the machine under the current options. Saved
scores and limits cannot override your choices.

Use `--json` for one record per line or `--human` for summaries.
Use `--pairs` for one `TABLE START` per line, including start A.
`--tables` omits A and appends any other start. With `neighbors`
or its alias `nearby`, `--pairs` uses A for a table and the saved
start for a [result file](results.md).
The default is a summary on a terminal and JSON Lines in a file.

* `--unique` keeps the first reachable graph for each start up to
  state renaming and left-right reflection. It stores one key per
  distinct graph. Omit it for large streams with little duplication.
* `--steps` defaults to 300,000 moves and allows up to 10 million.
  `--span` limits the visited width to at most 4,096 cells. The
  context width defaults to eight and must fit within the span.
* Tables can have 1 to 256 working states and 2 to 10 symbols.
  A missing instruction stops before the move unless you select
  `--undefined 1RZ`.
* `--backend auto` tries the C walker and falls back to Python.
  Select `--backend python` for literal replay. For large batches,
  `rank --prefilter` can remove early terminals using `c`,
  [`cuda` or `cuda-auto`](batch.md#run-a-cuda-batch), `jax-cpu`,
  `jax-gpu` or `jax-tpu`. The prefix ends by the
  first possible width limit. C and CUDA return one byte per machine
  indicating whether it reached the step limit. Survivors start over for scoring.
  The accelerator runs only that prefix. Setup and replay cost time,
  so measure performance on your own input.

## Read a signal

When the head visits a new outer cell, the scanner records the side,
state and a short string of symbols going inward. Each distinct
combination has its own five most recent visits. The witness records
the first window in the strongest tier reached by that run.

1. **Accelerating** compares the five tape widths. The four gains
   have three successive differences, all positive and strictly
   increasing.
2. **Geometric** also requires the three differences to form a
   geometric progression.
3. **Retreat** adds a condition on the far end of the tape. The
   lengths of the four matching prefixes between consecutive visits
   decrease by a constant positive amount and end at four or more.

Use `--hits-only` for the strict retreat test. Ranking breaks ties by
the number of retreat, geometric and accelerating windows, in that
order. Exact ties keep input order. A terminal run may still carry
a historical witness. Its final signal is `none` and rank drops it.

The five-visit test comes from Jeff Ketchersid's
`busy-beaver-notebook`, in `workspace/bb7_holdouts/frontier`
at revision `c905c13b0132`. The weaker tiers let you inspect near misses.

## Try a shorter tape

Use `--probe-steps 100000` to try one extra run from the recorded
window. The probe removes an even number of copies of a repeating
block, first trying the shared far end and then the working end.
It records the cut or reports `NO_CUT`. The nested `probe` record
describes a prepared tape. Its outcome cannot establish what happens
from blank and has no effect on ranking.

## Follow up

A step or span limit leaves halting open. An infinite machine can
match every tier, and a long halter can miss them all. Keep the
original list. Use the [priority option](deep-priority.md) to try
promising cases earlier without dropping any others. For a checked
verdict on a binary table with up to eight states, use
[decide and check-cert](deciders.md).

Use `--pairs` to send the ranked starts to `decide`. If you saved
`--tables` output, use [`decide --exact`](deciders.md#choose-the-starts)
so a bare table starts only in A. By default `decide` expands it to
every live state. This example uses the binary tables in `nearby.txt`.

```sh
python3 -m bbsolver search rank nearby.txt --start all --steps 10000 --top 5 --undefined 1RZ --pairs > shortlist.txt
python3 -m bbsolver decide shortlist.txt --effort quick --cert-out proofs.txt
python3 -m bbsolver check-cert proofs.txt --checker both
```

Both text formats preserve `---` in the original table. They carry
no missing-slot policy. Select `--undefined 1RZ` when screening for
`decide` because it counts a missing instruction as a write, move
and halt. Keep the JSON Lines output to retain the screening options.
