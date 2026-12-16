# Tables, tapes and literal runs

[Overview](../README.md) · [Choose a method](methods.md)

The Python interpreter supports deterministic machines with a two-way
tape, 2–10 symbols and one or more live states. It has no fixed state
limit beyond available memory. [Batch runs](batch.md) and
[proof methods](methods.md) have their own limits.

## Write a transition table

In `1RB---_1LZ---`, each row represents a live state and each column
corresponds to the symbol under the head.

| State | Read 0 | Read 1 |
| --- | --- | --- |
| A | `1RB` | `---` |
| B | `1LZ` | `---` |

* Separate rows with `_` and give each row the same number of columns,
  from 2 through 10. The first column always reads the blank symbol `0`.
* Each instruction gives the digit to write, the direction to move one
  cell (`L` or `R`) and the destination. Choose a digit from the table's
  alphabet and a state from its rows, or use uppercase `Z` to halt after
  moving.
* State labels are case-sensitive. Number live states from zero, using
  `A`–`Y` for 0–24, `a`–`z` for 25–50, then `[51]`, `[52]` and so on.
  Quote bracketed names in the shell.
* Write `---` for a missing instruction and check how your chosen method
  interprets it. A table can start with `---`. If an option accepts
  several values, put `--` before the table to end option parsing.

The literal interpreter also accepts JSON rows with zero-based integer
destinations, the string `"Z"` for halt and `null` for missing entries.
The first example below uses the same table as above. The second shows
how to pass a table that starts with a missing instruction.

```sh
python3 -m bbsolver run '[[[1,"R",1],null],[[1,"L","Z"],null]]' --steps 2
python3 -m bbsolver run ---1RZ --steps 3
```

## Set initial conditions

By default `run` starts in A with the head at cell 0 on an all-zero
tape. To change the initial state, use `--start`. A word supplied with
`--tape` begins at cell 0 even if `--head` is negative, and cells
outside the word stay blank until written.

```sh
python3 -m bbsolver run 2RB------_1LZ------ --steps 2 --tape 01 --head -1
```

A writes 2 at −1, then B writes 1 at 0 and moves back to −1. The
original 1 at cell 1 remains, so the tape has two ones and three
nonblank cells. Only the digit 1 contributes to `ones`.

| Literal status | What happened |
| --- | --- |
| `HALT` | A transition entered Z. The final write and move count as one step. |
| `UNDEFINED` | The next instruction is missing. The tape, head and step count stay unchanged on that read. |
| `STEP_LIMIT` | There is a next instruction but the execution budget is exhausted. |

The step limit counts **executed transitions**. A missing entry is
observable even at the limit with the default `--undefined stop`,
whereas `--undefined 1RZ` needs one available step for the replacement.

## Read the result

In a terminal, `run` gives a short summary. Redirecting or piping the
output gives you JSON. To choose either format explicitly, use
`--human` or `--json`.

```sh
python3 -m bbsolver run 1RB---_1LZ--- --steps 2 --tape 1 --undefined 1RZ --json
```

Here the missing instruction becomes a one-step halt with
`"halt_kind":"normalized"`. With `--undefined 1RZ`, this field is
`"explicit"` for a halt in the original table and `null` for a run
that reaches its step limit.

The CLI defaults to 100,000 steps and tries C for budgets of 100,000
or more. You can choose Python with `--no-fast` or require the
[native interpreter](native.md) with `--fast`. The JSON field `backend`
tells you which interpreter ran.

## Use the public Python API

[Analyze and verify a saved result](examples.md#python)

The same two-step machine works directly in Python.

```python
from bbsolver import Machine, run

machine = Machine("1RB---_1LZ---")
result = run(machine, steps=2)
assert (result.status, result.steps, result.ones, result.head) == ("HALT", 2, 2, 0)
assert run(machine, steps=2, tape="1").status == "UNDEFINED"
```

To build a machine from rows, use `None` for each missing entry.
You can stop at that entry or supply the replacement rule.

```python
from bbsolver import Machine, RunResult, run

machine = Machine([[[1, "R", 1], None], [[1, "L", "Z"], None]])
assert machine.states == machine.symbols == 2
assert machine.to_text() == "1RB---_1LZ---"
assert Machine.from_text(machine.to_text(compact=False)) == machine

observation = run(machine, 0, start=0, tape="1")
assert isinstance(observation, RunResult)
assert (observation.status, observation.steps) == ("UNDEFINED", 0)

completed = run(machine, 1, tape="1", undefined="1RZ")
assert (completed.state, completed.halt_kind) == ("Z", "normalized")
assert completed.to_dict()["head"] == 1
```

Use `Machine(source)` to validate text or a list of JSON-style rows.
The alternative constructor `Machine.from_text(text)` accepts only text.
Both store the table as an immutable tuple of rows in `machine.table`.

Entries are `None` or `(write, direction, destination)`, with −1 for
left, +1 for right and destination −1 for Z. By default `to_text()`
emits compact text through 51 states and JSON thereafter. Pass
`compact=True` or `False` to force a format.

```text
run(machine, steps, *, tape="", head=0, start="A", undefined="stop", fast=False)
```

Pass a `Machine` or table text and a nonnegative step bound. Optional
arguments let you set the initial tape digits, integer head position
and start state by label or index. Python uses the reference interpreter
by default. Setting `fast=True` requires a native build and introduces
[additional range limits](native.md).

The immutable `RunResult` includes `status`, `steps`, `state`,
`state_index`, `head`, `ones`, `nonblank` and `halt_kind`. A halt has
index −1 and kind `"explicit"` or `"normalized"`, while other statuses
have `halt_kind=None`. Use `to_dict()` for a fresh JSON-compatible object.

For a stream of blank starts, [run_batch](batch.md#use-python) yields
one `RunResult` per input in order.

### Score a machine

```text
score(machine, *, start="A", tape="", head=0, undefined="stop",
      effort="standard", method=None, steps=None)
```

Pass a `Machine` or table text. The returned dictionary includes the
input, attempts and any proof. Pass it to `verify` for an independent
check or to `save` for [later replay](results.md).

```python
from bbsolver import score, verify

result = score("1RB1LA2LC_2LA2RB1RB_1RZ0LB0RC", method="nested")
checked = verify(result)
assert (checked["status"], checked["verdict"]) == ("VERIFIED", "HALT")
assert (checked["steps"], checked["ones"], checked["nonblank"]) == (
    "452196003014837", "25", "21264944"
)
```

This proof uses [nested repeats](block-traces.md#nested-repeats-and-live-checkpoints).
Compressed proofs store counts as decimal strings. Literal runs use
integers. Check the verdict before using these counts as a score.

## Check certificates from Python

When calling [proof methods](methods.md) from Python, inspect
`verdict` explicitly. A search can return a result object even when
it finds no certificate.

```python
from bbsolver import frontier, nested

drift = frontier.detect("1RA---", "A")
assert drift.verdict == "NH_FRONTIER" and drift.certificate is not None
proof = frontier.check("1RA---", "A", drift.certificate)
assert proof.verdict == "NH_FRONTIER"

table = "1RB---_1LZ---"
halt = nested.discover(table, start="A")
assert halt.verdict == "HALT" and halt.certificate is not None
replay = nested.check(table, halt.certificate, start="A")
assert (replay.verdict, replay.steps, replay.ones) == ("HALT", 2, 2)
```

`frontier` takes a certificate dictionary. In the `nested`, `paired`,
`sweep`, `packed`, `countdown` and `reach` modules, `discover` and
`check` use ASCII certificate strings. Save `result.certificate` for
later verification because the `to_dict()` summaries of these modules
include only a digest of the evidence.

Keep the original inputs with each certificate. For instance, `reach`
requires the same signed `target` during discovery and checking.
Use `help(nested.check)` or the corresponding function in another module
for keyword arguments and limits.

## Normalize state and symbol names

```sh
python3 -m bbsolver canonicalize 1LB---_1RZ---
python3 -m bbsolver canonicalize 1RB---_1LZ--- --check-only
```

The first command mirrors the machine so its first move goes right,
then the second verifies the resulting table in tree normal form (TNF).
Both commands trace a run from blank. By default the first instruction
must be `1RB`. The solver numbers states by first entry and nonblank
symbols by first write, keeping unseen states and symbols in their
original relative order.

* Save `state_map`, `symbol_map` and `mirrored` with the table. Renaming
  symbols can change which digit counts as a one, and mirroring negates
  head coordinates.
* Choose the original entry for renumbering with `--start`. When you use
  `--check-only`, the solver verifies the given numbering from A. The
  `ok` flag requires every state to have been visited and the ordering
  checks to have passed on the traced prefix. A failed check exits with
  code 1.
* The trace may end once names are assigned or after `--max-steps`
  (default 200,000). Inspect `strict_tnf`, `prefix_tnf` and
  `unvisited_states` after normalization, since an unseen state may be
  reachable later. Use `--allow-non-1rb` to permit a different first
  instruction.
* `--fill-dead 0LA` fills **every** missing slot with the supplied live
  transition, including any the machine could read later. Only use this
  option when you intend that change. A finite prefix alone cannot
  establish that every missing slot is unreachable.
