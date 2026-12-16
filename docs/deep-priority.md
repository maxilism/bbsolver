# Schedule deep runs by observed growth

Use `--priority-jsonl` to submit promising blank starts first in each
stage of `deep`. Without this option, submission follows the case file.
The scores are scheduling hints only. Every case still goes through
the usual simulation and proof checks.

Start with `tables.txt` containing one compact binary table and an
explicit start per line, such as `1RB1LB_1LA1RZ A`. Use at most eight
live states. From the solver source directory, save the strongest
20 live observations and pass them alongside the full list.

```sh
python3 -m bbsolver search rank tables.txt --top 20 --json > ranks.jsonl
python3 -m bbsolver deep tables.txt --out session --priority-jsonl ranks.jsonl --jobs 1 --stages 1000 10000
```

To save all observations instead, use `python3 -m bbsolver search scan tables.txt --json > scan.jsonl`
and pass `--priority-jsonl scan.jsonl`. If your deep case file includes
IDs or families, give search a separate two-column list of tables and
starts. Keep the original case file for `deep`.

## How the queue works

* Both the compact table and start label must match exactly. For example,
  a table containing `---` differs from one with `1RZ` in the same slot.
  Scans with either missing-slot policy can supply hints. The deep solver
  always runs missing instructions as `1RZ`.
* Only blank runs stopped at a step or span limit can move forward.
  The strongest signal wins, in descending order of `retreat`, `geometric`
  and `accelerating`. Ties use the three window counts in that order.
  The strongest observation for a pair applies to all its case IDs.
* Equal scores keep their original case order. Missing entries, terminal
  observations and rows with no signal give no boost. Prepared probes
  have no effect. Malformed ranking rows stop scheduling before the run
  directory is opened.
* Multiple workers may finish out of order. Use `--jobs 1` to observe
  submission order in newly appended results.

## Resume

Repeat the deep command with the same case file and output directory.
You can change the ranking file or omit it when restarting. Original
line numbers and explicit IDs stay fixed, completed case stages remain
saved, and only pending work takes the new order. `--check-traces`
continues to audit saved proofs independently of ranking.
