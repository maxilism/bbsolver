# Examples

[Usage](usage.md) · [Results](results.md)

## Run six steps

```sh
bbsolver run 1RB1LB_1LA1RZ --steps 6
```

The machine halts with four ones.

## Score a halt

```sh
bbsolver score 2RB---1RZ---------_5LA--------------- --out digits.bbc
bbsolver verify digits.bbc --human
```

This two-state machine has six symbols. A writes 2 and B writes 5.
On the third step A replaces the 2 with 1 and halts. The tape ends
with `15`, so `steps` is 3, `ones` is 1 and `nonblank` is 2.

## Change the tape

```sh
bbsolver run 1RB---_1LZ--- --tape 1
bbsolver run 1RB---_1LZ--- --tape 1 --undefined 1RZ
```

The first run stops at step 0. The second halts after one step.

## Check a long halt

```sh
bbsolver analyze 1RB1LC_1RC1RB_1RD0LE_1LA1LD_1RZ0LA --out five.bbc
bbsolver verify five.bbc --human
```

Expect 47,176,870 steps and 4,098 ones.

## Search nearby

```sh
bbsolver search nearby five.bbc --radius 2 --limit 20 --pairs | bbsolver search rank - --top 3 --pairs
```

## Prove nonhalting

```sh
bbsolver prove 0RA0RA --method frontier --out drift.bbc
bbsolver verify drift.bbc
```

## Increase the budget

```sh
bbsolver analyze 1RB1LB_1LA1RZ --steps 2 --out open.bbc
bbsolver resume open.bbc --steps 6 --out six.bbc
bbsolver inspect six.bbc
```

## Python

```python
from bbsolver import analyze, save, verify

result = analyze("1RB1LB_1LA1RZ")
save(result, "example.bbc")
assert verify("example.bbc")["steps"] == 6
```
