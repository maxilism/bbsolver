"""Commands for portable results."""

import sys
from pathlib import Path

from ..labels import state_index
from ..report import EFFORTS, MAX_STEPS, METHODS, SCORE_METHODS, load, save, verify
from .display import add_format_flags, step_count, use_human

_TABLE_COMMANDS = ("analyze", "prove", "score")


def add_subparsers(modes):
    for name in (*_TABLE_COMMANDS, "inspect", "verify", "resume"):
        parser = modes.add_parser(name)
        if name == "score":
            parser.description = ("Check exact steps, ones and nonblank cells at a halt. "
                                  "A missing instruction stops the run unless you choose --undefined 1RZ.")
        if name in ("score", "verify", "resume"):
            parser.epilog = "Only the packed method requires a C++17 compiler."
        if name in _TABLE_COMMANDS:
            parser.add_argument("table", help="table or - for TABLE [START] lines")
            parser.add_argument("--start", help="initial state (default A), overrides input starts")
            parser.add_argument("--tape", default="", help="digits starting at cell 0")
            parser.add_argument("--head", type=int, default=0)
            parser.add_argument("--undefined", choices=("stop", "1RZ"), default="stop")
        else:
            parser.add_argument("file", help="saved .bbc result")
        if name in _TABLE_COMMANDS or name == "resume":
            parser.add_argument("--effort", choices=tuple(EFFORTS))
            methods = SCORE_METHODS if name in ("score", "resume") else METHODS
            parser.add_argument("--method", choices=methods,
                                help="nested, packed and paired require a score result" if name == "resume" else None)
            parser.add_argument("--steps", type=int, help="literal budget, selects literal unless --method auto")
            parser.add_argument("--out", type=Path, help="new .bbc file for a single result")
        add_format_flags(parser)


def _results(args):
    if args.mode in ("verify", "inspect", "resume") and not Path(args.file).is_file():
        raise OSError(f"expected a regular result file: {args.file}")
    if args.mode == "verify":
        yield verify(args.file)
        return
    if args.mode == "inspect":
        yield load(args.file)
        return
    from ..analysis import analyze, prove, resume, score

    options = dict(effort=args.effort, method=args.method, steps=args.steps)
    if args.out and args.out.exists():
        raise ValueError(f"file already exists: {args.out}")
    if args.mode == "resume":
        yield resume(args.file, **options)
        return
    action = {"analyze": analyze, "prove": prove, "score": score}[args.mode]
    options.update(tape=args.tape, head=args.head, undefined=args.undefined,
                   effort=args.effort or "standard")
    if args.table == "-":
        from .discovery import _records

        if args.out:
            raise ValueError("--out requires a single table argument. Use --json for a stream.")
        # A filtered stream can be empty. Still reject invalid overrides.
        if args.start is not None:
            state_index(args.start)
        if args.steps is not None:
            if not 0 <= args.steps <= MAX_STEPS:
                raise ValueError(f"expected 0 to {MAX_STEPS} steps")
            if args.method not in (None, "auto", "literal"):
                raise ValueError("--steps applies to literal simulation")
        for count, (machine, start) in enumerate(_records(sys.stdin), 1):
            try:
                yield action(machine, start=start if args.start is None else args.start, **options)
            except ValueError as exc:
                raise ValueError(f"record {count}: {exc}") from exc
    else:
        yield action(args.table, start="A" if args.start is None else args.start, **options)


def _count(value, unit):
    digits = str(value)
    if digits == "1":
        unit = unit.removesuffix("s")
    return f"{int(digits):,} {unit}" if len(digits) < 100 else f"{digits} {unit}"


def _summary(row):
    fields = [row["status"]]
    obs = row.get("observation")
    scoring = "nonblank" in row
    if row["verdict"] != "UNKNOWN":
        fields.append(row["verdict"])
    if row["steps"] is not None:
        fields.extend(_count(row[key], key) for key in ("steps", "ones"))
        if scoring:
            fields.append(_count(row["nonblank"], "nonblank"))
        elif obs and obs["status"] == row["verdict"] and obs["nonblank"] != row["ones"]:
            fields.append(_count(obs["nonblank"], "nonblank"))
    elif obs and row["verdict"] == "UNKNOWN":
        fields.append(step_count(obs["steps"]) + (" observed" if scoring else ""))
    if obs and obs["halt_kind"] == "normalized":
        fields.append("normalized 1RZ")
    elif scoring and row.get("input", {}).get("undefined") == "1RZ" and "---" in row["input"]["table"]:
        fields.append("missing slots use 1RZ")
    if row.get("signal"):
        fields.append(row["signal"]["kind"])
    if row.get("proof"):
        fields.append(row["proof"]["kind"])
    if any(a["outcome"] == "UNAVAILABLE" for a in row.get("attempts", ())):
        fields.append("native prover unavailable")
    return "  ".join(fields)


def run_cli(args, emit):
    human = use_human(args, emit=emit)
    try:
        for row in _results(args):
            out = getattr(args, "out", None)
            if out:
                save(row, out)
            if not human:
                emit(row)
            elif args.mode == "inspect":
                case = row["input"]
                print(case["table"], case["start"])
                print(f'head {case["head"]}  tape {case["tape"] or "blank"}  undefined {case["undefined"]}')
                print("Saved", _summary(row))
                print("Methods", ", ".join(a["method"] for a in row["attempts"]))
            else:
                prefix = ""
                if getattr(args, "table", None) == "-":
                    prefix = f'{row["input"]["table"]} {row["input"]["start"]}  '
                print(prefix + _summary(row) + (f"  {out}" if out else ""), flush=True)
            if args.mode == "verify" and row["status"] != "VERIFIED":
                raise SystemExit(3)
    except ValueError as exc:
        if args.mode != "verify":
            raise
        if human:
            print("REJECTED ", exc)
        else:
            emit(dict(status="REJECTED", reason=str(exc)))
        raise SystemExit(1) from None
