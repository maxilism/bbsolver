"""Run a literal simulation on a blank or supplied tape."""

from ..api import _run
from .display import add_format_flags, step_count, use_human


def add_subparser(modes):
    p = modes.add_parser(
        "run", help="simulate one machine",
        description="Run a table for at most the requested number of steps. A missing "
                    "instruction stops the run unless you choose --undefined 1RZ.",
    )
    p.add_argument("table", help="compact table or JSON rows, 2 to 10 symbols")
    p.add_argument("--steps", type=int, default=100000, help="maximum moves (default 100000)")
    p.add_argument("--tape", default="", help="digits beginning at cell 0 (default blank)")
    p.add_argument("--head", type=int, default=0, help="initial head coordinate (default 0)")
    p.add_argument("--start", default="A", help="initial live state label (default A)")
    p.add_argument("--undefined", choices=("stop", "1RZ"), default="stop",
                   help="stop before a missing instruction or complete it with 1RZ")
    engine = p.add_mutually_exclusive_group()
    engine.add_argument("--fast", action="store_true", default=None,
                        help="require native C simulation (auto-selected from 100000 steps when available)")
    engine.add_argument("--no-fast", dest="fast", action="store_false",
                        help="always use the Python reference interpreter")
    add_format_flags(p)


def _summary(args, result, backend):
    if result.status == "STEP_LIMIT":
        meaning = "halting remains undecided"
    elif result.status == "UNDEFINED":
        meaning = "no instruction for the current symbol"
    elif result.halt_kind == "normalized":
        meaning = "normalized halt using 1RZ"
    else:
        meaning = "explicit halt"
    tape = "blank tape"
    if args.tape:
        tape = f"tape {args.tape}" if len(args.tape) <= 24 else f"{len(args.tape):,} supplied cells"
    policy = "stop before a missing instruction" if args.undefined == "stop" else "use 1RZ for missing instructions"
    return (
        f"{result.status}  {step_count(result.steps)}, {meaning}\n"
        f"Final    state {result.state}   head {result.head}   ones {result.ones:,}   nonblank {result.nonblank:,}\n"
        f"Start    state {args.start}   head {args.head}   {tape}\n"
        f"Rules    {policy}\n"
        f"Backend  {backend}"
    )


def run_cli(args, emit):
    result, backend = _run(args.table, args.steps, tape=args.tape, head=args.head,
                           start=args.start, fast=args.fast, undefined=args.undefined)
    if use_human(args, emit=emit):
        print(_summary(args, result, backend))
        return
    observation = result.to_dict()
    observation["backend"] = backend
    del observation["state_index"]
    if args.undefined == "stop":
        del observation["halt_kind"]
    emit(observation)
