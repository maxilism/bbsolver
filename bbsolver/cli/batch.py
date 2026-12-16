"""Report one line per machine in a bounded simulation."""

from contextlib import nullcontext
import sys

from ..batch import (
    BACKENDS, CUDA_MAX_BATCH_SIZE, DEFAULT_BATCH_SIZE, MAX_BATCH_SIZE, MAX_LINE, MAX_STEPS, _runs,
)
from .display import add_format_flags, step_count, use_human


def add_subparser(modes):
    parser = modes.add_parser(
        "batch",
        help="screen a stream of blank-tape machines",
        description="Run each table from A on blank tape and report one result per input line. "
                    "STEP_LIMIT leaves halting undecided.",
    )
    parser.add_argument("file", help="one compact table or JSON array per line, or - for standard input")
    parser.add_argument("--steps", required=True, type=int, help=f"per-machine budget (0 to {MAX_STEPS})")
    _backend_flags(parser)
    parser.add_argument("--undefined", choices=("stop", "1RZ"), default="stop",
                        help="stop at a missing slot (default) or treat it as 1RZ")
    add_format_flags(parser, redirected="JSON Lines")


def _backend_flags(parser):
    parser.add_argument("--backend", choices=BACKENDS, default="auto",
                        help="auto (default) uses C or Python. cuda-auto tries CUDA first "
                             "for binary tables with up to eight states")
    parser.add_argument("--batch-size", type=int,
                        help=f"machines per chunk (default {DEFAULT_BATCH_SIZE}, max {MAX_BATCH_SIZE}). "
                             f"Both CUDA modes default to their maximum of {CUDA_MAX_BATCH_SIZE}")


def _tables(stream):
    line = 0
    while data := stream.readline(MAX_LINE + 1):
        line += 1
        if len(data) > MAX_LINE:
            raise ValueError(f"record {line} exceeds {MAX_LINE} bytes")
        try:
            yield data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"record {line} is not valid UTF-8") from exc


def _row(line, backend, result):
    detail = ""
    if result.halt_kind:
        detail = "  normalized 1RZ" if result.halt_kind == "normalized" else "  explicit"
    elif result.status == "STEP_LIMIT":
        detail = "  open"
    return (
        f"#{line}  {result.status:<10}  {step_count(result.steps):<7}  state {result.state}  "
        f"head {result.head:<2}  ones {result.ones:,}  nonblank {result.nonblank:,}  {backend}{detail}"
    )


def run_cli(args, emit):
    human = use_human(args, emit=emit)
    source = nullcontext(sys.stdin.buffer) if args.file == "-" else open(args.file, "rb")
    with source as stream:
        results = _runs(_tables(stream), args.steps, backend=args.backend,
                        batch_size=args.batch_size, undefined=args.undefined)
        for line, (backend, result) in enumerate(results, 1):
            if human:
                print(_row(line, backend, result), flush=True)
            else:
                emit({"line": line, "backend": backend, **result.to_dict()})
