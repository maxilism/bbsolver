"""Match finite landmarks or join blank starts on one table."""

import json

from .._witness import publish, read_json
from ..sync import MAX_JOIN_CLOCK, Run, SITES, Task, _group_inputs, check, check_group
from .certificates import add_certificate_input, require_new_output


def add_subparser(modes):
    parent = modes.add_parser("sync", help="match finite landmarks or group blank starts")
    actions = parent.add_subparsers(dest="action", required=True)
    for name in ("discover", "check"):
        p = actions.add_parser(name, help="find a finite match" if name == "discover"
                               else "replay a finite match on both literal runs")
        p.add_argument("reference", help="compact reference table, 2..10 symbols")
        p.add_argument("candidate", help="compact candidate table, 2..10 symbols")
        p.add_argument("--start", default="A", help="reference start (default A)")
        p.add_argument("--candidate-start", default="A", help="candidate start (default A)")
        p.add_argument("--ones", help="reference marks in increasing order, e.g. --ones=-19,-14 (default blank)")
        p.add_argument("--candidate-ones", help="candidate marks in increasing order (default blank)")
        p.add_argument("--cells", help="reference nonblanks in place of --ones, e.g. --cells=-1=2,4=1")
        p.add_argument("--candidate-cells", help="candidate nonblanks in place of --candidate-ones")
        p.add_argument("--states", required=True, help="paired landmark states, e.g. E:E or AB:CD")
        p.add_argument("--site", choices=SITES, default="left",
                       help="left/right of all nonblanks, scanned digit, or any (default left)")
        p.add_argument("--count", required=True, type=int, help="consecutive pairs to match (1 to 1024)")
        p.add_argument("--from-step", type=int, default=0, help="first eligible reference time (default 0)")
        p.add_argument("--seek", action="store_true", help="allow earlier unmatched candidate visits")
        p.add_argument("--absolute", action="store_true", help="require equal absolute head positions")
        if name == "discover":
            p.add_argument("--steps", type=int, default=10_000,
                           help="inclusive limit per run (default 10000, maximum 100000)")
            p.add_argument("--out", metavar="FILE", required=True, help="new receipt file")
        else:
            add_certificate_input(p, "saved sync receipt")
    for name in ("group", "check-group"):
        p = actions.add_parser(name, help="find same-table blank joins" if name == "group"
                               else "check links and derive signed clock and tape offsets")
        p.add_argument("table", help="one compact table with 2..10 symbols")
        p.add_argument("--starts", help="ordered distinct blank starts, e.g. A,C,[51] (default all)")
        if name == "group":
            p.add_argument("--steps", type=int, default=512,
                           help=f"inclusive limit per start (default 512, maximum {MAX_JOIN_CLOCK})")
            p.add_argument("--out", metavar="FILE", required=True, help="new blank-join receipt file")
        else:
            add_certificate_input(p, "saved blank-join receipt")


def _marks(text):
    if text is None:
        return ()
    try:
        return tuple(int(n) for n in text.split(","))
    except ValueError as exc:
        raise ValueError("expected comma-separated signed positions") from exc


def _cells(text):
    if text is None:
        return ()
    try:
        return tuple(tuple(map(int, pair.split("="))) for pair in text.split(","))
    except ValueError as exc:
        raise ValueError("expected comma-separated position=symbol pairs") from exc


def _group(args, emit):
    starts = None if args.starts is None else args.starts.split(",")
    if args.action == "check-group":
        _group_inputs(args.table, starts)
        try:
            result = check_group(args.table, starts, read_json(args.file, 1 << 20))
        except ValueError as exc:
            emit(dict(status="REJECTED", reason=str(exc)))
            raise SystemExit(1)
    else:
        from ..sync_search import group

        require_new_output(args.out)
        receipt = group(args.table, starts, steps=args.steps)
        if receipt is None:
            emit(dict(status="UNKNOWN", reason="no join proved within the search bounds"))
            raise SystemExit(3)
        result = check_group(args.table, starts, receipt)
        publish(args.out, (json.dumps(receipt, separators=(",", ":")) + "\n").encode("ascii"))
        result["file"] = args.out
    emit(result)


def run_cli(args, emit):
    if args.action in ("group", "check-group"):
        return _group(args, emit)
    task = Task(Run(args.reference, args.start, _marks(args.ones), _cells(args.cells)),
                Run(args.candidate, args.candidate_start, _marks(args.candidate_ones),
                    _cells(args.candidate_cells)),
                args.states, args.count, args.site, args.from_step, args.seek, args.absolute)
    if args.action == "check":
        task._parse()
        try:
            result = check(task, read_json(args.file, 1 << 20))
        except ValueError as exc:
            emit(dict(status="REJECTED", reason=str(exc)))
            raise SystemExit(1)
    else:
        from ..sync_search import discover

        require_new_output(args.out)
        receipt = discover(task, steps=args.steps)
        if receipt is None:
            emit(dict(status="UNKNOWN", reason="no matching sequence within the search bounds"))
            raise SystemExit(3)
        result = check(task, receipt)
        publish(args.out, (json.dumps(receipt, separators=(",", ":")) + "\n").encode("ascii"))
        result["file"] = args.out
    emit(result)
