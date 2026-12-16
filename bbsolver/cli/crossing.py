"""Match edge histories to prove local rewrites or repeated growth."""

import json

from .._witness import publish, read_json
from ..crossing import GOALS, VIEWS, Run, certify, check, milestone
from .sync import _cells, _marks
from .certificates import add_certificate_input, require_new_output


def add_subparser(modes):
    parent = modes.add_parser("crossing", help=__doc__)
    actions = parent.add_subparsers(dest="action", required=True)
    for action, summary in (("discover", "find an infinite return or local marker restoration"),
                            ("prove", "certify supplied cuts"),
                            ("check", "check a saved receipt")):
        p = actions.add_parser(action, help=summary)
        p.add_argument("table", help="compact table, 2..10 symbols")
        p.add_argument("--start", default="A")
        p.add_argument("--ones", help="initial marks, e.g. --ones=-5,-1 (default blank)")
        p.add_argument("--cells", help="nonblanks in place of --ones, e.g. --cells=-1=2,4=1")
        if action != "discover":
            p.add_argument("--goal", choices=GOALS, required=True)
        if action == "check":
            add_certificate_input(p, "saved crossing receipt")
            p.add_argument("--iterations", type=int, help="exact milestone for grow")
            p.add_argument("--restore", action="store_true",
                           help="check a first-return marker rewrite for local")
        else:
            if action == "discover":
                p.add_argument("--restore", action="store_true",
                               help="with --auto, find a local marker rewrite on blank")
                p.add_argument("--auto", action="store_true",
                               help="infer both times on blank, omit --begin and --end")
            p.add_argument("--begin", type=int, required=action == "prove")
            p.add_argument("--end", type=int, required=action == "prove")
            p.add_argument("--out", metavar="FILE", required=True, help="new receipt filename")
        if action == "prove":
            p.add_argument("--cut", action="append", required=True, help="absolute edges, e.g. --cut=-4,-2")
            p.add_argument("--view", choices=VIEWS, default="all")


def run_cli(args, emit):
    run = Run(args.table, args.start, _marks(args.ones), _cells(args.cells))
    run._parse("")
    if args.action == "check":
        if args.restore and (args.goal != "local" or args.iterations is not None):
            raise ValueError("--restore requires --goal local without --iterations")
        try:
            receipt = read_json(args.file, 1 << 20)
            if args.restore:
                from ..restoration import restoration

                result = restoration(run, receipt)
            else:
                result = check(run, receipt, goal=args.goal)
        except ValueError as exc:
            emit(dict(status="REJECTED", reason=str(exc)))
            raise SystemExit(1)
        if args.iterations is not None:
            result["milestone"] = milestone(run, result, args.iterations)
        emit(result)
        return
    require_new_output(args.out)
    if args.action == "prove":
        cuts = [list(map(int, text.split(","))) for text in args.cut]
        result = certify(run, args.begin, args.end, cuts, goal=args.goal, view=args.view)
    else:
        if args.auto and (args.begin is not None or args.end is not None):
            raise ValueError("--auto cannot be combined with --begin or --end")
        if args.restore:
            if not args.auto:
                raise ValueError("discover --restore requires --auto")
            from ..restoration_search import discover as discover_restoration

            result = discover_restoration(run)
        elif args.auto:
            from ..crossing_search import discover_auto

            result = discover_auto(run)
        else:
            if args.begin is None or args.end is None:
                raise ValueError("supply both --begin and --end, or use --auto on blank")
            from ..crossing_search import discover

            result = discover(run, args.begin, args.end)
        if result is None:
            reason = ("no verified marker restoration within the search bounds" if args.restore
                      else "no certified return within the search bounds")
            emit(dict(status="UNKNOWN", reason=reason))
            raise SystemExit(3)
    publish(args.out, (json.dumps(result, separators=(",", ":")) + "\n").encode("ascii"))
    emit(result)
