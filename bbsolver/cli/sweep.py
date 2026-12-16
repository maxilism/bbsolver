"""Find periodic sweeps on blank tape and replay them in a separate C++17 worker."""

from .. import sweep
from .._witness import publish
from .certificates import add_certificate_input, read_certificate, require_new_output


def add_subparser(modes):
    parent = modes.add_parser("sweep", help=__doc__)
    actions = parent.add_subparsers(dest="action", required=True)
    for action in ("discover", "check"):
        p = actions.add_parser(action, help="find a finite stop using periodic sweeps"
                               if action == "discover" else "verify an existing receipt")
        p.add_argument("table", help="compact binary table with 1..8 states")
        p.add_argument("--start", default="A", help="initial state on blank (default A)")
        p.add_argument("--undefined", choices=("stop", "1RZ"), default="stop",
                       help="stop before a missing instruction or fill it with 1RZ")
        p.add_argument("--max-actions", type=int, default=sweep.DEFAULT_ACTIONS,
                       help="limit per attempt and separately for replay (default 48000000)")
        p.add_argument("--seconds", type=float, default=sweep.DEFAULT_SECONDS,
                       help="combined time after compilation (default 10 seconds)")
        if action == "discover":
            p.add_argument("--out", metavar="FILE", required=True, help="new certificate file")
            p.add_argument("--widths", type=int, nargs="+", default=sweep.DEFAULT_WIDTHS,
                           help="word widths in 1..8 (default 1 through 6)")
        else:
            add_certificate_input(p, "existing BBSWEEP1 receipt")


def run_cli(args, emit):
    options = dict(start=args.start, undefined=args.undefined, max_actions=args.max_actions,
                   seconds=args.seconds)
    if args.action == "discover":
        require_new_output(args.out)
        result = sweep.discover(args.table, widths=args.widths, **options)
    else:
        data = read_certificate(args.file, sweep.MAX_BYTES)
        result = sweep.check(args.table, data.decode("ascii") if data.isascii() else "", **options)
    output = dict(table=args.table, start=args.start, undefined=args.undefined, **result.to_dict())
    if args.action == "discover" and result.certificate is not None:
        publish(args.out, result.certificate.encode("ascii"))
        output["file"] = args.out
    emit(output)
    if result.verdict in ("REJECTED", "UNKNOWN"):
        raise SystemExit(1 if result.verdict == "REJECTED" else 3)
