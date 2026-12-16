"""Find and check binary countdowns on blank tapes with 2 to 10 symbols."""

from .. import countdown
from .._witness import publish
from .certificates import add_certificate_input, read_certificate, require_new_output


def add_subparser(modes):
    parent = modes.add_parser("countdown", help=__doc__)
    actions = parent.add_subparsers(dest="action", required=True)
    for name in ("discover", "check"):
        p = actions.add_parser(name, help="find and replay a countdown or finite prefix"
                               if name == "discover" else "verify an existing receipt")
        p.add_argument("table", help="compact table with 2..10 symbols, at most 64 KiB")
        p.add_argument("--start", default="A", help="initial state on blank tape (default A)")
        p.add_argument("--undefined", choices=("stop", "1RZ"), default="stop",
                       help="stop before a missing read or fill missing instructions with 1RZ")
        p.add_argument("--max-rewrites", type=int, default=countdown.MAX_REWRITES,
                       help="rewrite limit for search and replay, 1 through 320 (default 320)")
        if name == "discover":
            p.add_argument("--work", type=int, default=countdown.DEFAULT_WORK,
                           help="search operations, 1 through 2000000 (default 500000)")
            p.add_argument("--out", metavar="FILE", required=True, help="new file for checked result or finite prefix")
        else:
            add_certificate_input(p, "canonical BBCOUNT1 receipt")


def run_cli(args, emit):
    options = dict(start=args.start, undefined=args.undefined, max_rewrites=args.max_rewrites)
    if args.action == "discover":
        require_new_output(args.out)
        result = countdown.discover(args.table, work=args.work, **options)
    else:
        data = read_certificate(args.file, countdown.MAX_BYTES)
        result = countdown.check(args.table, data.decode("ascii") if data.isascii() else "", **options)
    output = dict(table=args.table, start=args.start, undefined=args.undefined, **result.to_dict())
    if args.action == "discover" and result.certificate is not None:
        publish(args.out, result.certificate.encode("ascii"))
        output["file"] = args.out
    emit(output)
    if result.verdict in ("UNKNOWN", "REJECTED"):
        raise SystemExit(3 if result.verdict == "UNKNOWN" else 1)
