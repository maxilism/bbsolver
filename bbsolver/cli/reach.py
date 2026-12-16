"""Prove the first live visit to a specified tape coordinate from blank."""

from .. import reach
from .._witness import publish
from .certificates import add_certificate_input, read_certificate, require_new_output


def add_subparser(modes):
    parent = modes.add_parser("reach", help=__doc__)
    actions = parent.add_subparsers(dest="action", required=True)
    for name in ("discover", "check"):
        p = actions.add_parser(name, help="prove first live arrival at a given position"
                               if name == "discover" else "verify an existing receipt")
        p.add_argument("table", help="compact table with 2..10 symbols (up to 64 KiB)")
        p.add_argument("--target", type=int, required=True, help="signed position, positive to the right")
        p.add_argument("--start", default="A", help="initial state on blank at zero (default A)")
        p.add_argument("--max-steps", type=int, default=reach.DEFAULT_STEPS,
                       help="literal prefix budget, 0 through 5000000 (default 2500000)")
        if name == "discover":
            p.add_argument("--launch", type=int, help="try a specific launch time, replayed from blank")
            p.add_argument("--width", type=int, help="try only this block width (default 1 through 4)")
            p.add_argument("--out", metavar="FILE", required=True, help="new receipt file")
        else:
            add_certificate_input(p, "canonical BBREACH1 receipt")


def run_cli(args, emit):
    options = dict(start=args.start, target=args.target, max_steps=args.max_steps)
    if args.action == "discover":
        require_new_output(args.out)
        result = reach.discover(args.table, launch=args.launch, width=args.width, **options)
    else:
        data = read_certificate(args.file, reach.MAX_BYTES)
        result = reach.check(args.table, data.decode("ascii") if data.isascii() else "", **options)
    output = dict(table=args.table, start=args.start, target=args.target, **result.to_dict())
    if args.action == "discover" and result.certificate is not None:
        publish(args.out, result.certificate.encode("ascii"))
        output["file"] = args.out
    emit(output)
    if result.verdict != "ARRIVED":
        raise SystemExit(3 if result.verdict == "UNKNOWN" else 1)
