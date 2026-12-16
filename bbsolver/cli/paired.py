"""Check paired carries for a first terminal read or perpetual drift."""

from .. import paired
from .._witness import publish
from .certificates import add_certificate_input, read_certificate, require_new_output


def add_subparser(modes):
    parent = modes.add_parser("paired", help=__doc__)
    actions = parent.add_subparsers(dest="action", required=True)
    for name in ("discover", "check"):
        p = actions.add_parser(name, help="search for a first terminal read or drift"
                               if name == "discover" else "verify an existing receipt")
        p.add_argument("table", help="compact 2..10-symbol table up to 64 KiB")
        p.add_argument("--start", default="A", help="live state on blank at zero (default A)")
        p.add_argument("--max-work", type=int, default=paired.DEFAULT_WORK,
                       help="work units per phase, 1..8000000 (default 2000000)")
        if name == "discover":
            p.add_argument("--max-actions", type=int, default=paired.DEFAULT_ACTIONS,
                           help="literal moves or batches, 1..120000 (default 8192)")
            p.add_argument("--out", metavar="FILE", required=True, help="new receipt file")
        else:
            add_certificate_input(p, "canonical PAIR1 receipt")


def run_cli(args, emit):
    options = dict(start=args.start, max_work=args.max_work)
    if args.action == "discover":
        require_new_output(args.out)
        result = paired.discover(args.table, max_actions=args.max_actions, **options)
    else:
        data = read_certificate(args.file, paired.MAX_BYTES)
        result = paired.check(args.table, data.decode("ascii") if data.isascii() else "", **options)
    output = dict(table=args.table, start=args.start, **result.to_dict())
    if args.action == "discover" and result.certificate is not None:
        publish(args.out, result.certificate.encode("ascii"))
        output["file"] = args.out
    emit(output)
    if result.verdict in ("REJECTED", "UNKNOWN"):
        raise SystemExit(3 if result.verdict == "UNKNOWN" else 1)
