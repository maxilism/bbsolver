"""Check a live prefix or a terminal read using two levels of repeated crossings."""

from .. import nested
from .._witness import publish
from .certificates import add_certificate_input, read_certificate, require_new_output


def add_subparser(modes):
    parent = modes.add_parser("nested", help=__doc__)
    actions = parent.add_subparsers(dest="action", required=True)
    for name in ("discover", "check"):
        p = actions.add_parser(name, help="find a terminal observation or a live prefix"
                               if name == "discover" else "verify an existing receipt")
        p.add_argument("table", help="compact 2..10-symbol table up to 64 KiB")
        p.add_argument("--start", default="A", help="live state at zero on blank (default A)")
        p.add_argument("--undefined", choices=("stop", "1RZ"), default="stop",
                       help="stop before missing transitions (default) or complete with 1RZ")
        p.add_argument("--prefix", action="store_true",
                       help="use a NESTP1 live checkpoint only, without a terminal verdict")
        p.add_argument("--max-actions", type=int, default=nested.DEFAULT_ACTIONS,
                       help="crossing calls per phase, 1..1000000 (default 100000)")
        p.add_argument("--max-steps", type=int, default=nested.MAX_STEPS,
                       help="literal transition probes per phase, 1..2000000 (default 2000000)")
        if name == "discover":
            p.add_argument("--width", type=int, default=1, help="cells per word (default 1)")
            p.add_argument("--out", metavar="FILE", required=True, help="new receipt file")
        else:
            add_certificate_input(p, "canonical NEST1 or --prefix NESTP1 receipt")


def run_cli(args, emit):
    options = dict(start=args.start, undefined=args.undefined, max_actions=args.max_actions,
                   max_steps=args.max_steps)
    if args.action == "discover":
        require_new_output(args.out)
        discover = nested.discover_prefix if args.prefix else nested.discover
        result = discover(args.table, width=args.width, **options)
    else:
        data = read_certificate(args.file, nested.MAX_BYTES)
        check = nested.check_prefix if args.prefix else nested.check
        result = check(args.table, data.decode("ascii") if data.isascii() else "", **options)
    output = dict(table=args.table, start=args.start, undefined=args.undefined, **result.to_dict())
    if args.action == "discover" and result.certificate is not None:
        publish(args.out, result.certificate.encode("ascii"))
        output["file"] = args.out
    emit(output)
    if result.verdict in ("REJECTED", "UNKNOWN"):
        raise SystemExit(3 if result.verdict == "UNKNOWN" else 1)
