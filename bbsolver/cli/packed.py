"""Find and check finite runs compressed into repeated word crossings."""

from __future__ import annotations

from .. import packed
from .._witness import publish
from .certificates import add_certificate_input, read_certificate, require_new_output


def add_subparser(modes):
    parent = modes.add_parser("packed", help="discover or replay a finite run with a C++17 checker")
    actions = parent.add_subparsers(dest="action", required=True)
    for name in ("discover", "check"):
        parser = actions.add_parser(name, help="find a finite stop using packed words"
                               if name == "discover" else "verify an existing receipt")
        parser.add_argument("table", help="compact 2..10 symbol table on blank tape, up to 64 KiB")
        parser.add_argument("--start", default="A", help="initial state label")
        parser.add_argument(
            "--undefined",
            choices=("stop", "1RZ"),
            default="stop",
            help="stop before a missing slot or explicitly fill it with 1RZ",
        )
        parser.add_argument(
            "--seconds",
            type=float,
            default=None if name == "discover" else 10.0,
            help="execution budget after compilation (discovery 2s, extended 15s, check 10s)",
        )
        if name == "discover":
            parser.add_argument("--out", metavar="FILE", required=True, help="new certificate file")
            parser.add_argument("--max-actions", type=int, help="per-width action limit, at most 8000000")
            parser.add_argument(
                "--extended",
                action="store_true",
                help="allow 262144 repeat events and retry the narrowest requested width",
            )
            parser.add_argument("--widths", type=int, nargs="+", default=packed.DEFAULT_WIDTHS,
                                help="cell widths fitting in 64 bits, default profile by alphabet")
        else:
            add_certificate_input(parser, "existing BBPACK1 or BBPACK2 certificate")


def run_cli(args, emit):
    options = dict(start=args.start, undefined=args.undefined, seconds=args.seconds)
    if args.action == "discover":
        require_new_output(args.out)
        result = packed.discover(
            args.table, **options, max_actions=args.max_actions, widths=args.widths, extended=args.extended
        )
    else:
        data = read_certificate(args.file, packed.MAX_BYTES)
        if len(data) > packed.MAX_BYTES or not data.isascii():
            result = packed.PackedResult("REJECTED", "invalid certificate encoding or size")
        else:
            result = packed.check(args.table, data.decode("ascii"), **options)
    output = dict(table=args.table, start=args.start, undefined=args.undefined, **result.to_dict())
    if args.action == "discover" and result.certificate is not None:
        publish(args.out, result.certificate.encode("ascii"))
        output["file"] = args.out
    emit(output)
    if result.verdict in ("REJECTED", "UNKNOWN"):
        raise SystemExit(1 if result.verdict == "REJECTED" else 3)
