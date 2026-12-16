"""Check delayed events on arbitrary tapes or list exact event times from blank."""

import json

from .._witness import publish, read_json
from ..guard import DEFAULT_NODES, GuardLimit, check
from .certificates import add_certificate_input, require_new_output


def add_subparser(modes):
    parent = modes.add_parser("guard", help="delayed tests on all tapes or exact event times on blank")
    actions = parent.add_subparsers(dest="action", required=True)
    for name in ("blank", "check-blank"):
        parser = actions.add_parser(name, help="find exact blank event times" if name == "blank"
                                    else "verify an exact blank event list")
        parser.add_argument("table", help="compact 2–10 symbol table, up to 8192 ASCII characters")
        parser.add_argument("--start", default="A", help="initial state on blank (default A)")
        parser.add_argument("--event", action="append", required=True,
                            help="pattern such as 'C:0[1]1', repeat for multiple tests")
        if name == "blank":
            parser.add_argument("--prefix", required=True, type=int, help="live observations before closure")
            parser.add_argument("--radius", type=int, help="cells on each side (default up to 4)")
            parser.add_argument("--sparse", action="store_true",
                                help="allow radii 1–24 with a combined limit of 14,098 side words")
            parser.add_argument("--max-positions", type=int, default=4096, help="position budget (up to 4096)")
            parser.add_argument("--out", metavar="FILE", required=True, help="new blank-events receipt file")
        else:
            add_certificate_input(parser, "existing blank-events receipt")
    for name in ("discover", "check"):
        parser = actions.add_parser(name, help="search for a delayed observation on arbitrary tapes"
                               if name == "discover" else "verify an existing receipt")
        parser.add_argument("table", help="compact 2–10 symbol table, up to 8192 ASCII characters")
        parser.add_argument("target", help="head in brackets, ? for unknown, e.g. 'B:0111[0]00'")
        parser.add_argument("--start", default="A", help="initial state on an arbitrary tape")
        parser.add_argument("--max-nodes", type=int, default=DEFAULT_NODES,
                            help="predecessor work limit, shared across discovery candidates")
        if name == "discover":
            times = parser.add_mutually_exclusive_group()
            times.add_argument("--delay", type=int, help="test just this delay in moves")
            times.add_argument("--max-delay", type=int, help="search delays from 1 to this limit (default 8)")
            parser.add_argument("--radius", type=int, help="invariant radius (default up to 2, n*m^(2r+1) ≤ 200000)")
            parser.add_argument("--event-radius", type=int, default=3, help="test radius (default 3)")
            parser.add_argument("--max-extra", type=int, default=2, help="extra cells besides the scanned cell")
            parser.add_argument("--blank-steps", type=int, default=2048, help="last blank step for collisions")
            parser.add_argument("--out", metavar="FILE", required=True, help="new receipt file")
        else:
            add_certificate_input(parser, "existing guard receipt")
            parser.add_argument("--event", help="require this exact observation")
            parser.add_argument("--delay", type=int, help="require this exact delay")


def _blank(args, emit):
    from ..blank_guard import check as check_blank

    problem = args.table, args.start, args.event
    if args.action == "blank":
        from ..blank_guard_search import discover

        require_new_output(args.out)
        receipt = discover(*problem, prefix=args.prefix, radius=args.radius,
                           max_positions=args.max_positions, sparse=args.sparse)
        if receipt is None:
            emit(dict(status="UNKNOWN", reason="suffix allows an event or exceeds the position budget"))
            raise SystemExit(3)
        result = check_blank(*problem, receipt)
        publish(args.out, (json.dumps(receipt, separators=(",", ":")) + "\n").encode("ascii"))
        result["file"] = args.out
    else:
        try:
            result = check_blank(*problem, read_json(args.file, 1 << 20))
        except ValueError as exc:
            emit(dict(status="REJECTED", reason=str(exc)))
            raise SystemExit(1)
    emit(result)


def run_cli(args, emit):
    if args.action in ("blank", "check-blank"):
        return _blank(args, emit)
    problem = args.table, args.start, args.target
    try:
        if args.action == "discover":
            from ..guard_search import discover

            require_new_output(args.out)
            receipt = discover(
                *problem, delay=args.delay, max_delay=args.max_delay, radius=args.radius,
                event_radius=args.event_radius, max_extra=args.max_extra,
                blank_steps=args.blank_steps, max_nodes=args.max_nodes,
            )
            if receipt is None:
                emit(dict(status="UNKNOWN", reason="no equivalent test found in search bounds"))
                raise SystemExit(3)
            result = check(*problem, receipt, max_nodes=args.max_nodes)
            publish(args.out, (json.dumps(receipt, separators=(",", ":")) + "\n").encode("ascii"))
            result["file"] = args.out
        else:
            try:
                result = check(*problem, read_json(args.file), max_nodes=args.max_nodes)
                if args.event is not None and args.event != result["event"]:
                    raise ValueError("event mismatch")
                if args.delay is not None and args.delay != result["delay"]:
                    raise ValueError("delay mismatch")
            except ValueError as exc:
                emit(dict(status="REJECTED", reason=str(exc)))
                raise SystemExit(1)
    except GuardLimit as exc:
        emit(dict(status="UNKNOWN", reason=str(exc)))
        raise SystemExit(3)
    emit(result)
