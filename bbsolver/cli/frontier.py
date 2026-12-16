"""Find or check a repeating shift at the edge of the visited tape."""

from __future__ import annotations

import json
import sys

from .._witness import publish
from ..frontier import Bounds, check, check_local, detect
from .certificates import add_certificate_input, require_new_output


def _pairs(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON keys")
    return obj


def _read(path):
    if path is None or path == "-":
        data = sys.stdin.buffer.read(65_537)
    else:
        with open(path, "rb") as source:
            data = source.read(65_537)
    if len(data) > 65_536:
        raise ValueError("certificate JSON exceeds 65536 bytes")
    obj = json.loads(data, object_pairs_hook=_pairs)
    if type(obj) is dict and "certificate" in obj:
        if (
            set(obj) != {"verdict", "reason", "certificate", "details"}
            or obj["verdict"] != "NH_FRONTIER"
            or obj["details"] is not None
            or obj["reason"] != "blank_and_period_checked"
        ):
            raise ValueError("expected a successful frontier result or a bare certificate")
        obj = obj["certificate"]
    return obj


def add_subparser(modes):
    parser = modes.add_parser("frontier", help="check perpetual outward motion with 2–10 symbols")
    sub = parser.add_subparsers(dest="action", required=True)
    default = Bounds()
    for name, summary in (("discover", "find outward drift starting from blank tape"),
                          ("check", "verify a saved drift certificate"),
                          ("local", "check a period without proving reachability")):
        aliases = ["detect"] if name == "discover" else []
        p = sub.add_parser(name, aliases=aliases, help=summary)
        p.add_argument("table", help="compact table or JSON rows with 2–10 symbols")
        if name == "local":
            p.add_argument("--state", required=True)
            p.add_argument("--side", required=True, choices=["L", "R"])
            p.add_argument("--marker", default="", help="nearest-first trailing symbol digits")
            p.add_argument("--period", required=True, type=int)
        else:
            p.add_argument("--start", default="A", help="live state label, e.g. A, a or [51]")
        if name == "discover":
            p.add_argument("--out", metavar="FILE", help="save a checked frontier certificate in a new file")
        elif name == "check":
            add_certificate_input(p, "frontier JSON, omit or use - for stdin",
                                  dest="certificate", path_type=str, required=False)
        fields = ["max_marker", "max_period", "max_work"]
        if name != "local":
            fields += ["max_actions", "max_crossing"]
        if name == "discover":
            fields += ["width", "max_trials"]
        for key in fields:
            p.add_argument("--" + key.replace("_", "-"), type=int, default=getattr(default, key))


def run_cli(args, emit):
    bounds = Bounds(**{k: v for k, v in vars(args).items() if k == "width" or k.startswith("max_")})
    if args.action in ("discover", "detect"):
        if args.out is not None:
            require_new_output(args.out)
        result = detect(args.table, args.start, bounds=bounds)
        if args.out is not None and result.verdict == "NH_FRONTIER":
            data = json.dumps(result.certificate, separators=(",", ":"), allow_nan=False)
            publish(args.out, (data + "\n").encode("ascii"))
    elif args.action == "check":
        try:
            certificate = _read(args.certificate)
        except RecursionError as error:
            raise ValueError("certificate JSON is too deeply nested") from error
        result = check(args.table, args.start, certificate, bounds=bounds)
    else:
        result = check_local(args.table, args.state, args.side, args.marker, args.period, bounds=bounds)
    emit(result.to_dict())
    if result.verdict == "REJECTED":
        raise SystemExit(1)
    # The original detect command also exits successfully on an inconclusive search.
    if result.verdict == "UNKNOWN" and (args.action == "discover" or args.out is not None):
        raise SystemExit(3)
