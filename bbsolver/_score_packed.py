"""Bounded packed-word search and independent replay for blank-tape scores."""

from . import packed
from ._cbuild import BuildError
from .api import Machine
from .report import require_compressed_case

_LIMITS = {
    "quick": (16_384, 1),
    "standard": (4_194_304, 2),
    "exhaustive": (8_000_000, 15),
}


def _widths(table, effort):
    if effort == "quick":
        return [2, 3, 4, 6, 8, 12, 16]
    limit = 64 // (Machine.from_text(table).symbols - 1).bit_length()
    widths = [w for w in packed.DEFAULT_WIDTHS if w <= limit]
    if effort == "exhaustive":
        widths.extend(w for w in range(1, limit + 1) if w not in packed.DEFAULT_WIDTHS)
    return widths


def _counts(result):
    return [str(result.steps), str(result.ones), str(result.nonblank)]


def discover(case, effort, attempts):
    require_compressed_case(case, "packed")
    table = case["table"]
    actions, seconds = _LIMITS[effort]
    params = dict(widths=_widths(table, effort), max_actions=actions, seconds=seconds,
                  extended=effort == "exhaustive")
    try:
        # The scanner's proposal has already passed packed_check on a HALT.
        result = packed.discover(table, start=case["start"], undefined=case["undefined"], **params)
    except (BuildError, OSError):
        attempts.append(dict(method="packed", parameters=params, outcome="UNAVAILABLE"))
        return None
    attempts.append(dict(method="packed", parameters=params, outcome=result.verdict))
    if result.verdict == "HALT":
        return dict(kind="packed", witness=result.certificate), "HALT", _counts(result)
    return None


def replay(case, witness):
    require_compressed_case(case, "packed")
    try:
        result = packed.check(case["table"], witness, start=case["start"],
                              undefined=case["undefined"], seconds=15)
    except OSError as exc:
        raise RuntimeError(f"cannot run the packed checker ({exc})") from exc
    if result.verdict == "UNKNOWN":
        raise RuntimeError(result.reason)
    if result.verdict != "HALT":
        raise ValueError("expected a valid packed halt certificate")
    return "HALT", *_counts(result)
