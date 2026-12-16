"""Small data contracts shared by the search and replay implementations."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Literal

from ..api import Machine

VERSION = "translated-frontier/1"
# Leave space in the 64 KiB CLI envelope for a full marker and all fields.
_MAX_TABLE_BYTES = 60_000


def read_table(source: str | Machine) -> tuple[str, Machine]:
    """Retain literal table text for identity. Machine objects use their default spelling."""
    if type(source) is Machine:
        # Even a compact two-symbol all-undefined table needs 7Q−1 bytes.
        if 7 * source.states - 1 > _MAX_TABLE_BYTES:
            raise ValueError("table too large for a frontier certificate")
        text = source.to_text()
    elif type(source) is str:
        text = source
    else:
        raise ValueError("expected table text or a Machine")
    if len(text) > _MAX_TABLE_BYTES or len(json.dumps(text)) - 2 > _MAX_TABLE_BYTES:
        raise ValueError("table exceeds 60000 JSON-escaped bytes")
    try:
        return text, Machine.from_text(text)
    except RecursionError as error:
        raise ValueError("table JSON is too deeply nested") from error


@dataclass(frozen=True, slots=True)
class Bounds:
    """Limits for one search or check. Hard caps also apply to external proofs."""

    width: int = 36
    max_actions: int = 550_000
    max_crossing: int = 65_536
    max_marker: int = 288
    max_period: int = 50_000
    max_trials: int = 24
    max_work: int = 4_000_000

    def __post_init__(self):
        for field, low, high in (
            ("width", 1, 64),
            ("max_actions", 0, 2_000_000),
            ("max_crossing", 1, 65_536),
            ("max_marker", 0, 4_096),
            ("max_period", 1, 1_000_000),
            ("max_trials", 1, 256),
            ("max_work", 1, 64_000_000),
        ):
            n = getattr(self, field)
            if type(n) is not int or not low <= n <= high:
                raise ValueError(f"{field} must be an integer in [{low}, {high}]")


@dataclass(frozen=True, slots=True)
class Result:
    """Only NH_FRONTIER certifies a run started on blank tape."""

    verdict: Literal["NH_FRONTIER", "UNKNOWN", "LOCAL_ONLY", "REJECTED"]
    reason: str
    certificate: dict | None = None
    details: dict | None = None

    def to_dict(self):
        return asdict(self)

    def __bool__(self):
        raise TypeError("inspect result.verdict explicitly")
