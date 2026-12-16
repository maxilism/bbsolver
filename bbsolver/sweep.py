"""Checked first halts and missing reads via head-relative periodic sweeps."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import hashlib
import re
import subprocess
import time
from typing import Literal

from . import Machine, _cbuild

__all__ = ["SweepResult", "check", "discover"]
DEFAULT_ACTIONS = 48_000_000
DEFAULT_SECONDS = 10
DEFAULT_WIDTHS = (1, 2, 3, 4, 5, 6)
MAX_BYTES = 256
Policy = Literal["stop", "1RZ"]

_OBSERVATION = re.compile(
    r"([1-8]) (undefined|explicit|normalized) ([A-H][01]) "
    r"(0|[1-9][0-9]{0,18}) (0|[1-9][0-9]{0,18}) (0|-?[1-9][0-9]{0,18})\n"
)


@dataclass(frozen=True, slots=True)
class SweepResult:
    """Only a complete independent replay supplies a certificate."""

    verdict: Literal["HALT", "UNDEFINED", "UNKNOWN", "REJECTED"]
    reason: str
    width: int | None = None
    slot: str | None = None
    steps: int | None = None
    ones: int | None = None
    head: int | None = None
    halt_kind: Literal["explicit", "normalized"] | None = None
    certificate: str | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, str | int | None]:
        def decimal(n):
            return None if n is None else str(n)

        return dict(verdict=self.verdict, reason=self.reason, width=self.width, slot=self.slot,
                    steps=decimal(self.steps), ones=decimal(self.ones), head=decimal(self.head),
                    halt_kind=self.halt_kind,
                    sha256=hashlib.sha256(self.certificate.encode("ascii")).hexdigest()
                    if self.certificate else None)


def _validate(table, start, undefined, max_actions, seconds):
    if type(table) is not str or not 6 <= len(table) <= 55 or not table.isascii() or table[0] not in "01-":
        raise ValueError("expected a compact binary table with 1..8 states")
    machine = Machine.from_text(table)
    if (machine.symbols != 2 or not 1 <= machine.states <= 8
            or table != machine.to_text(compact=True)):
        raise ValueError("expected a compact binary table with 1..8 states")
    if type(start) is not str or len(start) != 1 or not 0 <= ord(start)-65 < machine.states:
        raise ValueError("expected a live start state")
    if type(undefined) is not str or undefined not in ("stop", "1RZ"):
        raise ValueError("undefined must be stop or 1RZ")
    if type(max_actions) is not int or not 1 <= max_actions <= (1 << 34):
        raise ValueError("max_actions must be an integer in 1..17179869184")
    if type(seconds) not in (int, float) or not 0 < seconds <= 86400:
        raise ValueError("seconds must be positive and at most 86400")
    return f"{table} {start} {undefined} "


def _tool(name):
    binary, _ = _cbuild.build(f"sweep_{name}.cpp", std="c++17", opt="-O3")
    return str(binary)


def _run(binary, request, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    try:
        p = subprocess.run([binary], input=request.encode("ascii"), capture_output=True, timeout=remaining)
    except subprocess.TimeoutExpired:
        return None
    if p.returncode:
        raise ValueError(f"sweep worker exited with code {p.returncode}")
    return p.stdout.decode("ascii").replace("\r\n", "\n")


def _replay(binary, launch, candidate, max_actions, deadline):
    match = _OBSERVATION.fullmatch(candidate)
    if not match:
        return SweepResult("REJECTED", "invalid observation")
    width, kind, slot, time_text, marks_text, head_text = match.groups()
    steps, ones, head = int(time_text), int(marks_text), int(head_text)
    if steps > (1 << 60) or ones > steps or abs(head) > steps or (steps - head) % 2:
        return SweepResult("REJECTED", "impossible endpoint")
    # The verifier sees no claimed terminal fields. It reconstructs the whole
    # observation on blank with its own transition parser and tape model.
    observed = _run(binary, f"{launch}{max_actions} {width}\n", deadline)
    if observed is None or observed == "unknown\n":
        return SweepResult("UNKNOWN", "replay budget exhausted")
    if observed != candidate:
        return SweepResult("REJECTED", "observation differs from replay")
    cert = "BBSWEEP1 " + launch + candidate
    if kind == "undefined":
        return SweepResult("UNDEFINED", "first undefined read", int(width), slot,
                           steps, ones, head, None, cert)
    return SweepResult("HALT", "checked first halt", int(width), slot, steps, ones, head, kind, cert)


def check(
    table: str, certificate: str, start: str = "A", *, undefined: Policy = "stop",
    max_actions: int = DEFAULT_ACTIONS, seconds: float = DEFAULT_SECONDS,
) -> SweepResult:
    """Replay one BBSWEEP1 line. Only the separate checker is built."""
    launch = _validate(table, start, undefined, max_actions, seconds)
    prefix = "BBSWEEP1 " + launch
    if (type(certificate) is not str or len(certificate) > MAX_BYTES or not certificate.isascii()
            or not certificate.startswith(prefix)):
        return SweepResult("REJECTED", "wrong format, table, start or policy")
    verifier = _tool("check")
    return _replay(verifier, launch, certificate[len(prefix):], max_actions, time.monotonic() + seconds)


def discover(
    table: str, start: str = "A", *, undefined: Policy = "stop",
    max_actions: int = DEFAULT_ACTIONS, seconds: float = DEFAULT_SECONDS,
    widths: Sequence[int] = DEFAULT_WIDTHS,
) -> SweepResult:
    """Probe widths, extend the best clock, then check before reporting success."""
    launch = _validate(table, start, undefined, max_actions, seconds)
    if (not isinstance(widths, Sequence) or isinstance(widths, (str, bytes, bytearray))
            or not 1 <= len(widths) <= 8 or any(type(w) is not int or not 1 <= w <= 8 for w in widths)):
        raise ValueError("supply 1..8 integer widths in 1..8")
    scan, verifier = _tool("scan"), _tool("check")
    deadline = time.monotonic() + seconds
    request = f"{launch}{max_actions} " + " ".join(map(str, widths)) + "\n"
    proposal = _run(scan, request, deadline)
    if proposal is None or proposal == "unknown\n":
        return SweepResult("UNKNOWN", "discovery budget exhausted")
    result = _replay(verifier, launch, proposal, max_actions, deadline)
    if result.verdict == "REJECTED":
        return SweepResult("UNKNOWN", "proposal failed independent replay")
    return result
