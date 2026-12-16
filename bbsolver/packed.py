"""Discover and independently check finite runs by repeating fixed-width crossings.

The scanner and verifier are separate C++17 programs. Verification never loads the
scanner. A missing transition stops before execution unless explicitly normalized.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from . import Machine, _cbuild
from .labels import state_index

__all__ = ["PackedResult", "discover", "check"]
DEFAULT_WIDTHS = (
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    14,
    15,
    16,
    18,
    20,
    21,
    22,
    24,
    26,
    27,
    28,
    30,
    32,
    36,
)
MAX_BYTES = 8 * 1024 * 1024
Policy = Literal["stop", "1RZ"]


@dataclass(frozen=True, slots=True)
class PackedResult:
    """A checked observation, a rejected witness, or an inconclusive search."""

    verdict: Literal["HALT", "UNDEFINED", "UNKNOWN", "REJECTED"]
    reason: str
    steps: int | None = None
    ones: int | None = None
    halt_kind: Literal["explicit", "normalized"] | None = None
    certificate: str | None = field(default=None, repr=False)
    _population: int | None = field(default=None, repr=False)

    @property
    def nonblank(self) -> int | None:
        """All nonzero symbols. This equals ones on a binary tape."""
        return self.ones if self._population is None else self._population

    def to_dict(self) -> dict[str, str | None]:
        """Keep large integers as decimal strings. Read certificate separately."""
        fields = {
            "verdict": self.verdict,
            "reason": self.reason,
            "halt_kind": self.halt_kind,
            "steps": None if self.steps is None else str(self.steps),
            "ones": None if self.ones is None else str(self.ones),
            "sha256": None
            if self.certificate is None
            else hashlib.sha256(self.certificate.encode("ascii")).hexdigest(),
        }
        if self._population is not None:
            fields["nonblank"] = str(self._population)
        return fields


def _input(table: str, start: str, undefined: Policy, seconds: float) -> tuple[str, int]:
    if type(seconds) not in (int, float) or not 0 < seconds <= 86400 or not math.isfinite(seconds):
        raise ValueError("seconds must be positive and at most 86400")
    if undefined not in ("stop", "1RZ"):
        raise ValueError("undefined must be 'stop' or '1RZ'")
    if (type(table) is not str or not 6 <= len(table) <= 65536 or not table.isascii()
            or table[0] not in "0123456789-"):
        raise ValueError("supply one compact table within 64 KiB")
    machine = Machine.from_text(table)
    if table != machine.to_text(compact=True):
        raise ValueError("expected a compact table with 2 to 10 symbols")
    if type(start) is not str or len(start) > 6 or not 0 <= state_index(start) < machine.states:
        raise ValueError("expected a live start label")
    tag = "BBPACK1" if machine.symbols == 2 else "BBPACK2"
    return f"{tag} {table} {start} {undefined} ", 64 // (machine.symbols-1).bit_length()


def _tool(name: str):
    binary, _ = _cbuild.build(f"packed_{name}.cpp", std="c++17", opt="-O3", extra=("-ftrapv",))
    return str(binary)


def _worker(cmd: list[str], request: str, deadline: float) -> str | None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    try:
        p = subprocess.run(cmd, input=request.encode("ascii"), capture_output=True, timeout=remaining)
    except subprocess.TimeoutExpired:
        return None
    if p.returncode:
        raise ValueError(f"packed worker exited with code {p.returncode}")
    return p.stdout.decode("ascii").replace("\r\n", "\n")


def _replay(binary: str, prefix: str, text: str, deadline: float) -> PackedResult:
    if not isinstance(text, str) or len(text) > MAX_BYTES or not text.isascii():
        return PackedResult("REJECTED", "invalid certificate encoding or size")
    if not text.startswith(prefix) or not text.endswith("\n"):
        return PackedResult("REJECTED", "wrong format, table, start or policy")
    if text.count("\n") != 1 or "\r" in text or "\x00" in text:
        return PackedResult("REJECTED", "expected exactly one line")
    multi = prefix.startswith("BBPACK2 ")
    if multi and ("  " in text or text.endswith(" \n") or not text[:-1].isprintable()):
        return PackedResult("REJECTED", "expected single spaces between fields")
    receipt = text if multi else text[len("BBPACK1 ") :]
    checked = _worker([binary], receipt, deadline)
    if checked is None:
        return PackedResult("UNKNOWN", "replay deadline")
    if checked == "REJECT\n":
        return PackedResult("REJECTED", "invalid proof or exceeded checker bound")
    if checked != "ACCEPT\n":
        raise ValueError("unexpected response from the packed checker")
    fields = text.split(maxsplit=10)
    kind, steps, ones = fields[4], int(fields[7]), int(fields[8])
    population = int(fields[9]) if multi else None
    if kind == "undefined":
        return PackedResult("UNDEFINED", "first undefined read", steps, ones, None, text, population)
    if kind not in ("explicit", "normalized"):
        raise ValueError("unexpected terminal action from the packed checker")
    return PackedResult("HALT", "checked first halt", steps, ones, kind, text, population)


def check(
    table: str, certificate: str, start: str = "A", *, undefined: Policy = "stop", seconds: float = 10
) -> PackedResult:
    """Bind BBPACK1 or BBPACK2 to a blank input and compile only the checker."""
    prefix, _ = _input(table, start, undefined, seconds)
    binary = _tool("check")
    return _replay(binary, prefix, certificate, time.monotonic() + seconds)


def discover(
    table: str,
    start: str = "A",
    *,
    undefined: Policy = "stop",
    seconds: float | None = None,
    max_actions: int | None = None,
    widths: Sequence[int] = DEFAULT_WIDTHS,
    extended: bool = False,
) -> PackedResult:
    """Try several word widths, refine the most advanced, and replay every candidate.

    The combined timeout starts after compiling the tools. Extended search also
    tries the narrowest requested width and allows more repeats. Explicit limits
    override the profile defaults. No result certifies nonhalting.
    """
    if type(extended) is not bool:
        raise ValueError("extended must be a boolean")
    if seconds is None:
        seconds = 15 if extended else 2
    if max_actions is None:
        max_actions = 8_000_000 if extended else 4_194_304
    prefix, limit = _input(table, start, undefined, seconds)
    if type(max_actions) is not int or not 1 <= max_actions <= 8_000_000:
        raise ValueError("max_actions must be an integer in 1..8000000")
    if widths is DEFAULT_WIDTHS:
        widths = tuple(w for w in DEFAULT_WIDTHS if w <= limit)
    if (
        not isinstance(widths, Sequence)
        or not 1 <= len(widths) <= 64
        or any(type(w) is not int or not 1 <= w <= limit for w in widths)
    ):
        raise ValueError(f"supply 1 to 64 widths, each an integer in 1..{limit}")
    cmd = [_tool("scan"), str(max_actions)]
    if extended:
        cmd.append("--extended")
    if undefined == "stop":
        cmd.append("--stop")
    cmd.extend(map(str, widths))
    verifier = _tool("check")
    deadline = time.monotonic() + seconds
    raw = _worker(cmd, f"{table} {start}\n", deadline)
    if raw is None:
        return PackedResult("UNKNOWN", "discovery deadline")
    fields = raw.split()
    if fields and fields[0] == "unresolved":
        return PackedResult("UNKNOWN", "search exhausted")
    # The scanner prints the terminal fields, three diagnostic numbers,
    # any repeat triples and finally its elapsed microseconds.
    count = 6 if prefix.startswith("BBPACK2 ") else 5
    if len(fields) < count + 4 or fields[0] not in ("explicit", "normalized", "undefined"):
        raise ValueError("unexpected response from the packed scanner")
    line = " ".join(fields[:count] + fields[count + 3 : -1])
    result = _replay(verifier, prefix, prefix + line + "\n", deadline)
    if result.verdict == "REJECTED":
        return PackedResult("UNKNOWN", "no proposal passed independent replay")
    return result
