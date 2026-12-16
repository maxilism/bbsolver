"""Public interface for immutable Turing machines and bounded literal runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from . import labels as _labels
from . import machine as _machine

__all__ = ["Machine", "RunResult", "run"]

_Transition = tuple[int, int, int] | None
_Table = tuple[tuple[_Transition, ...], ...]
_Rows = list[list[list[int | str] | None]]


@dataclass(frozen=True, slots=True, init=False)
class Machine:
    """An immutable transition table. Construct from text or decoded JSON rows.

    A table entry is None or (write, direction, destination). Direction is
    -1 for left or +1 for right. Live states are zero-based. Z is -1.
    """

    table: _Table

    def __init__(self, source: str | _Rows) -> None:
        code = source.strip() if isinstance(source, str) else source
        object.__setattr__(self, "table", _machine._parse_table(code, immutable=True))

    @classmethod
    def from_text(cls, text: str) -> Machine:
        """Parse compact notation or a JSON array of rows."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return cls(text)

    @property
    def states(self) -> int:
        """Number of live states, excluding Z."""
        return len(self.table)

    @property
    def symbols(self) -> int:
        """Alphabet size, including blank symbol 0."""
        return len(self.table[0])

    def to_text(self, *, compact: bool | None = None) -> str:
        """By default emit compact text through 51 states and JSON thereafter."""
        return _machine._format_table(self.table, compact=compact)


@dataclass(frozen=True, slots=True)
class RunResult:
    """Final observation of one bounded run. STEP_LIMIT is undecided."""

    status: Literal["HALT", "UNDEFINED", "STEP_LIMIT"]
    steps: int
    state: str
    state_index: int
    head: int
    ones: int
    nonblank: int
    halt_kind: Literal["explicit", "normalized"] | None

    def to_dict(self) -> dict[str, str | int | None]:
        """Return a fresh JSON-compatible dictionary of all fields."""
        if type(self) is not RunResult:
            return asdict(self)
        return {
            "status": self.status,
            "steps": self.steps,
            "state": self.state,
            "state_index": self.state_index,
            "head": self.head,
            "ones": self.ones,
            "nonblank": self.nonblank,
            "halt_kind": self.halt_kind,
        }


def _tag_undefined(machine: Machine) -> _Table:
    # Route missing entries to a fresh all-undefined row. The next probe stops
    # even at the exact step limit. This distinguishes an inserted 1RZ from
    # an explicit Z without replaying a potentially long run.
    tag = (1, 1, machine.states)
    rows = tuple(
        tuple(tag if tr is None else tr for tr in row)
        for row in machine.table
    )
    return rows + ((None,) * machine.symbols,)


def run(
    machine: Machine | str,
    steps: int,
    *,
    tape: str = "",
    head: int = 0,
    start: str | int = "A",
    undefined: Literal["stop", "1RZ"] = "stop",
    fast: bool = False,
) -> RunResult:
    """Run at most steps transitions from the supplied initial configuration.

    Tape digits start at coordinate 0. Other cells are blank. The initial
    state is a live label or zero-based index. Missing slots stop without
    taking a step unless undefined="1RZ" explicitly requests a write/move/halt.
    Set fast=True to request the optional compiled simulator.
    """
    if type(fast) is not bool:
        raise TypeError("fast must be True or False")
    return _run(machine, steps, tape=tape, head=head, start=start, undefined=undefined, fast=fast)[0]


def _run(machine, steps, *, tape, head, start, undefined, fast):
    if isinstance(machine, str):
        machine = Machine.from_text(machine)
    if not isinstance(machine, Machine):
        raise TypeError("machine must be a Machine or table text")
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if type(head) is not int:
        raise ValueError("head must be an integer coordinate")
    if not isinstance(tape, str):
        raise TypeError("tape must be a string of digits")
    q = _labels.state_index(start) if isinstance(start, str) else start
    if type(q) is not int or not 0 <= q < machine.states:
        raise ValueError(f"invalid start state: {start!r}")
    if undefined not in ("stop", "1RZ"):
        raise ValueError("undefined must be 'stop' or '1RZ'")
    table = _tag_undefined(machine) if undefined == "1RZ" else machine.table
    if fast and (steps >= 2**63 or abs(head) >= 2**31 or len(table) * machine.symbols >= 2**31):
        raise ValueError("input exceeds the compiled simulator's range")

    obs, backend = _machine._simulate_with_backend(table, steps, tape, head, q, fast)
    status, state = obs["status"], obs["state"]
    kind: Literal["explicit", "normalized"] | None = None
    if status == "HALT":
        kind = "explicit"
    elif status == "UNDEFINED" and undefined == "1RZ":
        status, state, kind = "HALT", "Z", "normalized"
    return RunResult(
        status=status,
        steps=obs["steps"],
        state=state,
        state_index=_labels.HALT if state == "Z" else _labels.state_index(state),
        head=obs["head"],
        ones=obs["ones"],
        nonblank=obs["nonblank"],
        halt_kind=kind,
    ), backend
