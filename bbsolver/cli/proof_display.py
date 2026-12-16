"""Summarize exactly what each proof or partial result establishes."""

from __future__ import annotations

_SCOPE = {
    "HALT": "Checked first halt from blank tape",
    "UNDEFINED": "Stopped before a missing instruction",
    "PREFIX": "Checked live prefix, before the next instruction",
    "EXPLICIT": "First terminal read, before executing the explicit halt",
    "MISSING": "First terminal read at a missing instruction",
    "ARRIVED": "First live arrival at the target cell",
    "NH_DRIFT": "Runs forever from blank tape by repeating a shift",
    "NH_FRONTIER": "Runs forever from blank tape by repeating an outward shift",
    "LOCAL_ONLY": "Local period checked, reachability from blank tape unchecked",
    "NH_CROSSING": "Repeated growth proves nonhalting from blank tape",
    "NH_PREPARED": "Runs forever on the prepared tape",
    "LOCAL_CROSSING": "Local insertion rule only",
    "LOCAL_RESTORATION": "Local marker restoration only",
    "NONHALT": "Runs forever from blank tape",
    "GUARD_EQUIVALENT": "Equivalent tests with a delay on every initial tape",
    "BLANK_EVENTS": "All occurrences of the requested events on blank tape",
    "MATCHED_LANDMARKS": "Finite match at the selected visits",
    "JOINED_STARTS": "Checked joins between blank starts on the same table",
    "UNKNOWN": "The question remains open",
    "REJECTED": "The checker rejected the evidence",
    "ERROR": "The worker could not finish",
}
_HINT = "Use --json for the full result."
_LABELS = {"next_kind": "next instruction", "population": "nonblank"}


def _text(value: str | int) -> str:
    """Abbreviate large counts without changing Python's decimal conversion limit."""
    if isinstance(value, int):
        if value.bit_length() > 512:
            return f"({value.bit_length():,}-bit integer)"
        value = str(value)
    digits = value.removeprefix("-")
    if digits.isascii() and digits.isdigit():
        if len(digits) > 60:
            return f"{value[:16]}...{value[-8:]} ({len(digits):,} digits)"
        return f"{int(value):,}"
    text = value if value.isprintable() else repr(value)
    return text if len(text) <= 160 else text[:157] + "..."


def _fields(record: dict, *keys: str) -> str:
    parts = []
    for key in keys:
        value = record.get(key)
        if type(value) not in (int, str):
            continue
        if key in ("steps", "period", "delay"):
            unit = "step" if value in (1, "1") else "steps"
            prefix = "" if key == "steps" else key + " "
            parts.append(f"{prefix}{_text(value)} {unit}")
        else:
            label = _LABELS.get(key, key)
            parts.append(f"{label.replace('_', ' ')} {_text(value)}")
    return "   ".join(parts)


def _details(status: str, result: dict):
    if status in ("UNKNOWN", "REJECTED", "ERROR", "NONHALT"):
        reason = result.get("reason")
        if isinstance(reason, str):
            if reason == "prefix_halts":
                yield "The frontier search encountered a possible halt in the prefix"
            else:
                label = reason.replace("_", " ") if reason.isidentifier() else reason
                yield "Reason   " + _text(label)

    if status in ("NH_FRONTIER", "LOCAL_ONLY"):
        data = result.get("certificate") or result.get("details")
        if isinstance(data, dict):
            yield _fields(data, "start", "time", "state", "population")
            yield _fields(data, "period", "side", "shift", "gain")
    elif status == "GUARD_EQUIVALENT":
        yield _fields(result, "start", "target", "event", "delay")
    elif status == "BLANK_EVENTS":
        times = result.get("times")
        if isinstance(times, dict):
            for event, hits in times.items():
                sample = ", ".join(map(str, hits[:6])) or "none"
                if len(hits) > 6:
                    sample += f", ... ({len(hits):,} total)"
                yield f"{event}   times {sample}"
    elif status == "JOINED_STARTS":
        rows = result.get("rows", [])
        joins = [row for row in rows if row[0] != row[1]]
        yield f"Starts   {len(rows):,}   groups {len(rows) - len(joins):,}"
        for member, root, t, u, _, dx in joins[:3]:
            yield f"{member} at step {u} matches {root} at step {t}   shift {dx}"
        if len(joins) > 3:
            yield f"Showing 3 of {len(joins):,} joins"
    elif status == "MATCHED_LANDMARKS":
        yield _fields(result, "count", "states", "site")
        if result.get("last"):
            t, u = result["last"][:2]
            yield f"Last match   reference step {t}   candidate step {u}"
    elif status in ("NH_CROSSING", "NH_PREPARED", "LOCAL_CROSSING"):
        yield _fields(result, "begin", "end", "view")
        point = result.get("milestone")
        if isinstance(point, dict):
            yield "Milestone   " + _fields(point, "time", "head", "state", "ones", "nonblank")
    elif status == "LOCAL_RESTORATION":
        yield _fields(result, "marker", "direction", "original", "temporary", "base_steps")
    elif status == "HALT" and result.get("check") == "block-trace":
        args = result.get("args")
        if isinstance(args, list) and len(args) == 2:
            yield "Block trace   " + _fields(dict(steps=args[0], ones=args[1]), "steps", "ones")
    elif status == "NH_DRIFT":
        yield "Period starts after " + _fields(result, "steps", "slot", "head", "ones", "nonblank")
        yield _fields(result, "period", "shift", "gain")
    else:
        if status == "ARRIVED" and result.get("kind") == "rank":
            yield "Ranked proof, arrival time unknown   " + _fields(result, "launch_steps")
        if status not in ("UNKNOWN", "REJECTED", "ERROR"):
            yield _fields(result, "steps", "slot", "head", "ones", "nonblank")
        if status in ("PREFIX", "ARRIVED"):
            yield _fields(result, "state", "read", "next_kind")
        elif status == "NONHALT":
            yield _fields(result, "cycle_start", "period")
        frontier = result.get("frontier")
        if isinstance(frontier, dict) and status in ("UNKNOWN", "NONHALT"):
            yield "Checked prefix   " + _fields(frontier, "steps", "head", "ones", "nonblank")


def format_proof(mode: str, result: object, *, out=None) -> str:
    """Render an emitted record without changing it or reading the witness file."""
    record = result if isinstance(result, dict) else {}
    status = record.get("verdict") or record.get("status")
    if not isinstance(status, str) or status not in _SCOPE:
        label = _text(status) if isinstance(status, str) else mode
        return f"{label}   {_HINT}"
    title = f"{status}  {_SCOPE[status]}"
    kind = record.get("halt_kind") or record.get("kind")
    if status == "HALT" and kind in ("explicit", "normalized"):
        title += " (explicit)" if kind == "explicit" else " (normalized 1RZ)"
    lines = [title]
    lines.extend(line for line in _details(status, record) if line)

    # Frontier and crossing preserve older JSON formats without a file field.
    path = record.get("file")
    if (mode == "frontier" and status == "NH_FRONTIER") or (
        mode == "crossing" and status in ("LOCAL_CROSSING", "NH_CROSSING", "NH_PREPARED")
    ):
        path = out or path
    if path:
        name = str(path)
        lines.append("Saved   " + (name if name.isprintable() else repr(name)))
    lines.append(_HINT)
    return "\n".join(lines)
