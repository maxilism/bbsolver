"""Portable machine results and independent replay."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ._witness import publish, read_json
from .api import Machine
from .labels import dest_label, state_index

FORMAT = "bbsolver/1"
SCORE_FORMAT = "bbsolver/2"
MAX_BYTES = 32 << 20
MAX_STEPS = 10_000_000
EFFORTS = {"quick": 10_000, "standard": 100_000, "exhaustive": 1_000_000}
METHODS = ("auto", "literal", "frontier", "trace", "ngram", "repwl", "far")
_COMPRESSED = ("nested", "packed", "paired")
SCORE_METHODS = (*METHODS, *_COMPRESSED)


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _digest(record):
    return hashlib.sha256(_encode({k: v for k, v in record.items() if k != "sha256"})).hexdigest()


def _require(test, message="invalid result"):
    if not test:
        raise ValueError(message)


def machine_for(case):
    _require(type(case) is dict and set(case) == {"table", "start", "tape", "head", "undefined"})
    machine = Machine.from_text(case["table"])
    _require(state_index(case["start"]) < machine.states, "invalid start state")
    _require(type(case["head"]) is int and isinstance(case["tape"], str), "invalid head or tape")
    _require(not case["tape"].strip("0123456789"[:machine.symbols]), "invalid tape symbol")
    _require(case["undefined"] in ("stop", "1RZ"), "invalid missing instruction policy")
    return machine


def binary_case(case, machine):
    return (not case["tape"] and case["head"] == 0 and machine.symbols == 2
            and machine.states <= 8
            and (case["undefined"] == "1RZ" or all(None not in row for row in machine.table)))


def compressed_case(case):
    """Compressed witnesses refer to compact tables and a blank initial tape."""
    table = case["table"]
    return (case["tape"] == "" and type(case["head"]) is int and case["head"] == 0
            and case["undefined"] in ("stop", "1RZ")
            and type(table) is str and 6 <= len(table) <= 65536 and table.isascii()
            and table[0] in "0123456789-" and table == table.strip())


def require_compressed_case(case, method):
    _require(compressed_case(case), f"{method} requires blank tape at head 0 and a table within 64 KiB")


def compressed_adapter(kind):
    if kind == "nested":
        from . import _score_nested as adapter
    elif kind == "packed":
        from . import _score_packed as adapter
    elif kind == "paired":
        from . import _score_paired as adapter
    else:
        raise ValueError("unknown compressed method")
    return adapter


_RUN_FIELDS = {"version", "options", "attempts", "observation", "signal", "elapsed_ns", "status", "sha256"}


def _validate_run(record, scoring):
    """Check the shape of one run, without certifying search metadata or history."""
    options = record["options"]
    _require(type(options) is dict and set(options) == {"method", "steps", "effort", "command"})
    method = options["method"]
    _require(options["effort"] in EFFORTS)
    if scoring:
        _require(method in SCORE_METHODS and options["command"] == "score")
    else:
        _require(method in METHODS and options["command"] in ("analyze", "prove"))
    _require(type(options["steps"]) is int and 0 <= options["steps"] <= MAX_STEPS)
    _require(type(record["version"]) is str and type(record["elapsed_ns"]) is int
             and record["elapsed_ns"] >= 0 and type(record["sha256"]) is str)
    _require(type(record["attempts"]) is list)
    for attempt in record["attempts"]:
        _require(type(attempt) is dict and type(attempt.get("method")) is str
                 and attempt["method"].isascii() and attempt["method"].isprintable()
                 and type(attempt.get("outcome")) is str
                 and type(attempt.get("parameters", {})) is dict
                 and type(attempt.get("backend", "")) is str)

    signal = record["signal"]
    _require((signal is not None) == (record["status"] == "DISCOVERED"))
    if signal is not None:
        _require(method == "auto" and options["command"] == "analyze"
                 and type(signal) is dict and set(signal) == {"kind", "witness"}
                 and signal["kind"] in ("geometric", "accelerating", "retreat")
                 and type(signal["witness"]) is dict and signal["witness"].get("kind") == signal["kind"])

    obs = record["observation"]
    _require((obs is not None) == (method in ("literal", "auto")), "unexpected or missing observation")
    if obs is not None:
        _require(type(obs) is dict and set(obs) == {
            "status", "steps", "state", "state_index", "head", "ones", "nonblank", "halt_kind"})
        _require(all(type(obs[k]) is int for k in ("steps", "state_index", "head", "ones", "nonblank"))
                 and 0 <= obs["steps"] <= options["steps"] and 0 <= obs["ones"] <= obs["nonblank"]
                 and type(obs["state"]) is str and obs["halt_kind"] in (None, "explicit", "normalized"))
        _require(obs["status"] in ("HALT", "UNDEFINED", "STEP_LIMIT"))
        if obs["status"] == "STEP_LIMIT":
            _require(obs["steps"] == options["steps"])
        if record["status"] in ("UNKNOWN", "DISCOVERED"):
            _require(obs["status"] == "STEP_LIMIT")


def _validate(record):
    _require(type(record) is dict and record.get("format") in (FORMAT, SCORE_FORMAT), "unknown result format")
    scoring = record["format"] == SCORE_FORMAT
    counts = ("steps", "ones", "nonblank") if scoring else ("steps", "ones")
    _require(set(record) == _RUN_FIELDS | {"format", "input", "proof", "history", "verdict", *counts})
    _require(record["sha256"] == _digest(record), "result checksum mismatch")
    _validate_run(record, scoring)
    _require(type(record["history"]) is list)
    for previous in record["history"]:
        _require(type(previous) is dict and set(previous) == _RUN_FIELDS
                 and previous["status"] in ("UNKNOWN", "DISCOVERED"))
        _validate_run(previous, scoring)

    method = record["options"]["method"]
    status, verdict, proof = record["status"], record["verdict"], record["proof"]
    _require(status in ("VERIFIED", "UNKNOWN", "DISCOVERED", "OBSERVED"))
    _require((status == "VERIFIED") == (proof is not None))
    kind = None
    if proof is not None:
        _require(type(proof) is dict and set(proof) == {"kind", "witness"})
        kind, witness = proof["kind"], proof["witness"]
        _require(kind in ("literal", "trace", "decider", "frontier") or (scoring and kind in _COMPRESSED))
        expected = "decider" if method in ("ngram", "repwl", "far") else method
        _require(method == "auto" or expected == kind, "proof method mismatch")
        if kind == "literal":
            _require(verdict == "HALT" and witness is None)
        elif kind == "frontier":
            _require(verdict == "NONHALT" and type(witness) is dict)
        else:
            _require(type(witness) is str and (verdict == "HALT" or
                     (kind in ("decider", "paired") and verdict == "NONHALT")))
    elif status == "OBSERVED":
        _require(verdict == "UNDEFINED" and record["observation"] is not None)
    else:
        _require(verdict == "UNKNOWN")

    case = record["input"]
    if method in _COMPRESSED or kind in _COMPRESSED:
        require_compressed_case(case, kind or method)
    machine = machine_for(case)
    if method == "frontier" or record["signal"] is not None:
        _require(not case["tape"] and case["head"] == 0, "expected blank tape at head 0")
    elif method not in ("auto", "literal", *_COMPRESSED):
        _require(binary_case(case, machine), "incompatible binary input")

    obs = record["observation"]
    if status == "OBSERVED" or kind == "literal":
        _require(obs["status"] == verdict and all(obs[k] == record[k] for k in counts))
    elif scoring and obs is not None:
        _require(obs["status"] == "STEP_LIMIT")
    for key in counts:
        value = record[key]
        if verdict in ("NONHALT", "UNKNOWN"):
            _require(value is None)
        elif kind == "trace" or kind in _COMPRESSED:
            _require(type(value) is str and value.isascii() and value.isdigit())
            if scoring:
                _require(value == "0" or not value.startswith("0"))
        else:
            _require(type(value) is int and value >= 0)
    if scoring and machine.symbols == 2:
        _require(record["nonblank"] == record["ones"])
    return machine


def load(source):
    """Read a result or validate an in-memory record. This does not replay it."""
    return _read(source)[0]


def _read(source):
    try:
        record = source if isinstance(source, dict) else read_json(Path(source), MAX_BYTES)
        return record, _validate(record)
    except (TypeError, KeyError, IndexError, RecursionError, OverflowError) as exc:
        raise ValueError("malformed result") from exc


def save(record, path):
    """Write one JSON record to a new file."""
    data = _encode(load(record)) + b"\n"
    _require(len(data) <= MAX_BYTES, "result exceeds 32 MiB")
    publish(path, data)


_DIGITS = bytes.maketrans(b"0123456789", bytes(range(10)))


def _literal(machine, case, limit):
    """Replay directly from the input, including a missing read at the limit."""
    q, h = state_index(case["start"]), case["head"]
    # Only cells within limit moves of the head can change. Count the rest
    # in place, including prepared tapes arbitrarily far from the initial head.
    initial = case["tape"]
    origin = h - limit
    tape = bytearray(2 * limit + 1)
    left, right = max(0, origin), min(len(initial), h + limit + 1)
    outside_ones = initial.count("1")
    outside_nonblank = len(initial) - initial.count("0")
    if left < right:
        cells = initial[left:right].encode("ascii").translate(_DIGITS)
        tape[left - origin:right - origin] = cells
        outside_ones -= cells.count(1)
        outside_nonblank -= len(cells) - cells.count(0)
    kind = None
    for clock in range(limit + 1):
        if q == -1:
            status = "HALT"
            break
        op = machine.table[q][tape[h - origin]]
        if op is None and case["undefined"] == "stop":
            status = "UNDEFINED"
            break
        if clock == limit:
            status = "STEP_LIMIT"
            break
        write, move, q = op or (1, 1, -1)
        tape[h - origin] = write
        h += move
        if q == -1:
            kind = "explicit" if op else "normalized"
    return dict(status=status, steps=clock, state=dest_label(q), state_index=q, head=h,
                ones=outside_ones + tape.count(1), nonblank=outside_nonblank + len(tape) - tape.count(0),
                halt_kind=kind)


def _decider(text, case):
    from .nhcheck import BODY_LINES, check_record, num

    _require(isinstance(text, str) and text.isascii() and text.endswith("\n"))
    header, *body = text[:-1].split("\n")
    fields = header.split("\t")
    _require(len(fields) >= 4 and fields[:3] == ["V", case["table"], case["start"]],
             "certificate input mismatch")
    tag = fields[3]
    _require(len(body) == BODY_LINES.get(tag, 0))
    if tag in ("NH_CYCLER", "NH_TC"):
        _require(num(fields[-1]) <= MAX_STEPS, "cycle exceeds replay limit")
    if tag == "HALT":
        _require(len(fields) == 6 and num(fields[4]) <= MAX_STEPS, "halt exceeds replay limit")
    _require(check_record(fields, body) is True, "invalid decider certificate")
    if tag == "HALT":
        ones = int(fields[5])
        return "HALT", int(fields[4]), ones, ones
    return "NONHALT", None, None, None


def _claim(machine, case, proof, obs):
    kind, witness = proof["kind"], proof["witness"]
    if kind == "literal":
        _require(witness is None and obs and obs["status"] == "HALT")
        return "HALT", obs["steps"], obs["ones"], obs["nonblank"]
    _require(not case["tape"] and case["head"] == 0, "proof requires blank tape at head 0")
    if kind == "frontier":
        from .frontier import check

        result = check(case["table"], case["start"], witness)
        _require(result.verdict == "NH_FRONTIER", "invalid frontier certificate")
        return "NONHALT", None, None, None
    if kind in _COMPRESSED:
        return compressed_adapter(kind).replay(case, witness)
    _require(binary_case(case, machine), "incompatible binary proof")
    if kind == "decider":
        return _decider(witness, case)
    _require(kind == "trace" and isinstance(witness, str), "unknown proof")
    from .trace_cli import isolated_worker

    result = isolated_worker(dict(mode="check-text", table=case["table"], start=case["start"],
                                  witness=witness, max_work=10_000_000, mem_mib=384), 15)
    if result["verdict"] in ("UNKNOWN", "ERROR"):
        raise RuntimeError(result.get("reason", "trace replay unavailable"))
    _require(result["verdict"] == "HALT", "invalid block trace")
    steps, ones = result["args"]
    return "HALT", steps, ones, ones


def verify(source):
    """Recompute the verdict. Only a replayed proof can return VERIFIED."""
    record, machine = _read(source)
    case = record["input"]
    obs, proof = record["observation"], record["proof"]
    try:
        if obs is not None:
            # A halt or a missing read can be checked at its exact step.
            # STEP_LIMIT must account for the full budget in _validate_run.
            replay = _literal(machine, case, obs["steps"])
            _require(_encode(obs) == _encode(replay), "observation mismatch")
        if proof is not None:
            verdict, steps, ones, nonblank = _claim(machine, case, proof, obs)
            status = "VERIFIED"
        elif obs and obs["status"] == "UNDEFINED":
            status, verdict = "OBSERVED", "UNDEFINED"
            steps, ones, nonblank = obs["steps"], obs["ones"], obs["nonblank"]
        else:
            _require(obs is None or obs["status"] == "STEP_LIMIT")
            status = "DISCOVERED" if record["signal"] else "UNKNOWN"
            verdict, steps, ones, nonblank = "UNKNOWN", None, None, None
        summary = dict(status=status, verdict=verdict, steps=steps, ones=ones)
        if record["format"] == SCORE_FORMAT:
            summary["nonblank"] = nonblank
        _require(_encode(summary) == _encode({k: record[k] for k in summary}), "verdict mismatch")
        if status == "DISCOVERED":
            summary["status"] = "UNKNOWN"
        return summary
    except (TypeError, KeyError, IndexError, RecursionError, OverflowError) as exc:
        raise ValueError("malformed proof") from exc
