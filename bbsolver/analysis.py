"""Analyze one machine or continue an open result."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from . import __version__
from .api import Machine, _run
from .report import (EFFORTS, FORMAT, MAX_STEPS, METHODS, SCORE_FORMAT, SCORE_METHODS,
                     _COMPRESSED, _digest, _literal, binary_case, compressed_adapter,
                     compressed_case, load, machine_for)


def _stages(method, effort):
    from .decide import STAGES

    stages = STAGES["wide" if effort == "exhaustive" else effort]
    if method == "far":
        stages = STAGES["standard"]
    elif method == "repwl" and effort == "quick":
        stages = STAGES["standard"]
    for stage in stages:
        if method == "auto":
            if stage.get("steps", 0) <= MAX_STEPS:
                yield stage
        elif method == "far" and stage["prover"] == "far":
            yield stage
        elif method in ("ngram", "repwl") and stage.get(method):
            # The dedicated RepWL pass already includes all the smaller budgets.
            if method == "repwl" and stage["name"] == "short-closures":
                continue
            yield dict(name=method + "/" + stage["name"], prover="decide", steps=0,
                       skip_graph=True, **{method: stage[method]})


def _decide(case, stages, attempts):
    from ._cbuild import BuildError
    from .decide import decide_pairs

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "claim"
        for stage in stages:
            try:
                row, = decide_pairs([(case["table"], case["start"])], stages=[stage],
                                    threads=1, checker="py", cert_out=path)
            except BuildError:
                attempts.append(dict(method=stage["name"], outcome="UNAVAILABLE"))
                break
            attempts.append(dict(method=stage["name"], parameters=dict(stage), outcome=row["verdict"]))
            if row["rejected"]:
                raise ValueError("decider certificate rejected")
            if row["checked"]:
                proof = dict(kind="decider", witness=path.read_text(encoding="ascii"))
                return proof, row["status"], list(map(int, row["args"])) if row["status"] == "HALT" else None
    return None


def _remaining_stages(method, effort, history):
    # History can include runs from other releases, unavailable engines and
    # older resumes that recorded no attempts. Only skip matching settings.
    done = [a.get("parameters") for run in history if run["version"] == __version__
            for a in run["attempts"] if a["outcome"] == "UNKNOWN"]
    stages = [s for s in _stages(method, effort) if s not in done]
    if not stages and method != "auto":
        hint = "Change the method."
        if effort != "exhaustive" and any(s not in done for s in _stages(method, "exhaustive")):
            hint = "Try --effort exhaustive or change the method."
        raise ValueError(f"{method} stages exhausted at {effort} effort. {hint}")
    return stages


def _can_use_frontier(case):
    return not case["tape"] and case["head"] == 0 and len(case["table"]) < 60_000


def _has_halt(case):
    return "Z" in case["table"] or (case["undefined"] == "1RZ" and "---" in case["table"])


def _score_fallbacks(case, machine, effort, attempts, stages):
    # Try the cheap binary stage before compressed searches. Leave the
    # larger nonhalting searches until after trying to reach a first halt.
    if stages:
        quick = [stage for stage in _stages("auto", "quick") if stage in stages]
        if quick:
            result = _decide(case, quick, attempts)
            if result:
                return result
            if attempts[-1]["outcome"] == "UNAVAILABLE":
                stages = []
            else:
                stages = [s for s in stages if s not in quick]

    # Only paired can prove nonhalting. Avoid a C++ build on quick runs.
    if not _has_halt(case):
        methods = ("paired",)
    elif effort == "quick":
        methods = ("nested", "paired")
    elif machine.symbols == 2:
        methods = ("packed", "nested", "paired")
    else:
        methods = ("nested", "paired", "packed")
    for method in methods:
        result = compressed_adapter(method).discover(case, effort, attempts)
        if result or attempts[-1]["outcome"] == "UNDEFINED":
            return result
    if stages:
        return _decide(case, stages, attempts)
    return None


def _search(case, machine, options, attempts, history):
    method, effort = options["method"], options["effort"]
    level = tuple(EFFORTS).index(effort)
    if method in _COMPRESSED:
        return compressed_adapter(method).discover(case, effort, attempts)
    if method in ("frontier", "auto") and _can_use_frontier(case):
        from .frontier import Bounds, detect

        bounds = Bounds(max_actions=(1000, 20_000, 550_000)[level])
        result = detect(case["table"], case["start"], bounds=bounds)
        attempts.append(dict(method="frontier", parameters=asdict(bounds), outcome=result.verdict))
        if result.verdict == "NH_FRONTIER":
            return dict(kind="frontier", witness=result.certificate), "NONHALT", None
    elif method == "frontier":
        raise ValueError("frontier requires blank tape at head 0 and a table under 60000 bytes")
    if method == "frontier":
        return None
    binary = binary_case(case, machine)
    if not binary and method != "auto":
        raise ValueError(f"{method} needs a binary table of at most eight states on blank tape "
                         "at head 0. With missing instructions, specify --undefined 1RZ.")
    scoring = options["command"] == "score" and method == "auto"
    if method == "trace" or (binary and method == "auto" and level > 0 and (not scoring or _has_halt(case))):
        from .trace_cli import isolated_worker

        params = dict(widths=[2, 6, 4], max_actions=(5000, 90_000, 300_000)[level],
                      max_work=10_000_000, mem_mib=384)
        seconds = (2, 5, 15)[level]
        result = isolated_worker(dict(mode="discover-trace", table=case["table"],
                                      start=case["start"], **params), seconds)
        attempts.append(dict(method="trace", parameters=dict(seconds=seconds, **params),
                             outcome=result["verdict"]))
        if result["verdict"] == "HALT":
            return dict(kind="trace", witness=result["witness"]), "HALT", result["args"]
        if result["verdict"] == "ERROR":
            raise RuntimeError(result["reason"])
        if result["verdict"] == "REJECTED":
            raise ValueError(result["reason"])
    if method == "trace":
        return None
    stages = _remaining_stages(method, effort, history) if binary else []
    if scoring and compressed_case(case):
        return _score_fallbacks(case, machine, effort, attempts, stages)
    if stages:
        return _decide(case, stages, attempts)
    return None


def _investigate(command, machine, *, start="A", tape="", head=0, undefined="stop",
                 effort="standard", method=None, steps=None, previous=None):
    started = perf_counter_ns()
    if effort not in EFFORTS:
        raise ValueError("invalid effort")
    if method is None:
        method = "auto" if steps is None else "literal"
    if method not in SCORE_METHODS:
        raise ValueError("invalid method")
    if command != "score" and method not in METHODS:
        raise ValueError(f"{method} requires a score result" if previous else f"{method} requires score")
    if steps is not None and method not in ("auto", "literal"):
        raise ValueError("--steps applies to literal simulation")
    limit = EFFORTS[effort] if steps is None else steps
    if type(limit) is not int or not 0 <= limit <= MAX_STEPS:
        raise ValueError(f"expected 0 to {MAX_STEPS} steps")
    if isinstance(machine, str):
        machine = Machine.from_text(machine)
    if not isinstance(machine, Machine):
        raise TypeError("expected a Machine or table text")
    case = dict(table=machine.to_text(compact=True), start=start, tape=tape, head=head, undefined=undefined)
    machine_for(case)
    options = dict(command=command, effort=effort, method=method, steps=limit)
    attempts, history = [], []
    if previous:
        summary = {k: previous[k] for k in ("version", "options", "attempts", "signal", "observation",
                                            "status", "elapsed_ns", "sha256")}
        try:
            history = deepcopy([*previous["history"], summary])
        except RecursionError as exc:
            raise ValueError("result history nesting too deep") from exc
    obs = proof = signal = steps = ones = nonblank = None
    status = verdict = "UNKNOWN"
    if method in ("auto", "literal"):
        observed, backend = _run(machine, limit, tape=tape, head=head, start=start,
                                 undefined=undefined, fast=None)
        obs = observed.to_dict()
        attempts.append(dict(method="literal", backend=backend, parameters=dict(steps=limit),
                             outcome=obs["status"]))
        if obs["status"] != "STEP_LIMIT":
            verdict, steps, ones = obs["status"], obs["steps"], obs["ones"]
            status = "OBSERVED"
            nonblank = obs["nonblank"]
            if (verdict == "HALT" or command == "score") and _literal(machine, case, steps) != obs:
                raise ValueError("literal replay mismatch")
            if verdict == "HALT":
                proof = dict(kind="literal", witness=None)
                status = "VERIFIED"
    if status == "UNKNOWN" and method != "literal":
        result = _search(case, machine, options, attempts, history)
        if result:
            proof, verdict, counts = result
            status = "VERIFIED"
            if counts and proof["kind"] in _COMPRESSED:
                steps, ones, nonblank = counts
            elif counts:
                steps, ones = counts
                nonblank = ones
        elif (method == "auto" and command == "analyze" and not tape and head == 0
              and machine.states <= 256):
            from .discovery import scan

            row = scan(machine, steps=limit, start=start, undefined=undefined)
            attempts.append(dict(method="scan", parameters=dict(steps=limit, span=row["span_limit"],
                                                                context=row["context"]), outcome=row["signal"]))
            if row["signal"] != "none":
                signal = dict(kind=row["signal"], witness=row["witness"])
                status = "DISCOVERED"
    record = dict(format=FORMAT, version=__version__, input=case, options=options, attempts=attempts,
                  observation=obs, signal=signal, proof=proof, history=history,
                  elapsed_ns=perf_counter_ns() - started, status=status, verdict=verdict, steps=steps, ones=ones)
    if command == "score":
        record.update(format=SCORE_FORMAT, nonblank=nonblank)
    record["sha256"] = _digest(record)
    return record


def analyze(machine, **options):
    """Run the selected methods and look for growth signals on open blank starts."""
    return _investigate("analyze", machine, **options)


def prove(machine, **options):
    """Search for a proof without ranking open cases."""
    return _investigate("prove", machine, **options)


def score(machine, *, start="A", tape="", head=0, undefined="stop", effort="standard",
          method=None, steps=None):
    """Search for exact steps, ones and nonblank counts from one initial configuration.

    A step budget alone selects literal simulation. Use method="auto" to
    continue with compatible proof searches after reaching the budget.
    """
    return _investigate("score", machine, start=start, tape=tape, head=head, undefined=undefined,
                        effort=effort, method=method, steps=steps)


def resume(source, *, effort=None, method=None, steps=None):
    """Revisit an open input with a larger budget or a different method."""
    old = load(source)
    if old["status"] not in ("UNKNOWN", "DISCOVERED"):
        raise ValueError("resume requires an open result")
    options = old["options"]
    if method is None:
        method = options["method"] if steps is None else "literal"
    same = method == options["method"]
    if effort is None:
        effort = options["effort"]
        if steps is None and same:
            if method == "literal":
                steps = min(MAX_STEPS, max(options["steps"] * 10, 1))
            elif effort != "exhaustive":
                effort = tuple(EFFORTS)[tuple(EFFORTS).index(effort) + 1]
    if effort not in EFFORTS:
        raise ValueError("invalid effort")
    if steps is None and method in ("auto", "literal"):
        steps = max(options["steps"], EFFORTS[effort])
    if same and EFFORTS[effort] < EFFORTS[options["effort"]]:
        raise ValueError("cannot decrease effort for the same method")
    case = dict(old["input"])
    if method in ("auto", "literal") and options["method"] in ("auto", "literal"):
        if type(steps) is not int or steps < options["steps"]:
            raise ValueError("expected an integer step budget at least as large as before")
        can_search = compressed_case(case) if options["command"] == "score" else _can_use_frontier(case)
        literal_only = method == "literal" or not can_search
        if steps == options["steps"] and (literal_only or (same and effort == options["effort"])):
            raise ValueError("increase the step budget or change the method")
    if same and effort == options["effort"]:
        unavailable = any(a["outcome"] == "UNAVAILABLE" for a in old["attempts"])
        if method in ("frontier", "trace") or (method in _COMPRESSED and not unavailable):
            raise ValueError("increase the effort or change the method")
    return _investigate(options["command"], case.pop("table"), **case, effort=effort,
                        method=method, steps=steps, previous=old)
