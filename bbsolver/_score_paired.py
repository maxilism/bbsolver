"""Score PAIR1's checked first terminal read or translated period."""

from . import paired
from .api import Machine
from .labels import state_index
from .report import require_compressed_case

_LIMITS = {
    "quick": (paired.DEFAULT_ACTIONS, 500_000),
    "standard": (60_000, paired.DEFAULT_WORK),
    "exhaustive": (paired.MAX_ACTIONS, paired.MAX_WORK),
}


def _check(case, witness):
    result = paired.check(case["table"], witness, start=case["start"], max_work=paired.MAX_WORK)
    if result.verdict == "UNKNOWN":
        raise RuntimeError(result.reason)
    if result.verdict not in ("NH_DRIFT", "MISSING", "EXPLICIT"):
        raise ValueError("invalid paired certificate")
    return result


def _score(case, result):
    if result.verdict == "NH_DRIFT":
        return "NONHALT", None, None, None

    # PAIR1 stops before the write. A missing read only takes a step under 1RZ.
    read = result.read
    if result.verdict == "MISSING":
        if case["undefined"] != "1RZ":
            raise ValueError("missing instruction does not halt under stop policy")
        write = 1
    else:
        write = Machine(case["table"]).table[state_index(result.state)][read][0]
    ones = result.ones + (write == 1) - (read == 1)
    nonblank = result.nonblank + (write != 0) - (read != 0)
    return "HALT", str(result.steps + 1), str(ones), str(nonblank)


def replay(case, witness):
    require_compressed_case(case, "paired")
    return _score(case, _check(case, witness))


def discover(case, effort, attempts):
    require_compressed_case(case, "paired")
    actions, work = _LIMITS[effort]
    params = dict(max_actions=actions, max_work=work)
    result = paired.discover(case["table"], start=case["start"], **params)
    outcome = result.verdict
    answer = None
    if outcome == "MISSING" and case["undefined"] == "stop":
        outcome = "UNDEFINED"
    elif outcome != "UNKNOWN":
        checked = _check(case, result.certificate)
        if checked != result:
            raise ValueError("paired certificate replay mismatch")
        verdict, *counts = _score(case, checked)
        outcome = "NH_DRIFT" if verdict == "NONHALT" else "HALT"
        proof = dict(kind="paired", witness=result.certificate)
        answer = proof, verdict, counts if verdict == "HALT" else None
    attempts.append(dict(method="paired", outcome=outcome, parameters=params))
    return answer
