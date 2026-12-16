"""Bounded NEST1 search and independent replay for blank-tape scores."""

from . import nested
from .report import require_compressed_case

# Keep each width within the standalone checker's default replay limits.
# Width three can expose short programs even when smaller words do not.
_BUDGETS = {
    "quick": ((1, 3), 16_000, 20_000),
    "standard": ((1, 3, 2, 4), 32_000, 100_000),
    "exhaustive": ((1, 3, 2, 4, 6, 8, 12), nested.DEFAULT_ACTIONS, nested.MAX_STEPS),
}


def _checked(case, witness, proposal=None):
    result = nested.check(case["table"], witness, start=case["start"], undefined=case["undefined"])
    if result.verdict == "UNKNOWN":
        raise RuntimeError(result.reason)
    if result.verdict != "HALT" or (proposal is not None and proposal != result):
        raise ValueError("invalid nested halt certificate or mismatched observation")
    return "HALT", str(result.steps), str(result.ones), str(result.nonblank)


def replay(case, witness):
    require_compressed_case(case, "nested")
    return _checked(case, witness)


def discover(case, effort, attempts):
    require_compressed_case(case, "nested")
    table = case["table"]
    if "Z" not in table and "---" not in table:
        attempts.append(dict(method="nested", parameters={}, outcome="UNKNOWN"))
        return None
    widths, actions, probes = _BUDGETS[effort]
    for width in widths:
        params = dict(width=width, max_actions=actions, max_steps=probes)
        result = nested.discover(table, start=case["start"], undefined=case["undefined"], **params)
        attempts.append(dict(method="nested", parameters=params, outcome=result.verdict))
        if result.verdict == "UNDEFINED":
            return None
        if result.verdict == "HALT":
            verdict, *counts = _checked(case, result.certificate, result)
            return dict(kind="nested", witness=result.certificate), verdict, counts
    return None
