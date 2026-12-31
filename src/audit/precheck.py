"""Reusable deterministic grounding pre-check shared by E6 audit and scoring."""
from __future__ import annotations

import re
from typing import Any

NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def package_numbers(package: Any) -> list[float]:
    found: list[float] = []
    if isinstance(package, dict):
        for value in package.values():
            found.extend(package_numbers(value))
    elif isinstance(package, list):
        for value in package:
            found.extend(package_numbers(value))
    elif isinstance(package, (int, float)) and not isinstance(package, bool):
        found.append(float(package))
    elif isinstance(package, str):
        for match in NUMBER_RE.findall(package):
            found.append(float(match))
    return found


def numeric_precheck(number: float, package: Any, rel_tol: float = 0.05) -> str:
    candidates = package_numbers(package)
    if not candidates:
        return "not_checkable"
    for candidate in candidates:
        scale = max(abs(candidate), 1e-12)
        if abs(number - candidate) / scale <= rel_tol:
            return "within_5pct"
    return "outside_5pct"


def evidence_precheck(eid: str, available: list[str], known: list[str]) -> str:
    if eid not in known:
        return "does_not_exist"
    if eid not in available:
        return "not_available_at_t"
    return "exists_and_available"


def precheck_rationale(
    rationale: str,
    input_package: Any,
    evidence_ids: list[str] | None = None,
    evidence_available_at_t: list[str] | None = None,
    evidence_known: list[str] | None = None,
) -> dict[str, Any]:
    """Run deterministic numeric + evidence pre-check on a single rationale."""
    text = str(rationale or "")
    nums = NUMBER_RE.findall(text)
    num_results = [numeric_precheck(float(m), input_package) for m in nums]
    avail = [str(x) for x in (evidence_available_at_t or [])]
    known = [str(x) for x in (evidence_known if evidence_known is not None else avail)]
    ev_results = [evidence_precheck(str(e), avail, known) for e in (evidence_ids or [])]

    n_num = len(num_results)
    n_num_ok = sum(1 for r in num_results if r == "within_5pct")
    n_num_bad = sum(1 for r in num_results if r == "outside_5pct")
    n_ev = len(ev_results)
    n_ev_ok = sum(1 for r in ev_results if r == "exists_and_available")
    n_ev_bad = sum(1 for r in ev_results if r != "exists_and_available")
    return {
        "n_numeric": n_num,
        "n_numeric_within_5pct": n_num_ok,
        "n_numeric_outside_5pct": n_num_bad,
        "n_evidence": n_ev,
        "n_evidence_valid": n_ev_ok,
        "n_evidence_invalid": n_ev_bad,
        "has_deterministic_failure": (n_num_bad > 0 or n_ev_bad > 0),
    }
