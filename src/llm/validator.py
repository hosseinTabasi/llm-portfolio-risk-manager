"""JSON validation, repair decision, configurable simplex normalization, and B6 imputation (Spec v2)."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

from src.llm.schemas import CANDIDATES

EQUAL_WEIGHTS: dict[str, float] = {k: 1.0 / len(CANDIDATES) for k in CANDIDATES}
VALID_REGIMES = {"low_vol", "normal", "elevated", "stress"}
FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


@dataclass
class ValidationResult:
    ok: bool
    status: str  # "valid" | "valid_normalized" | "invalid" | "imputed"
    parsed_json: dict[str, Any] | None
    weights_final: dict[str, float] | None
    error_msg: str = ""
    raw_sum: float | None = None
    sum_deviation: float | None = None


def strip_fences(raw: str) -> str:
    txt = (raw or "").strip()
    m = FENCE_RE.match(txt)
    if m:
        txt = m.group(1).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end != -1 and end > start:
        txt = txt[start : end + 1]
    return txt


def _validate_weights(
    w_obj: Any,
    min_raw_sum: float = 0.25,
    max_raw_sum: float = 4.0,
    strict_sum_tol: float = 0.02,
    enforce_strict_sum: bool = False,
) -> tuple[bool, str, dict[str, float] | None, str, float | None, float | None]:
    if not isinstance(w_obj, dict):
        return False, "invalid", None, "weights is not a dict", None, None
    keys = set(w_obj.keys())
    expected = set(CANDIDATES)
    if keys != expected:
        return False, "invalid", None, f"weights keys mismatch: missing={sorted(expected - keys)}, extra={sorted(keys - expected)}", None, None
    vals: dict[str, float] = {}
    for k in CANDIDATES:
        v = w_obj[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False, "invalid", None, f"weight {k} is not numeric", None, None
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            return False, "invalid", None, f"weight {k}={fv} is not finite >= 0", None, None
        vals[k] = fv
    total = sum(vals.values())
    dev = total - 1.0 if math.isfinite(total) else None
    if not math.isfinite(total) or total <= 0.0:
        return False, "invalid", None, f"sum(weights)={total:.4f} must be > 0", total, dev
    if enforce_strict_sum:
        if abs(total - 1.0) > strict_sum_tol:
            return False, "invalid", None, f"sum(weights)={total:.4f} outside 1.0 +/- {strict_sum_tol:.4f}", total, dev
    else:
        if total < min_raw_sum or total > max_raw_sum:
            return False, "invalid", None, f"sum(weights)={total:.4f} outside [{min_raw_sum:.2f}, {max_raw_sum:.2f}]", total, dev
    norm = {k: vals[k] / total for k in CANDIDATES}
    status = "valid" if abs(total - 1.0) <= strict_sum_tol else "valid_normalized"
    return True, status, norm, "", total, dev


def validate_response(
    system: str,
    raw_output: str,
    min_raw_sum: float = 0.25,
    max_raw_sum: float = 4.0,
    strict_sum_tol: float = 0.02,
    enforce_strict_sum: bool = False,
) -> ValidationResult:
    """Validate an LLM JSON response for M1, M2, TOP1, MEM_PROBE, or ID_PROBE.

    Default rule: normalize any schema-valid non-negative vector with raw_sum
    in [0.25, 4.0]. Status is 'valid' if |raw_sum - 1.0| <= 0.02 else 'valid_normalized'.
    """
    txt = strip_fences(raw_output)
    try:
        obj = json.loads(txt)
    except Exception as e:
        return ValidationResult(False, "invalid", None, None, f"JSON parse error: {e}", None, None)
    if not isinstance(obj, dict):
        return ValidationResult(False, "invalid", None, None, "JSON root is not an object", None, None)

    if system == "M1":
        ok_w, st_w, norm_w, err_w, raw_sum, dev = _validate_weights(
            obj.get("weights"),
            min_raw_sum=min_raw_sum,
            max_raw_sum=max_raw_sum,
            strict_sum_tol=strict_sum_tol,
            enforce_strict_sum=enforce_strict_sum,
        )
        if not ok_w:
            return ValidationResult(False, "invalid", obj, None, err_w, raw_sum, dev)
        if obj.get("regime") not in VALID_REGIMES:
            return ValidationResult(False, "invalid", obj, None, f"invalid regime={obj.get('regime')}", raw_sum, dev)
        if not isinstance(obj.get("rationale"), str) or not obj["rationale"].strip():
            return ValidationResult(False, "invalid", obj, None, "missing rationale", raw_sum, dev)
        return ValidationResult(True, st_w, obj, norm_w, "", raw_sum, dev)

    if system == "M2":
        if obj.get("action") not in {"keep", "revise"}:
            return ValidationResult(False, "invalid", obj, None, f"invalid action={obj.get('action')}", None, None)
        ok_w, st_w, norm_w, err_w, raw_sum, dev = _validate_weights(
            obj.get("weights"),
            min_raw_sum=min_raw_sum,
            max_raw_sum=max_raw_sum,
            strict_sum_tol=strict_sum_tol,
            enforce_strict_sum=enforce_strict_sum,
        )
        if not ok_w:
            return ValidationResult(False, "invalid", obj, None, err_w, raw_sum, dev)
        if not isinstance(obj.get("critique"), str) or not obj["critique"].strip():
            return ValidationResult(False, "invalid", obj, None, "missing critique", raw_sum, dev)
        if not isinstance(obj.get("rationale"), str) or not obj["rationale"].strip():
            return ValidationResult(False, "invalid", obj, None, "missing rationale", raw_sum, dev)
        return ValidationResult(True, st_w, obj, norm_w, "", raw_sum, dev)

    if system == "TOP1":
        sel = obj.get("selected_model")
        if sel not in CANDIDATES:
            return ValidationResult(False, "invalid", obj, None, f"invalid selected_model={sel}", None, None)
        if obj.get("regime") not in VALID_REGIMES:
            return ValidationResult(False, "invalid", obj, None, f"invalid regime={obj.get('regime')}", None, None)
        if not isinstance(obj.get("rationale"), str) or not obj["rationale"].strip():
            return ValidationResult(False, "invalid", obj, None, "missing rationale", None, None)
        w = {k: (1.0 if k == sel else 0.0) for k in CANDIDATES}
        return ValidationResult(True, "valid", obj, w, "", 1.0, 0.0)

    if system == "MEM_PROBE":
        if not isinstance(obj.get("known"), bool) or not isinstance(obj.get("event"), str):
            return ValidationResult(False, "invalid", obj, None, "invalid MEM_PROBE fields", None, None)
        return ValidationResult(True, "valid", obj, None, "", None, None)

    if system == "ID_PROBE":
        if (
            not isinstance(obj.get("guessed_year_month"), str)
            or not isinstance(obj.get("guessed_assets"), list)
            or obj.get("confidence") not in {"low", "medium", "high"}
        ):
            return ValidationResult(False, "invalid", obj, None, "invalid ID_PROBE fields", None, None)
        return ValidationResult(True, "valid", obj, None, "", None, None)

    return ValidationResult(False, "invalid", obj, None, f"unknown system={system}", None, None)


def impute_b6(
    error_msg: str,
    raw_sum: float | None = None,
    sum_deviation: float | None = None,
    parsed_json: dict[str, Any] | None = None,
) -> ValidationResult:
    return ValidationResult(
        ok=False,
        status="imputed",
        parsed_json=parsed_json,
        weights_final=dict(EQUAL_WEIGHTS),
        error_msg=error_msg,
        raw_sum=raw_sum,
        sum_deviation=sum_deviation,
    )
