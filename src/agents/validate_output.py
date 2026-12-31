"""Stage 6 / H.1 / H.5 output validator with bps-vs-decimal and percent-vs-decimal
unit-confusion checks, bounds checking, coherence flagging, var975 imputation,
S4 multiplier conversion, and reasoning-leak checks.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from src.agents.schema import NUMERIC_FORECAST_FIELDS, S4_MULTIPLIER_FIELDS
from src.scoring.reasoning_check import check_output as check_reasoning

REQUIRED_LLM_NUMERIC = (
    "var_1d_95",
    "var_1d_99",
    "var_10d_95",
    "var_10d_99",
    "es_1d_975",
    "es_10d_975",
    "vol_10d",
    "p_drawdown_10d",
)

BOUNDS = {
    "var_1d_95": (-0.05, 1.0, True),     # exclusive lower per Stage 6 acceptance check (> -0.05)
    "var_1d_99": (-0.05, 1.0, True),
    "var_1d_975": (-0.05, 1.0, True),
    "var_10d_95": (-0.05, 1.5, True),
    "var_10d_99": (-0.05, 1.5, True),
    "var_10d_975": (-0.05, 1.5, True),
    "es_1d_975": (0.0, 1.5, True),       # strictly positive
    "es_10d_975": (0.0, 3.0, True),      # strictly positive
    "vol_10d": (0.0, 3.0, True),         # strictly positive
    "p_drawdown_10d": (0.0, 1.0, False), # inclusive [0, 1]
}


@dataclass
class ValidationResult:
    valid: bool
    parsed: dict[str, Any] | None = None
    reasons: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    s4_raw_multipliers: dict[str, float] | None = None


def extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, "empty_output"
    stripped = raw_text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.I | re.S)
    body = fence.group(1).strip() if fence else stripped
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return None, "invalid_json"
    if not isinstance(obj, dict):
        return None, "not_a_json_object"
    return obj, None


def _check_unit_confusion(
    obj: dict[str, Any],
    anchor_var_1d_95: float | None = None,
) -> list[str]:
    """Detect bps-vs-decimal (10,000x) and percent-vs-decimal (100x) unit confusion."""
    reasons: list[str] = []
    v95 = obj.get("var_1d_95")
    es1 = obj.get("es_1d_975")
    vol = obj.get("vol_10d")
    if isinstance(v95, (int, float)) and not isinstance(v95, bool):
        if v95 > 5.0:
            reasons.append("unit_confusion_bps_suspected")
        elif anchor_var_1d_95 is not None and anchor_var_1d_95 > 1e-4:
            ratio = v95 / anchor_var_1d_95
            if 500.0 <= ratio <= 50000.0:
                reasons.append("unit_confusion_bps_vs_anchor")
            elif 20.0 <= ratio < 500.0:
                reasons.append("unit_confusion_percent_vs_anchor")
    if isinstance(es1, (int, float)) and not isinstance(es1, bool) and es1 > 5.0:
        if "unit_confusion_bps_suspected" not in reasons:
            reasons.append("unit_confusion_bps_suspected")
    if isinstance(vol, (int, float)) and not isinstance(vol, bool) and vol > 5.0:
        if "unit_confusion_bps_suspected" not in reasons:
            reasons.append("unit_confusion_bps_suspected")
    return reasons


def _logit(p: float) -> float:
    p = min(max(p, 0.01), 0.99)
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def convert_s4_multipliers(
    raw_obj: dict[str, Any],
    anchor: dict[str, float],
) -> tuple[dict[str, Any] | None, dict[str, float] | None, list[str], list[str]]:
    reasons: list[str] = []
    flags: list[str] = []
    for k in S4_MULTIPLIER_FIELDS:
        if k not in raw_obj:
            reasons.append(f"missing_{k}")
        elif not isinstance(raw_obj[k], (int, float)) or isinstance(raw_obj[k], bool) or not math.isfinite(raw_obj[k]):
            reasons.append(f"non_numeric_{k}")
    if reasons:
        return None, None, reasons, flags

    raw_mults = {k: float(raw_obj[k]) for k in S4_MULTIPLIER_FIELDS}
    converted: dict[str, Any] = {}
    clipped = False
    for field_name in NUMERIC_FORECAST_FIELDS:
        if field_name == "p_drawdown_10d":
            shift = raw_mults["shift_logodds_drawdown"]
            c_shift = min(max(shift, -2.0), 2.0)
            if c_shift != shift:
                clipped = True
            converted["p_drawdown_10d"] = _sigmoid(_logit(float(anchor["p_drawdown_10d"])) + c_shift)
        else:
            mk = f"m_{field_name}"
            mval = raw_mults[mk]
            cm = min(max(mval, 0.5), 2.0)
            if cm != mval:
                clipped = True
            converted[field_name] = cm * float(anchor[field_name])
    if clipped:
        flags.append("clipped")
    for k in ("top_risk_contributors", "rationale", "evidence_ids"):
        if k in raw_obj:
            converted[k] = raw_obj[k]
    return converted, raw_mults, reasons, flags


def validate_forecast(
    raw_text: str,
    *,
    is_s4: bool = False,
    anchor: dict[str, float] | None = None,
    max_rationale_chars: int = 1200,
) -> ValidationResult:
    """Validate an LLM output string against H.1 / H.1.1 / H.5."""
    flags: list[str] = []
    reasons: list[str] = []

    rc = check_reasoning(raw_text)
    if not rc["ok"]:
        for r in rc["reasons"]:
            if r in ("reasoning_tag", "free_text_reasoning", "reasoning_json_field", "separate_reasoning_field"):
                flags.append(f"reasoning_leak:{r}")

    obj, parse_err = extract_json_object(raw_text)
    if parse_err or obj is None:
        return ValidationResult(valid=False, reasons=[parse_err or "invalid_json"], flags=flags)

    # Support {"final_answer": {...}} wrapper from S2/S4
    if "final_answer" in obj and isinstance(obj["final_answer"], dict):
        obj = obj["final_answer"]

    s4_raw: dict[str, float] | None = None
    if is_s4:
        if anchor is None:
            return ValidationResult(valid=False, reasons=["missing_s4_anchor"], flags=flags)
        converted, s4_raw, s4_reasons, s4_flags = convert_s4_multipliers(obj, anchor)
        flags.extend(s4_flags)
        if s4_reasons or converted is None:
            return ValidationResult(valid=False, reasons=s4_reasons, flags=flags)
        obj = converted
    else:
        anchor_v95 = float(anchor["var_1d_95"]) if anchor and "var_1d_95" in anchor else None
        unit_reasons = _check_unit_confusion(obj, anchor_var_1d_95=anchor_v95)
        if unit_reasons:
            reasons.extend(unit_reasons)

    # Required numeric fields
    for k in REQUIRED_LLM_NUMERIC:
        if k not in obj or obj[k] is None:
            reasons.append(f"missing_{k}")
        elif not isinstance(obj[k], (int, float)) or isinstance(obj[k], bool) or not math.isfinite(float(obj[k])):
            reasons.append(f"non_numeric_{k}")

    if reasons:
        return ValidationResult(valid=False, reasons=list(dict.fromkeys(reasons)), flags=flags)

    # Optional var_1d_975 / var_10d_975 imputation per G.5 / H.1 note 2
    out = dict(obj)
    imputed = False
    for horizon in ("1d", "10d"):
        k975 = f"var_{horizon}_975"
        if k975 not in out or out[k975] is None:
            out[k975] = 0.5 * (float(out[f"var_{horizon}_95"]) + float(out[f"var_{horizon}_99"]))
            imputed = True
        elif not isinstance(out[k975], (int, float)) or isinstance(out[k975], bool) or not math.isfinite(float(out[k975])):
            reasons.append(f"non_numeric_{k975}")
    if imputed:
        flags.append("imputed_var975")

    # Sanity bounds
    for k, (lo, hi, excl_lo) in BOUNDS.items():
        val = float(out[k])
        if (excl_lo and val <= lo) or (not excl_lo and val < lo) or val > hi:
            reasons.append(f"out_of_bounds_{k}")

    if reasons:
        return ValidationResult(valid=False, reasons=list(dict.fromkeys(reasons)), flags=flags)

    # Coherence checks: FLAGGED, never rejected or silently fixed (H.5 / Stage 6)
    coherence_violated = False
    if float(out["var_1d_99"]) < float(out["var_1d_95"]):
        coherence_violated = True
        flags.append("coherence_var_1d_99_lt_95")
    if float(out["var_10d_99"]) < float(out["var_10d_95"]):
        coherence_violated = True
        flags.append("coherence_var_10d_99_lt_95")
    if float(out["es_1d_975"]) < float(out["var_1d_975"]):
        coherence_violated = True
        flags.append("coherence_es_1d_lt_var")
    if float(out["es_10d_975"]) < float(out["var_10d_975"]):
        coherence_violated = True
        flags.append("coherence_es_10d_lt_var")
    if coherence_violated:
        flags.append("coherence_violation")

    # Qualitative fields (H.1 note 3: keep numeric forecast if missing, flag missing)
    if not isinstance(out.get("rationale"), str) or not out["rationale"].strip():
        flags.append("missing_rationale")
        out["rationale"] = ""
    elif len(out["rationale"]) > max_rationale_chars:
        flags.append("rationale_truncated")
        out["rationale"] = out["rationale"][:max_rationale_chars]

    if not isinstance(out.get("top_risk_contributors"), list):
        flags.append("missing_top_risk_contributors")
        out["top_risk_contributors"] = []
    else:
        out["top_risk_contributors"] = [str(x) for x in out["top_risk_contributors"][:3]]

    if not isinstance(out.get("evidence_ids"), list):
        flags.append("missing_evidence_ids")
        out["evidence_ids"] = []
    else:
        out["evidence_ids"] = [str(x) for x in out["evidence_ids"]]

    return ValidationResult(
        valid=True,
        parsed=out,
        reasons=[],
        flags=list(dict.fromkeys(flags)),
        s4_raw_multipliers=s4_raw,
    )
