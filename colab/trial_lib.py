"""Parsing, validation and scoring helpers for colab/trial_throughput.ipynb.

The notebook embeds this file's source verbatim (see tests/test_trial_notebook.py,
which checks that the embedded copy is identical). Standard library only.
Rules follow the master spec: H.1 output schema, H.5 invalid-output handling,
A.6 sign and unit conventions.
"""
from __future__ import annotations

import json
import math

REQUIRED_NUMERIC = [
    "var_1d_95", "var_1d_99", "var_10d_95", "var_10d_99",
    "es_1d_975", "es_10d_975", "vol_10d", "p_drawdown_10d",
]
OPTIONAL_NUMERIC = ["var_1d_975", "var_10d_975"]
LLM_TEXT_FIELDS = ["top_risk_contributors", "rationale", "evidence_ids"]
ALLOWED_FIELDS = set(REQUIRED_NUMERIC + OPTIONAL_NUMERIC + LLM_TEXT_FIELDS)

# H.1 sanity bounds: (exclusive minimum, maximum)
BOUNDS = {
    "var_1d_95": (-0.5, 1.0), "var_1d_99": (-0.5, 1.0), "var_1d_975": (-0.5, 1.0),
    "var_10d_95": (-0.5, 1.5), "var_10d_99": (-0.5, 1.5), "var_10d_975": (-0.5, 1.5),
    "es_1d_975": (0.0, 1.5), "es_10d_975": (0.0, 3.0),
    "vol_10d": (0.0, 3.0),
}
LOSS_FIELDS = [
    "var_1d_95", "var_1d_99", "var_1d_975", "var_10d_95", "var_10d_99", "var_10d_975",
    "es_1d_975", "es_10d_975", "vol_10d",
]


def _strip_fences(text: str) -> str:
    return text.replace("\x60\x60\x60json", "\x60\x60\x60").replace("\x60\x60\x60", "")


def extract_last_json_object(text):
    """Return the last balanced {...} object in text that parses as a JSON dict, else None."""
    if not isinstance(text, str):
        return None
    text = _strip_fences(text)
    candidates = []
    depth = 0
    start = None
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    candidates.append(text[start:i + 1])
                    start = None
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def validate_forecast(obj, b6=None):
    """Validate a parsed forecast object against H.1 and H.5.

    b6: optional dict of the B6 anchor values for the same cell, used by the
    percent-unit check. Returns dict(valid, reasons, flags).
    """
    reasons = []
    flags = []
    if not isinstance(obj, dict):
        return {"valid": False, "reasons": ["no_json_object"], "flags": []}

    extra = sorted(set(obj) - ALLOWED_FIELDS)
    if extra:
        reasons.append("additional_properties:" + ",".join(extra))

    for k in REQUIRED_NUMERIC:
        if k not in obj:
            reasons.append("missing:" + k)
        elif not _is_number(obj[k]):
            reasons.append("not_number:" + k)
    for k in OPTIONAL_NUMERIC:
        if k in obj and obj[k] is not None and not _is_number(obj[k]):
            reasons.append("not_number:" + k)

    # H.5 step 2: percent check before bounds check.
    loss_vals = {k: float(obj[k]) for k in LOSS_FIELDS if k in obj and _is_number(obj[k])}
    if any(v > 1.0 for v in loss_vals.values()):
        scaled = {k: v / 100.0 for k, v in loss_vals.items()}
        plausible = all(BOUNDS[k][0] < v <= BOUNDS[k][1] for k, v in scaled.items())
        if plausible and b6:
            ok = True
            for k, v in scaled.items():
                ref = b6.get(k)
                if _is_number(ref) and ref > 0:
                    if not (ref / 5.0 <= v <= ref * 5.0):
                        ok = False
            if ok:
                reasons.append("percent_units")
        elif plausible and not b6:
            reasons.append("percent_units_suspected")

    # H.5 step 3: schema bounds.
    for k, (lo, hi) in BOUNDS.items():
        if k in obj and _is_number(obj[k]):
            v = float(obj[k])
            if not (v > lo and v <= hi):
                reasons.append("out_of_bounds:" + k)
    if "p_drawdown_10d" in obj and _is_number(obj["p_drawdown_10d"]):
        p = float(obj["p_drawdown_10d"])
        if not (0.0 <= p <= 1.0):
            reasons.append("out_of_bounds:p_drawdown_10d")

    # H.5 step 4: sign check.
    for k in ["es_1d_975", "es_10d_975"]:
        if k in obj and _is_number(obj[k]) and float(obj[k]) < 0:
            reasons.append("sign_error:" + k)
    for k in ["var_1d_95", "var_1d_99", "var_1d_975", "var_10d_95", "var_10d_99", "var_10d_975"]:
        if k in obj and _is_number(obj[k]) and float(obj[k]) <= -0.05:
            reasons.append("sign_error:" + k)
        elif k in obj and _is_number(obj[k]) and -0.05 < float(obj[k]) < 0:
            flags.append("negative_var:" + k)

    # LLM text fields: missing ones keep the numeric forecast (H.1 note 3).
    for k in LLM_TEXT_FIELDS:
        if k not in obj:
            flags.append("missing_text_field:" + k)
    if "rationale" in obj:
        if not isinstance(obj["rationale"], str):
            reasons.append("not_string:rationale")
        elif len(obj["rationale"]) > 1200:
            reasons.append("rationale_too_long")
    if "top_risk_contributors" in obj:
        v = obj["top_risk_contributors"]
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            reasons.append("bad_type:top_risk_contributors")
        elif len(v) > 3:
            reasons.append("too_many:top_risk_contributors")
    if "evidence_ids" in obj:
        v = obj["evidence_ids"]
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            reasons.append("bad_type:evidence_ids")

    # H.5 step 8: coherence flags, never rejections.
    def g(k):
        return float(obj[k]) if k in obj and _is_number(obj[k]) else None
    if g("var_1d_99") is not None and g("var_1d_95") is not None and g("var_1d_99") < g("var_1d_95"):
        flags.append("coherence_violation:var_1d_99<var_1d_95")
    if g("var_10d_99") is not None and g("var_10d_95") is not None and g("var_10d_99") < g("var_10d_95"):
        flags.append("coherence_violation:var_10d_99<var_10d_95")
    for h in ["1d", "10d"]:
        es = g("es_%s_975" % h)
        v975 = g("var_%s_975" % h)
        v95 = g("var_%s_95" % h)
        if es is not None and v975 is not None and es < v975:
            flags.append("coherence_violation:es_%s_975<var_%s_975" % (h, h))
        if es is not None and v95 is not None and es < v95:
            flags.append("coherence_violation:es_%s_975<var_%s_95" % (h, h))

    return {"valid": len(reasons) == 0, "reasons": reasons, "flags": flags}


def score_output(text, b6=None):
    """Parse raw model text and validate it. Returns dict with valid, reasons, flags, parsed."""
    obj = extract_last_json_object(text)
    res = validate_forecast(obj, b6=b6)
    res["parsed"] = obj
    return res


def pinball_loss(realized_return: float, var_loss: float, alpha: float) -> float:
    """Quantile loss for a VaR stored as a positive loss. alpha = tail probability (0.05 or 0.01).

    Uses the return quantile q = -VaR: loss = (alpha - 1{r < q}) * (r - q).
    """
    q = -float(var_loss)
    r = float(realized_return)
    hit = 1.0 if r < q else 0.0
    return (alpha - hit) * (r - q)


def project_gpu_hours(calls_by_kind, seconds_per_call_by_kind, n_model_loads, load_seconds, overhead=1.15):
    """Projected GPU hours. calls_by_kind maps a call kind to a call count."""
    secs = 0.0
    for kind, n in calls_by_kind.items():
        secs += n * seconds_per_call_by_kind[kind]
    secs += n_model_loads * load_seconds
    return secs * overhead / 3600.0
