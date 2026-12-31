"""Strict pre-scoring validation of real LLM output grids and per-model platforms (D-047)."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.models.combiners_b8_b9 import CANDIDATES

ROOT = Path(__file__).resolve().parents[2]
MAIN_MODELS = ("qwen3-8b", "granite-3.3-8b", "phi-4-mini")
DIAGNOSTIC_LISTS = {
    "noise_floor": ROOT / "audit" / "noise_floor_v2" / "expected_cells.json",
    "fomc": ROOT / "audit" / "fomc_v2" / "expected_cells.json",
}


class InputValidationError(ValueError):
    pass


def is_fomc_record(r: dict[str, Any]) -> bool:
    return (
        "fomc" in str(r.get("condition", "")).lower()
        or "fomc" in str(r.get("call_id", "")).lower()
        or r.get("run_id") == "e6-fomc-1"
    )


def cells_from_briefings(rows: list[dict[str, Any]]) -> list[str]:
    cells: set[str] = set()
    for b in rows:
        models = ("qwen3-4b",) if b["condition"] == "qwen3_4b" else MAIN_MODELS
        for m in models:
            for s in b["systems"]:
                key = f"{str(b['experiment']).lower()}|{m}|{s}|{b['condition']}|{b['portfolio']}|{b['decision_date']}"
                if key in cells:
                    raise InputValidationError(f"Duplicate expected cell in briefings: {key}")
                cells.add(key)
    return sorted(cells)


def expected_cells() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for exp in ("e1", "e2", "e4", "e6"):
        p = ROOT / "data" / "processed" / f"briefings_{exp}.jsonl"
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        out[exp] = set(cells_from_briefings(rows))
    for name, p in DIAGNOSTIC_LISTS.items():
        data = json.loads(p.read_text())
        cells = data["cells"]
        if len(cells) != len(set(cells)) or len(cells) != data["count"]:
            raise InputValidationError(f"Invalid expected-cell list: {p}")
        out[name] = set(cells)
    return out


def record_cell(r: dict[str, Any]) -> str:
    return "|".join([
        str(r.get("experiment", "")).lower(), str(r.get("model_key", "")), str(r.get("system", "")),
        str(r.get("condition", "")), str(r.get("portfolio", "")), str(r.get("decision_date", "")),
    ])


def validate_real_inputs(inputs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Require exactly the planned cells and one platform per model across all inputs."""
    expected = expected_cells()
    errors: list[str] = []
    counts: dict[str, int] = {}
    for name, exp in expected.items():
        recs = inputs.get(name, [])
        counts[name] = len(recs)
        cnt = Counter(record_cell(r) for r in recs)
        missing = sorted(exp - set(cnt))
        duplicate = sorted(k for k, n in cnt.items() if n > 1)
        unexpected = sorted(set(cnt) - exp)
        for r in recs:
            k = record_cell(r)
            if k in exp and r.get("call_id") != k:
                unexpected.append(f"{k} (call_id={r.get('call_id')!r})")
        for kind, items in (("missing", missing), ("duplicate", duplicate), ("unexpected", sorted(set(unexpected)))):
            if items:
                errors.append(f"{name}: {len(items)} {kind} cell(s), e.g. {items[:3]}")

        bad_content = []
        for r in recs:
            s, st = r.get("system"), r.get("status")
            if s in ("M1", "M2", "TOP1"):
                ok = st in ("valid", "valid_normalized", "imputed")
                w = r.get("weights")
                if s == "TOP1" and st != "imputed":
                    sel = r.get("selected_model") or (r.get("parsed_json") or {}).get("selected_model")
                    ok = ok and sel in CANDIDATES
                elif st != "imputed" or w is not None:
                    try:
                        vals = [float(w[c]) for c in CANDIDATES]
                        ok = ok and set(w) == set(CANDIDATES) and all(math.isfinite(v) and v >= 0 for v in vals) and sum(vals) > 0
                    except (TypeError, KeyError, ValueError):
                        ok = False
                if not ok:
                    bad_content.append(record_cell(r))
        if bad_content:
            errors.append(f"{name}: {len(bad_content)} cell(s) with invalid status or weights, e.g. {bad_content[:3]}")

    platforms: dict[str, set[str]] = defaultdict(set)
    for name, recs in inputs.items():
        for r in recs:
            p = r.get("platform")
            m = str(r.get("model_key", ""))
            if not isinstance(p, str) or not p.strip():
                errors.append(f"{name}: missing platform for {record_cell(r)}")
                break
            platforms[m].add(p)
    for m, ps in sorted(platforms.items()):
        if len(ps) > 1:
            errors.append(f"model {m} mixes platforms: {sorted(ps)}")
    if errors:
        raise InputValidationError("Invalid scoring inputs: " + "; ".join(errors))
    return {"validated": True, "counts": counts, "platform_by_model": {m: next(iter(ps)) for m, ps in sorted(platforms.items())}}
