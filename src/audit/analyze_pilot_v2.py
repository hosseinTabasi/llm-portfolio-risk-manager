"""Comprehensive Dev Pilot Rerun Analyzer checking all development-pilot pass criteria (Spec v2)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

from src.audit.auto_grounding import check_rationale_grounding
from src.llm.prompts_v2 import format_m2_user_prompt
from src.llm.runner_v2 import compute_m1_diagnostics
from src.llm.schemas import CANDIDATES

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "results" / "raw"
STATS = ROOT / "results" / "stats"
PROC = ROOT / "data" / "processed"

SPEC_10_3_KEYS = {
    "run_id", "experiment", "model_key", "model_repo", "model_revision",
    "platform", "gpu_name", "system", "condition", "portfolio", "decision_date",
    "repeat", "temperature", "seed", "prompt_sha256", "input_tokens",
    "output_tokens", "latency_s", "raw_text", "repair_used", "status",
    "weights", "regime", "action", "rationale", "critique", "error",
}


def analyze_pilot_rerun() -> dict:
    models = ["qwen3-8b", "granite-3.3-8b", "phi-4-mini"]
    briefings = {}
    for line in (PROC / "briefings_pilot.jsonl").read_text().splitlines():
        if line.strip():
            b = json.loads(line)
            briefings[(b["portfolio"], b["decision_date"])] = b

    all_recs = []
    for m in models:
        p = RAW / f"pilot_{m}.jsonl"
        if p.exists():
            all_recs.extend(json.loads(l) for l in p.read_text().splitlines() if l.strip())

    # Write unified pilot_calls.jsonl
    (RAW / "pilot_calls.jsonl").write_text("\n".join(json.dumps(r) for r in all_recs) + "\n")

    rows = []
    sec_per_call_by_model = {}
    pass_checks = {}

    for m in models:
        m_recs = [r for r in all_recs if r["model_key"] == m]
        m1_by_key = {(r["portfolio"], r["decision_date"]): r for r in m_recs if r["system"] == "M1"}
        lat_all = [float(r["latency_s"]) for r in m_recs]
        sec_per_call_by_model[m] = float(np.mean(lat_all)) if lat_all else 0.0

        usable_m = sum(1 for r in m_recs if r["status"] in ("valid", "valid_normalized"))
        imputed_m = sum(1 for r in m_recs if r["status"] == "imputed")
        schema_fail_m = sum(
            1 for r in m_recs
            if r.get("first_attempt_error") and "outside [" not in str(r["first_attempt_error"])
        )
        missing_fields_m = sum(
            1 for r in m_recs
            if not SPEC_10_3_KEYS.issubset(r.keys()) or r.get("first_attempt_raw_text") is None
        )
        m2_recs = [r for r in m_recs if r["system"] == "M2"]
        m2_handoff_ok = sum(
            1 for r in m2_recs
            if (r.get("m1_imputed") == (m1_by_key[(r["portfolio"], r["decision_date"])]["status"] == "imputed"))
        )
        cut500_m = sum(1 for r in m_recs if len(str(r.get("rationale") or "")) == 500)

        pass_checks[m] = {
            "n_calls": len(m_recs),
            "usable_pct": round(100.0 * usable_m / max(len(m_recs), 1), 2),
            "imputed_n": imputed_m,
            "parse_schema_fail_pct": round(100.0 * schema_fail_m / max(len(m_recs), 1), 2),
            "missing_log_fields_n": missing_fields_m,
            "m2_handoff_ok_n": f"{m2_handoff_ok}/{len(m2_recs)}",
            "rationale_eq_500_n": cut500_m,
            "pass_usable_ge_95": (100.0 * usable_m / max(len(m_recs), 1)) >= 95.0,
            "pass_schema_le_2": (100.0 * schema_fail_m / max(len(m_recs), 1)) <= 2.0,
            "pass_all_log_fields": missing_fields_m == 0,
            "pass_no_500_cutoff": cut500_m == 0,
        }

        for sys_name in ("M1", "M2"):
            sub = [r for r in m_recs if r["system"] == sys_name]
            n = len(sub)
            usable = sum(1 for r in sub if r["status"] in ("valid", "valid_normalized"))
            strict_ok = sum(1 for r in sub if r.get("raw_sum") is not None and abs(float(r["raw_sum"]) - 1.0) <= 0.02)
            out_08_12 = sum(1 for r in sub if r.get("raw_sum") is None or float(r["raw_sum"]) < 0.8 or float(r["raw_sum"]) > 1.2)
            repairs = sum(1 for r in sub if r.get("repair_used"))
            eff_ns, max_ws = [], []
            near_eq = 0
            rat_lens = []
            revise_n = 0
            keep_n = 0
            zero_contra = 0
            cite2 = 0

            for r in sub:
                w = r.get("weights") or {k: 1.0 / 9.0 for k in CANDIDATES}
                arr = np.array([float(w[k]) for k in CANDIDATES])
                eff_ns.append(float(1.0 / np.sum(arr ** 2)))
                max_ws.append(float(np.max(arr)))
                if all(abs(float(w[k]) - 1.0 / 9.0) <= 0.03 for k in CANDIDATES):
                    near_eq += 1
                rat = str(r.get("rationale") or "")
                crit = str(r.get("critique") or "")
                rat_lens.append(len(rat))
                if sys_name == "M2":
                    if r.get("action") == "revise":
                        revise_n += 1
                    elif r.get("action") == "keep":
                        keep_n += 1

                b = briefings[(r["portfolio"], r["decision_date"])]
                ref_text = b["data_block"]
                if sys_name == "M2":
                    m1r = m1_by_key[(r["portfolio"], r["decision_date"])]
                    w1 = m1r.get("weights") or {k: 1.0 / 9.0 for k in CANDIDATES}
                    e1, v1, x1 = compute_m1_diagnostics(b, w1)
                    ref_text = format_m2_user_prompt(
                        b["data_block"], w1, m1r.get("regime") or "normal",
                        m1r.get("rationale") or "", e1, v1, float(b["b6_var95_bps"]), x1,
                        m1_imputed=(m1r.get("status") == "imputed"),
                    )
                g = check_rationale_grounding(rat + (" " + crit if crit else ""), ref_text)
                if g["zero_contradictions"]:
                    zero_contra += 1
                if g["cites_ge2_figures"]:
                    cite2 += 1

            rows.append({
                "model_key": m,
                "system": sys_name,
                "n": n,
                "usable_pct": round(100.0 * usable / max(n, 1), 2),
                "strict_sum_pct": round(100.0 * strict_ok / max(n, 1), 2),
                "outside_08_12_pct": round(100.0 * out_08_12 / max(n, 1), 2),
                "repair_pct": round(100.0 * repairs / max(n, 1), 2),
                "mean_in_tok": round(float(np.mean([r["input_tokens"] for r in sub])), 1),
                "mean_out_tok": round(float(np.mean([r["output_tokens"] for r in sub])), 1),
                "sec_per_call": round(float(np.mean([r["latency_s"] for r in sub])), 3),
                "mean_eff_n": round(float(np.mean(eff_ns)), 2),
                "mean_max_w": round(float(np.mean(max_ws)), 3),
                "near_eq_003_n": near_eq,
                "max_rat_chars": max(rat_lens) if rat_lens else 0,
                "revise_pct": round(100.0 * revise_n / max(n, 1), 1) if sys_name == "M2" else None,
                "keep_pct": round(100.0 * keep_n / max(n, 1), 1) if sys_name == "M2" else None,
                "grounding_0contra_pct": round(100.0 * zero_contra / max(n, 1), 1),
                "cites_ge2_pct": round(100.0 * cite2 / max(n, 1), 1),
            })

    # Recompute full E1+E2+E4+E6 runtime projection
    # Calls per main model: E1=1360, E2=702 (624+78 probes), E4=432, E6_top1=96 -> 2,590 calls/model
    # Plus Qwen3-4B: 336 calls (estimated at 0.85 * qwen3-8b sec/call)
    main_calls_each = 1360 + 702 + 432 + 96
    raw_s = sum(main_calls_each * sec_per_call_by_model[m] for m in models) + 336 * (0.85 * sec_per_call_by_model["qwen3-8b"])
    raw_t4_hrs = raw_s / 3600.0
    buf_t4_hrs = raw_t4_hrs * 1.4
    kaggle_t4x2_hrs = buf_t4_hrs / 2.0

    df = pd.DataFrame(rows)
    STATS.mkdir(parents=True, exist_ok=True)
    df.to_csv(STATS / "pilot_rerun_metrics_v2.csv", index=False)
    summary = {
        "total_calls": len(all_recs),
        "pass_checks": pass_checks,
        "runtime_projection": {
            "main_calls_per_model": main_calls_each,
            "qwen3_4b_calls": 336,
            "sec_per_call": {k: round(v, 3) for k, v in sec_per_call_by_model.items()},
            "raw_single_t4_hrs": round(raw_t4_hrs, 2),
            "buffered_1_4x_single_t4_hrs": round(buf_t4_hrs, 2),
            "kaggle_t4x2_session_hrs": round(kaggle_t4x2_hrs, 2),
            "passes_under_20h_gate": kaggle_t4x2_hrs < 20.0,
        },
    }
    (STATS / "pilot_rerun_summary_v2.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(df.to_string(index=False))
    print("\n=== PASS CHECKS & RUNTIME PROJECTION ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    analyze_pilot_rerun()
