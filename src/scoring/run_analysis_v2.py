"""Protocol-v2 full analysis driver (branch scoring-v2).

Implements PROTOCOL_v2.md analyses E1-E6, placebos/oracles, F1/F2/F3, MCS, sensitivity verified
rule, P5 Coinbase-aligned check, D-044/D-045 temp-0 reorder noise floor, tables T1-T9,
figures F1-F6 and the 60-item blinded audit sheets.

ANALYSIS LOCK: any evaluation window touching pre-cutoff or post-cutoff dates is refused unless
--unlock-test-scoring is given AND env SCORING_UNLOCK_TEST=protocol-v2-frozen-analysis-unlocked.
Outputs must be written outside the repository.

Input flags (--e1, --e2, --e4, --e6, --noise-floor, --fomc) accept a single JSONL file, multiple files,
directories, comma-separated paths, or glob patterns (matching Kaggle's per-model outputs).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.models.combiners_b8_b9 import (
    CANDIDATES, DEV_END, DEV_START, POST_END, POST_START, PRE_END, PRE_START, build_weekly_decision_dates,
)
from src.scoring.build_blinded_audit_v2 import build_blinded_sheets
from src.scoring.combine_v2 import (
    build_b9_smooth_forecasts, build_zero_cost_benchmarks, combine_candidate_rows, expand_weekly_weights_to_daily,
)
from src.scoring.crypto_p5_v2 import build_coinbase_p5_targets
from src.scoring.evaluate_v2 import (
    REACTIVE_MODELS, bh_fdr_adjust, compute_bss_with_mbb_ci, compute_mcs, compute_weight_dynamics,
    evaluate_e4_stability_stress, evaluate_e5_overlays, evaluate_e5_regime_did, evaluate_f1_vs_b6,
    evaluate_f2_iut, holm_adjust, mbb_ci, score_e2_probes, score_e3_grounding, score_forecast_table,
)
from src.scoring.figures_v2 import (
    plot_f1_architecture, plot_f2_forest_vs_b6, plot_f3_leakage_bars, plot_f4_evolution_and_reliability,
    plot_f5_stress_responses, plot_f6_regimes_and_overlays,
)
from src.scoring.fomc_v2 import score_fomc
from src.scoring.validate_inputs_v2 import InputValidationError, is_fomc_record, validate_real_inputs
from src.scoring.metrics import diebold_mariano, pinball_loss
from src.scoring.protocol_extras_v2 import (
    AnalysisLockError, assert_records_within_dev, assert_scoring_allowed, baseline_panel, diff,
    did_with_ci, load_jsonl_inputs, m2_revision_stats, noise_floor_diagnostic, normalized_cell_losses,
    paired_mean_ci, pooled_diff_vs_b6, pooled_llm_panel, probe_threshold_label, sensitivity_verified,
    top1_to_weights, vol_metrics,
)

MAIN_MODELS = ["qwen3-8b", "granite-3.3-8b", "phi-4-mini"]
E2_PORTS = ["P2", "P4", "P5", "P6"]
REPO_ROOT = Path(__file__).resolve().parents[2]
PathSpec = Path | str | Sequence[Path | str] | None


def run_full_analysis(
    *,
    e1_path: PathSpec,
    e2_path: PathSpec = None,
    e4_path: PathSpec = None,
    e6_path: PathSpec = None,
    briefings_dir: Path,
    baselines_path: Path,
    targets_path: Path,
    port_rets_path: Path,
    out_dir: Path,
    prices_path: Path | None = None,
    coinbase_p5_cache: Path | None = None,
    skip_coinbase_fetch: bool = False,
    eval_start: str = POST_START,
    eval_end: str = POST_END,
    pre_start: str = PRE_START,
    pre_end: str = PRE_END,
    n_perm: int = 500,
    n_boot: int = 5000,
    mock_dev: bool = False,
    unlocked: bool = False,
    fomc_decision: str = "not_recorded",
    noise_floor_path: PathSpec = None,
    fomc_path: PathSpec = None,
) -> dict[str, Any]:
    lock = assert_scoring_allowed([(eval_start, eval_end), (pre_start, pre_end)], Path(out_dir), unlocked=unlocked)
    if mock_dev and lock["touches_test_window"]:
        raise AnalysisLockError("--mock-dev requires all windows within the dev window")

    out_dir = Path(out_dir)
    tables_dir, figs_dir, fc_dir = out_dir / "tables", out_dir / "figures", out_dir / "forecasts"
    for dd in (tables_dir, figs_dir, fc_dir):
        dd.mkdir(parents=True, exist_ok=True)

    e1_recs, e2_recs, e4_recs, e6_recs = (load_jsonl_inputs(p) for p in (e1_path, e2_path, e4_path, e6_path))
    nf_recs = load_jsonl_inputs(noise_floor_path) if noise_floor_path is not None else []
    fomc_recs = load_jsonl_inputs(fomc_path) if fomc_path is not None else []
    if fomc_path is not None and not fomc_recs:
        raise InputValidationError(f"--fomc was supplied but no records were loaded: {fomc_path}")
    if fomc_recs and fomc_decision == "skip":
        raise InputValidationError("--fomc was supplied together with --fomc-decision skip")
    input_validation = {"validated": False, "reason": "mock/dev run"}
    if not mock_dev:
        if (eval_start, eval_end, pre_start, pre_end) != (POST_START, POST_END, PRE_START, PRE_END):
            raise InputValidationError("Real scoring requires the frozen protocol evaluation windows")
        if fomc_decision != "run":
            raise InputValidationError("Real scoring requires --fomc-decision run (D-046 records the decision to run FOMC)")
        # Validate before any scoring; unexpected FOMC records in another input are rejected here.
        input_validation = validate_real_inputs({
            "e1": e1_recs, "e2": e2_recs, "e4": e4_recs, "e6": e6_recs,
            "noise_floor": nf_recs, "fomc": fomc_recs,
        })
    if mock_dev:
        for lab, rr in (("e1", e1_recs), ("e2", e2_recs), ("e4", e4_recs), ("e6", e6_recs),
                        ("noise_floor", nf_recs), ("fomc", fomc_recs)):
            assert_records_within_dev(rr, lab)
    # FOMC is exploratory and only enters through --fomc; never route stray records into other checks.
    stray_fomc = sum(is_fomc_record(r) for rr in (e1_recs, e2_recs, e4_recs, e6_recs, nf_recs) for r in rr)
    e1_recs, e2_recs, e4_recs, e6_recs, nf_recs = (
        [r for r in rr if not is_fomc_record(r)] for rr in (e1_recs, e2_recs, e4_recs, e6_recs, nf_recs)
    )

    # ---- data (dev always loaded for scales; eval/pre windows restricted) ----
    max_needed = max(eval_end, pre_end, DEV_END)
    bl_all = pd.read_parquet(baselines_path)
    bl_all["forecast_date"] = bl_all["forecast_date"].astype(str)
    bl_all = bl_all[bl_all["forecast_date"] <= max_needed]
    tgt_all = pd.read_parquet(targets_path).reset_index()
    tgt_all["forecast_date"] = pd.to_datetime(tgt_all["date"]).dt.strftime("%Y-%m-%d")
    tgt_all = tgt_all[tgt_all["forecast_date"] <= max_needed]
    port_rets = pd.read_parquet(port_rets_path)
    port_rets = port_rets[pd.to_datetime(port_rets.index) <= pd.Timestamp(max_needed)]

    in_dev = lambda df: df[(df["forecast_date"] >= DEV_START) & (df["forecast_date"] <= DEV_END)]
    b6_dev = in_dev(bl_all[bl_all["model"] == "B6"]).merge(
        in_dev(tgt_all)[["forecast_date", "portfolio", "loss_1d"]], on=["forecast_date", "portfolio"])
    b6_dev["ql95"] = pinball_loss(b6_dev["loss_1d"].to_numpy(float), b6_dev["var_1d_95"].to_numpy(float), 0.95)
    scales = b6_dev.groupby("portfolio")["ql95"].mean().to_dict()

    def win(df: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
        return df[(df["forecast_date"] >= a) & (df["forecast_date"] <= b)].copy()

    bl_eval, tgt_eval = win(bl_all, eval_start, eval_end), win(tgt_all, eval_start, eval_end)
    bl_pre, tgt_pre = win(bl_all, pre_start, pre_end), win(tgt_all, pre_start, pre_end)
    eval_dates = sorted(bl_eval["forecast_date"].unique().tolist())
    pre_dates = sorted(bl_pre["forecast_date"].unique().tolist())
    all_dates_upto = sorted(bl_all["forecast_date"].unique().tolist())
    all_decs_upto = build_weekly_decision_dates(all_dates_upto)
    eval_decs = build_weekly_decision_dates(eval_dates)

    briefings_map: dict[tuple[str, str], dict[str, Any]] = {}
    briefings_cond: dict[tuple[str, str, str], dict[str, Any]] = {}
    for bname in ("briefings_e1.jsonl", "briefings_pilot.jsonl", "briefings_e4.jsonl", "briefings_e2.jsonl"):
        bp = Path(briefings_dir) / bname
        if bp.exists():
            for r in load_jsonl_inputs(bp):
                if mock_dev and str(r["decision_date"]) > DEV_END:
                    continue
                briefings_cond[(r["portfolio"], str(r["decision_date"]), r.get("condition", ""))] = r
                briefings_map.setdefault((r["portfolio"], str(r["decision_date"])), r)

    # ======================= B9 / B9_smooth (warmed continuously from 2019-06-03 like frozen B9) =======================
    b9s_fc_all, b9s_wh_all = build_b9_smooth_forecasts(bl_all, tgt_all, all_decs_upto, scales, eta=1.0, gamma=0.02)
    _, b9_wh_all = build_b9_smooth_forecasts(bl_all, tgt_all, all_decs_upto, scales, eta=5.0, gamma=0.0, model_label="B9_hist")
    b9s_fc = win(b9s_fc_all, eval_start, eval_end)
    eval_dec_set = set(eval_decs)
    b9_recs = [r for p in b9_wh_all for r in b9_wh_all[p] if eval_start <= str(r["decision_date"]) <= eval_end]
    b9s_recs = [r for p in b9s_wh_all for r in b9s_wh_all[p] if eval_start <= str(r["decision_date"]) <= eval_end]
    b9_ref = {(r["portfolio"], str(r["decision_date"])): r["weights"] for r in b9_recs}

    # B8 one-hot weights inferred from frozen B8 forecasts (matches exactly one candidate VaR95)
    b8_ref: dict[tuple[str, str], dict[str, float]] = {}
    cand_eval = bl_eval[bl_eval["model"].isin(CANDIDATES)]
    piv = cand_eval.pivot_table(index=["portfolio", "forecast_date"], columns="model", values="var_1d_95")[CANDIDATES]
    b8_rows = bl_eval[bl_eval["model"] == "B8"].set_index(["portfolio", "forecast_date"])["var_1d_95"]
    for k, v in b8_rows.items():
        if k in piv.index and k[1] in eval_dec_set:
            j = int(np.argmin(np.abs(piv.loc[k].to_numpy(float) - float(v))))
            b8_ref[(k[0], k[1])] = {c: (1.0 if i == j else 0.0) for i, c in enumerate(CANDIDATES)}

    base_cells = {m: normalized_cell_losses(bl_eval[bl_eval["model"] == m], tgt_eval, scales)
                  for m in ["B6", "B8", "B9", "B4b", "B5", "B6_7"]}
    base_cells["B9_smooth"] = normalized_cell_losses(b9s_fc, tgt_eval, scales)
    base_panels = {m: baseline_panel(c) for m, c in base_cells.items()}
    b6_panel = base_panels["B6"]
    b6_e2_panel = baseline_panel(base_cells["B6"], E2_PORTS)

    llm_fc: dict[str, pd.DataFrame] = {}
    llm_cells: dict[str, pd.DataFrame] = {}
    vo_cells: dict[str, pd.DataFrame] = {}
    se_cells: dict[str, pd.DataFrame] = {}
    se_vo_cells: dict[str, pd.DataFrame] = {}
    imputed_pct: dict[str, float] = {}
    recs_by: dict[str, list[dict[str, Any]]] = {}
    parts = []
    for m in MAIN_MODELS:
        for s in ("M1", "M2"):
            sub = [r for r in e1_recs if r.get("model_key") == m and r.get("system") == s
                   and r.get("condition", "post_named") in ("post_named", "dev_named", "mock_post_named")]
            if not sub:
                continue
            lab = f"{m}_{s}"
            recs_by[lab] = sub
            dm, meta = expand_weekly_weights_to_daily(sub, eval_dates, return_meta=True)
            fc = combine_candidate_rows(bl_eval, dm, model_label=lab, meta_by_port_date=meta)
            llm_fc[lab] = fc
            llm_cells[lab] = normalized_cell_losses(fc, tgt_eval, scales)
            fc2 = fc.copy(); fc2["model_key"] = m; fc2["system"] = s
            parts.append(fc2)
            dm_vo = expand_weekly_weights_to_daily(sub, eval_dates, valid_only=True)
            vo_cells[lab] = normalized_cell_losses(combine_candidate_rows(bl_eval, dm_vo, model_label=lab), tgt_eval, scales)
            dm_se_vo = expand_weekly_weights_to_daily(sub, eval_dates, valid_only=True, sensitivity_band=(0.8, 1.2))
            se_vo_cells[lab] = normalized_cell_losses(combine_candidate_rows(bl_eval, dm_se_vo, model_label=lab), tgt_eval, scales)
            dm_s = expand_weekly_weights_to_daily(sub, eval_dates, sensitivity_band=(0.8, 1.2))
            se_cells[lab] = normalized_cell_losses(combine_candidate_rows(bl_eval, dm_s, model_label=lab), tgt_eval, scales)
            imputed_pct[lab] = round(100.0 * sum(r.get("status") == "imputed" for r in sub) / len(sub), 2)
    if parts:
        pd.concat(parts, ignore_index=True).to_parquet(fc_dir / "e1_daily_forecasts.parquet", index=False)

    pooled_cells, pooled_vo_diff, pooled_se, pooled_panels = {}, {}, {}, {}
    pooled_se_vo_diff = {}
    for s in ("M1", "M2"):
        ks = [f"{m}_{s}" for m in MAIN_MODELS if f"{m}_{s}" in llm_cells]
        if ks:
            pooled_cells[s] = pd.concat([llm_cells[k] for k in ks], ignore_index=True)
            pooled_panels[s] = pooled_llm_panel({k: llm_cells[k] for k in ks})
            # Cell-matched valid-only differential vs B6 (never mixes different portfolio subsets)
            pooled_vo_diff[s] = pooled_diff_vs_b6({k: vo_cells[k] for k in ks}, base_cells["B6"])
            pooled_se[s] = pooled_llm_panel({k: se_cells[k] for k in ks})
            pooled_se_vo_diff[s] = pooled_diff_vs_b6({k: se_vo_cells[k] for k in ks}, base_cells["B6"])
            imputed_pct[f"Pooled_{s}"] = round(float(np.mean([imputed_pct[k] for k in ks])), 2)

    # ======================= placebos & oracles =======================
    zc_recs = [r for _, rr in recs_by.items() for r in rr]
    zc = build_zero_cost_benchmarks(bl_eval, tgt_eval, zc_recs, eval_dates, dev_b6_mean_ql95_by_port=scales, n_perm=n_perm) if zc_recs else None
    zc_panels, zc_fc = {}, {}
    if zc:
        for b in ("P_SHUF", "P_DIR", "ORACLE_WK", "ORACLE_STATIC"):
            zc_fc[b] = zc[b]
            zc_panels[b] = baseline_panel(normalized_cell_losses(zc[b], tgt_eval, scales))

    # ======================= F1 / F2 helpers =======================
    def f1_pair(p1: pd.Series, p2: pd.Series, dv1: pd.Series | None, dv2: pd.Series | None) -> dict[str, dict[str, Any]]:
        ds = {"M1": diff(p1, b6_panel), "M2": diff(p2, b6_panel)}
        dvs = {
            "M1": dv1.to_numpy(dtype=float) if dv1 is not None else None,
            "M2": dv2.to_numpy(dtype=float) if dv2 is not None else None,
        }
        raw_p = [diebold_mariano(ds[s], lag=14, h_step=1)[2] for s in ("M1", "M2")]
        adj = holm_adjust(raw_p)
        return {
            s: evaluate_f1_vs_b6(ds[s], d_valid_only=dvs[s], holm_p_override=ap, n_boot=n_boot)
            for s, ap in zip(("M1", "M2"), adj)
        }

    primary_f1 = f1_pair(pooled_panels["M1"], pooled_panels["M2"], pooled_vo_diff["M1"], pooled_vo_diff["M2"]) if pooled_panels else {}
    primary_f2 = evaluate_f2_iut(pooled_panels["M2"], pooled_panels["M1"], base_panels["B8"], base_panels["B9"], n_boot=n_boot) if pooled_panels else {}
    sens_f1 = f1_pair(pooled_se["M1"], pooled_se["M2"], pooled_se_vo_diff["M1"], pooled_se_vo_diff["M2"]) if pooled_se else {}
    sens_f2 = evaluate_f2_iut(pooled_se["M2"], pooled_se["M1"], base_panels["B8"], base_panels["B9"], n_boot=n_boot) if pooled_se else {}
    sens_flags = sensitivity_verified(primary_f1, sens_f1, primary_f2["p_iut"] <= 0.05, sens_f2["p_iut"] <= 0.05) if primary_f1 else {}

    f3: list[dict[str, Any]] = []  # secondary family

    def add_f3(name: str, family_detail: str, est: Any, p: Any, extra: dict[str, Any] | None = None) -> None:
        f3.append({"test": name, "detail": family_detail, "estimate": est, "p_value": p, **(extra or {})})

    # ======================= T1 =======================
    pd.DataFrame([
        {"component": "Portfolios", "detail": "P1-P8"},
        {"component": "Windows", "detail": f"Dev={DEV_START}..{DEV_END}; Pre(E2)={pre_start}..{pre_end}; Eval={eval_start}..{eval_end} ({len(eval_dates)}d)"},
        {"component": "Candidates (K=9)", "detail": ", ".join(CANDIDATES)},
        {"component": "Comparators", "detail": "B6, B6_7, B8, B9 (5.0,0.0), B9_smooth (1.0,0.02), P_SHUF, P_DIR, ORACLE_WK, ORACLE_STATIC"},
        {"component": "LLMs", "detail": "qwen3-8b, granite-3.3-8b, phi-4-mini, qwen3-4b (E6)"},
        {"component": "Run mode", "detail": "MOCK/DEV" if mock_dev else ("TEST (unlocked)" if lock["unlocked"] else "TEST")},
    ]).to_csv(tables_dir / "T1_design_summary.csv", index=False)

    # ======================= T2 baselines =======================
    t2 = []
    for m in [*CANDIDATES, "B6", "B6_7", "B8", "B9"]:
        t2.append({"model": m, **score_forecast_table(bl_eval[bl_eval["model"] == m], tgt_eval)})
    t2.append({"model": "B9_smooth", **score_forecast_table(b9s_fc, tgt_eval)})
    pd.DataFrame(t2).to_csv(tables_dir / "T2_baseline_validation.csv", index=False)

    # ======================= T3 main accuracy =======================
    t3 = []
    rows_src: list[tuple[str, pd.Series, pd.DataFrame | None, pd.Series | None]] = []
    for s in ("M1", "M2"):
        if s in pooled_panels:
            rows_src.append((f"Pooled_{s}", pooled_panels[s], None, pooled_vo_diff[s]))
    for m in MAIN_MODELS:
        for s in ("M1", "M2"):
            lab = f"{m}_{s}"
            if lab in llm_cells:
                vo_d = pooled_diff_vs_b6({lab: vo_cells[lab]}, base_cells["B6"])
                rows_src.append((lab, baseline_panel(llm_cells[lab]), llm_fc[lab], vo_d))
    for m in ("B6", "B8", "B9"):
        rows_src.append((m, base_panels[m], bl_eval[bl_eval["model"] == m], None))
    rows_src.append(("B9_smooth", base_panels["B9_smooth"], b9s_fc, None))
    for b in ("P_SHUF", "P_DIR", "ORACLE_WK", "ORACLE_STATIC"):
        if b in zc_panels:
            rows_src.append((b, zc_panels[b], zc_fc[b], None))

    def _avg_fc(frames: list[pd.DataFrame]) -> pd.DataFrame:
        """Pooled LLM forecast = equal-weight average of the per-model combined forecasts per (portfolio, date)."""
        c = pd.concat(frames, ignore_index=True)
        num = [x for x in c.columns if x.startswith(("var_", "es_", "vol_", "p_drawdown"))]
        g = c.groupby(["portfolio", "forecast_date"], as_index=False)[num].mean()
        g["model"] = "pooled"
        return g

    pooled_fc = {s: _avg_fc([llm_fc[f"{m}_{s}"] for m in MAIN_MODELS if f"{m}_{s}" in llm_fc]) for s in ("M1", "M2")
                 if any(f"{m}_{s}" in llm_fc for m in MAIN_MODELS)}
    for name, pan, fc, vo_diff in rows_src:
        d = diff(pan, b6_panel)
        if name == "B6":
            pct, lo, hi, vo_pct = 0.0, 0.0, 0.0, None
        else:
            _, lo_, hi_ = mbb_ci(d, 15, n_boot)
            pct, lo, hi = 100 * float(np.mean(d)), 100 * lo_, 100 * hi_
            vo_pct = round(100 * float(vo_diff.mean()), 4) if vo_diff is not None and len(vo_diff) else None
        if fc is None:
            fc = pooled_fc[name.split("_")[1]]
        sc = score_forecast_table(fc, tgt_eval)
        # Repetition 0 is only an illustration; label it distinctly from the Monte Carlo mean.
        table_name = f"{name}_single_draw_rep0" if name in ("P_SHUF", "P_DIR") else name
        t3.append({
            "method": table_name,
            "ql_1d_95_norm": round(float(pan.mean()), 5),
            "ql_1d_95_bps": sc.get("ql_1d_95_bps"),
            "ql_1d_99_bps": sc.get("ql_1d_99_bps"),
            "diff_vs_b6_pct": round(pct, 4),
            "ci_low": round(lo, 4),
            "ci_high": round(hi, 4),
            "valid_only_diff_vs_b6_pct": vo_pct,
            "fz0_1d_975": sc.get("fz0_1d_975"),
            "ql_10d_95_bps": sc.get("ql_10d_95_bps"),
            "ql_10d_99_bps": sc.get("ql_10d_99_bps"),
            "fz0_10d_975": sc.get("fz0_10d_975"),
            "qlike_10d": sc.get("qlike_10d"),
            "vol_mse_10d": sc.get("vol_mse_10d"),
            "exc_95_pct": sc.get("exc_1d_95_pct"),
            "kupiec_p": sc.get("kupiec_p"),
            "imputed_pct": imputed_pct.get(name, 0.0),
        })
    if zc:
        for b in ("P_SHUF", "P_DIR"):
            t3.append({
                "method": f"{b}_MC{n_perm}_mean",
                "ql_1d_95_norm": zc["mc_summary"][f"{b}_norm_mean"],
                "diff_vs_b6_pct": round(100 * (zc["mc_summary"][f"{b}_norm_mean"] - float(b6_panel.mean())), 4),
                "ci_low": round(100 * (zc["mc_summary"][f"{b}_norm_ci95"][0] - float(b6_panel.mean())), 4),
                "ci_high": round(100 * (zc["mc_summary"][f"{b}_norm_ci95"][1] - float(b6_panel.mean())), 4),
            })
    t3_df = pd.DataFrame(t3)
    t3_df.to_csv(tables_dir / "T3_main_accuracy.csv", index=False)

    # ======================= T4 tests =======================
    mcs_cols = {f"Pooled_{s}": pooled_panels[s] for s in ("M1", "M2") if s in pooled_panels}
    mcs_cols.update({m: base_panels[m] for m in ("B6", "B8", "B9", "B9_smooth")})
    mcs_cols.update({k: baseline_panel(v) for k, v in llm_cells.items()})
    mcs_res = compute_mcs(pd.concat(mcs_cols, axis=1).dropna(), block_len=15, n_boot=min(n_boot, 1000))
    t4 = []
    for s in ("M1", "M2"):
        if s in primary_f1:
            r = primary_f1[s]
            t4.append({
                "comparison": f"Pooled_{s}_vs_B6", "family": "F1_Holm_m2", "mean_diff_pct": r["pct_diff_vs_b6"],
                "se_nw_pct": r["se_hac_pct"], "dm_t": r["dm_stat"], "raw_p": r["p_two_sided"], "adj_p": r["p_holm"],
                "ci95_low_pct": r["ci95_mbb_pct"][0], "ci95_high_pct": r["ci95_mbb_pct"][1],
                "ci90_low_pct": r["ci90_hac_pct"][0], "ci90_high_pct": r["ci90_hac_pct"][1],
                "tost_p": max(r["p_tost_imputed"], r["p_tost_valid_only"]), "tost_pass": r["tost_equivalent"],
                "verdict": r["verdict"], "mcs_90": mcs_res.get(f"Pooled_{s}", {}).get("in_mcs_90"),
                "mcs_75": mcs_res.get(f"Pooled_{s}", {}).get("in_mcs_75"),
            })
    if primary_f2:
        for comp, c in primary_f2["components"].items():
            t4.append({
                "comparison": f"Pooled_M2_vs_{comp}", "family": "F2_component", "mean_diff_pct": c["d_bar_pct"],
                "dm_t": c["dm_stat"], "raw_p": c["p_two_sided"], "ci95_low_pct": c["ci95_pct"][0],
                "ci95_high_pct": c["ci95_pct"][1], "p_one_sided": c["p_one_sided"],
            })
        t4.append({
            "comparison": "Pooled_M2_vs_{M1,B8,B9}_IUT", "family": "F2_IUT_m1", "raw_p": primary_f2["p_iut"],
            "adj_p": primary_f2["p_iut"],
            "verdict": "reject_H0_M2_dominates" if primary_f2["p_iut"] <= 0.05 else "not_rejected",
            "mcs_90": mcs_res.get("Pooled_M2", {}).get("in_mcs_90"),
            "mcs_75": mcs_res.get("Pooled_M2", {}).get("in_mcs_75"),
        })
    for k, v in mcs_res.items():
        t4.append({"comparison": f"MCS_{k}", "family": "MCS", "mcs_p": v["mcs_p"], "mcs_90": v["in_mcs_90"], "mcs_75": v["in_mcs_75"]})

    # per-LLM secondary tests (F3)
    per_llm_rows = []
    for m in MAIN_MODELS:
        for s in ("M1", "M2"):
            lab = f"{m}_{s}"
            if lab not in llm_cells:
                continue
            pan = baseline_panel(llm_cells[lab])
            d = diff(pan, b6_panel)
            vo_d = pooled_diff_vs_b6({lab: vo_cells[lab]}, base_cells["B6"]).to_numpy(dtype=float)
            r = evaluate_f1_vs_b6(d, d_valid_only=vo_d, n_boot=n_boot)
            per_llm_rows.append({
                "comparison": f"{lab}_vs_B6", "family": "F3_per_LLM", "mean_diff_pct": r["pct_diff_vs_b6"],
                "se_nw_pct": r["se_hac_pct"], "dm_t": r["dm_stat"], "raw_p": r["p_two_sided"],
                "ci95_low_pct": r["ci95_mbb_pct"][0], "ci95_high_pct": r["ci95_mbb_pct"][1],
                "tost_p": max(r["p_tost_imputed"], r["p_tost_valid_only"]), "tost_pass": r["tost_equivalent"],
                "verdict": r["verdict"],
            })
            add_f3(f"{lab}_vs_B6", "per-LLM RQ1", r["pct_diff_vs_b6"], r["p_two_sided"])
        k1, k2 = f"{m}_M1", f"{m}_M2"
        if k1 in llm_cells and k2 in llm_cells:
            iut = evaluate_f2_iut(baseline_panel(llm_cells[k2]), baseline_panel(llm_cells[k1]), base_panels["B8"], base_panels["B9"], n_boot=n_boot)
            for comp, c in iut["components"].items():
                per_llm_rows.append({
                    "comparison": f"{k2}_vs_{comp}", "family": "F3_per_LLM", "mean_diff_pct": c["d_bar_pct"],
                    "dm_t": c["dm_stat"], "raw_p": c["p_two_sided"], "p_one_sided": c["p_one_sided"],
                    "ci95_low_pct": c["ci95_pct"][0], "ci95_high_pct": c["ci95_pct"][1],
                })
                add_f3(f"{k2}_vs_{comp}", "per-LLM RQ2 component (two-sided)", c["d_bar_pct"], c["p_two_sided"])
            per_llm_rows.append({
                "comparison": f"{k2}_vs_{{M1,B8,B9}}_IUT", "family": "F3_per_LLM", "raw_p": iut["p_iut"],
                "verdict": "reject" if iut["p_iut"] <= 0.05 else "not_rejected",
            })

    # ======================= T5 E2 =======================
    b6_pre_cells = normalized_cell_losses(bl_pre[bl_pre["model"] == "B6"], tgt_pre, scales) if len(bl_pre) else pd.DataFrame(columns=["forecast_date", "portfolio", "norm"])

    def e2_adv(recs: list[dict[str, Any]], bl_w: pd.DataFrame, tgt_w: pd.DataFrame, dates_w: list[str], b6_cells: pd.DataFrame) -> pd.Series:
        if not recs or len(bl_w) == 0:
            return pd.Series(dtype=float)
        dm = expand_weekly_weights_to_daily(recs, dates_w)
        cells = normalized_cell_losses(combine_candidate_rows(bl_w, dm, model_label="e2"), tgt_w, scales)
        a = baseline_panel(cells, E2_PORTS)
        b = baseline_panel(b6_cells, E2_PORTS)
        cm = a.index.intersection(b.index)
        return (b.loc[cm] - a.loc[cm])

    t5 = []
    pooled_adv: dict[str, list[pd.Series]] = {k: [] for k in ("pn", "pa", "qn", "qa")}
    post_e2_dates = sorted({str(r["decision_date"]) for r in e2_recs if r.get("condition") == "post_anon"})
    for m in MAIN_MODELS:
        probes = [r for r in e2_recs if r.get("model_key") == m and r.get("system") in ("MEM_PROBE", "ID_PROBE")]
        pr = _score_probes(probes)
        for s in ("M1", "M2"):
            sel = lambda rr, cond: [r for r in rr if r.get("model_key") == m and r.get("system") == s and r.get("condition") == cond]
            pn, pa, qa = sel(e2_recs, "pre_named"), sel(e2_recs, "pre_anon"), sel(e2_recs, "post_anon")
            qn = [r for r in e1_recs if r.get("model_key") == m and r.get("system") == s and r.get("portfolio") in E2_PORTS
                  and (not post_e2_dates or str(r["decision_date"]) in post_e2_dates)]
            if not (pn or pa or qa):
                continue
            A = {
                "pn": e2_adv(pn, bl_pre, tgt_pre, pre_dates, b6_pre_cells),
                "pa": e2_adv(pa, bl_pre, tgt_pre, pre_dates, b6_pre_cells),
                "qn": e2_adv(qn, bl_eval, tgt_eval, eval_dates, base_cells["B6"]),
                "qa": e2_adv(qa, bl_eval, tgt_eval, eval_dates, base_cells["B6"]),
            }
            for k in A:
                pooled_adv[k].append(A[k])
            row = _did_rows(A, n_boot)
            t5.append({"model": m, "system": s, **row, **pr})
            add_f3(f"E2_DiD_time_{m}_{s}", "E2", row["DiD_time"], row["DiD_time_p"])
    if pooled_adv["pn"]:
        Ap = {k: pd.concat(v, axis=1).mean(axis=1) for k, v in pooled_adv.items()}
        row = _did_rows(Ap, n_boot)
        allpr = _score_probes([r for r in e2_recs if r.get("system") in ("MEM_PROBE", "ID_PROBE")])
        t5.insert(0, {"model": "Pooled", "system": "M1+M2", **row, **allpr})
        add_f3("E2_DiD_time_pooled_RQ3", "RQ3 primary (F3)", row["DiD_time"], row["DiD_time_p"])
    # Preserve the spec's mem_* columns and add explicitly named self-reported recall columns.
    for row in t5:
        row["self_reported_recall_pre_pct"] = row.get("mem_pre_pct")
        row["self_reported_recall_post_pct"] = row.get("mem_post_pct")
        row["memorization_probe_definition"] = (
            "self-reported recall: model answered known=true with a non-empty event; "
            "correctness of the named event is not verified"
        )
    t5_df = pd.DataFrame(t5)
    t5_df.to_csv(tables_dir / "T5_leakage_did.csv", index=False)

    # ======================= T6 E3 =======================
    t6 = []
    for m in MAIN_MODELS:
        for s in ("M1", "M2"):
            lab = f"{m}_{s}"
            if lab not in llm_fc:
                continue
            sub = recs_by[lab]
            bss = compute_bss_with_mbb_ci(llm_fc[lab], tgt_eval, n_boot=n_boot)
            dyn = compute_weight_dynamics(sub, ref_weights_by_key=b9_ref)
            dyn8 = compute_weight_dynamics(sub, ref_weights_by_key=b8_ref)
            m1_ctx = recs_by.get(f"{m}_M1", []) if s == "M2" else None
            grd = score_e3_grounding(sub, briefings_map, m1_records=m1_ctx)
            sc = score_forecast_table(llm_fc[lab], tgt_eval)
            rev = m2_revision_stats(recs_by.get(f"{m}_M1", []), sub) if s == "M2" else {}
            t6.append({
                "method": lab, "brier_dd10d": bss["brier"], "bss_dd10d": bss["bss"],
                "bss_ci_low": bss["bss_ci_lo"], "bss_ci_high": bss["bss_ci_hi"], "bss_p_boot": bss["bss_p_boot"],
                "ece_dd10d": bss["ece"], "kupiec_p": sc.get("kupiec_p"),
                "christoffersen_p": sc.get("christoffersen_p"), "acerbi_z2": sc.get("acerbi_z2"),
                "mean_effective_n": dyn.get("mean_effective_n"), "mean_entropy": dyn.get("mean_entropy"),
                "mean_max_weight": dyn.get("mean_max_weight"), "mean_l1_turnover": dyn.get("mean_l1_turnover"),
                "spearman_vs_b9": dyn.get("spearman_vs_ref"), "spearman_vs_b8": dyn8.get("spearman_vs_ref"),
                "m2_revise_rate_pct": rev.get("m2_revise_rate_pct"), "m2_revise_nochange_n": rev.get("m2_revise_nochange_n"),
                "m2_revise_nochange_pct_of_revisions": rev.get("m2_revise_nochange_pct_of_revisions"),
                "m2_mean_l1_vs_m1": rev.get("m2_mean_l1_vs_m1"),
                "strict_sum_compliance_pct": dyn.get("strict_sum_compliance_pct"),
                "raw_sum_outside_08_12_pct": dyn.get("raw_sum_outside_08_12_pct"),
                "grounding_0contra_pct": grd["zero_contradictions_pct"], "grounding_cites_ge2_pct": grd["cites_ge2_pct"],
                **{f"share_{c}": dyn.get("mean_model_shares", {}).get(c) for c in CANDIDATES},
            })
            if np.isfinite(bss["bss_p_boot"]):
                add_f3(f"E3_BSS_{lab}", "E3 (25d MBB bootstrap)", bss["bss"], bss["bss_p_boot"])
    for s in ("M1", "M2"):
        if s in pooled_fc:
            bss = compute_bss_with_mbb_ci(pooled_fc[s], tgt_eval, n_boot=n_boot)
            t6.append({
                "method": f"Pooled_{s}", "brier_dd10d": bss["brier"], "bss_dd10d": bss["bss"],
                "bss_ci_low": bss["bss_ci_lo"], "bss_ci_high": bss["bss_ci_hi"],
                "bss_p_boot": bss["bss_p_boot"], "ece_dd10d": bss["ece"],
            })
            if np.isfinite(bss["bss_p_boot"]):
                add_f3(f"E3_BSS_Pooled_{s}", "RQ4 primary (25d MBB bootstrap)", bss["bss"], bss["bss_p_boot"])
    for b_lbl, b_fc, b_rc in (("B6", bl_eval[bl_eval["model"] == "B6"], []), ("B9", bl_eval[bl_eval["model"] == "B9"], b9_recs), ("B9_smooth", b9s_fc, b9s_recs)):
        bss = compute_bss_with_mbb_ci(b_fc, tgt_eval, n_boot=n_boot)
        dyn = compute_weight_dynamics(b_rc) if b_rc else {}
        t6.append({
            "method": b_lbl, "brier_dd10d": bss["brier"], "bss_dd10d": bss["bss"],
            "bss_ci_low": bss["bss_ci_lo"], "bss_ci_high": bss["bss_ci_hi"], "bss_p_boot": bss["bss_p_boot"],
            "ece_dd10d": bss["ece"], "mean_effective_n": dyn.get("mean_effective_n"),
            "mean_max_weight": dyn.get("mean_max_weight"), "mean_l1_turnover": dyn.get("mean_l1_turnover"),
            **{f"share_{c}": dyn.get("mean_model_shares", {}).get(c) for c in CANDIDATES},
        })
    pd.DataFrame(t6).to_csv(tables_dir / "T6_calibration_weights_grounding.csv", index=False)

    # ======================= T7 E4 =======================
    t7 = []
    for m in MAIN_MODELS:
        for s in ("M1", "M2"):
            sub_e4 = [r for r in e4_recs if r.get("model_key") == m and r.get("system") == s]
            if not sub_e4:
                continue
            base = recs_by.get(f"{m}_{s}", [])
            st = evaluate_e4_stability_stress(base, sub_e4, briefings_map)
            st.update(_e4_extra(base, sub_e4, briefings_map))
            t7.append({"model": m, "system": s, **st})
            add_f3(f"E4_PT1_{m}_{s}", "E4", st.get("pt1_pass_pct"), st.get("pt1_binom_p"))
            add_f3(f"E4_PT2_{m}_{s}", "E4", st.get("pt2_pass_pct"), st.get("pt2_binom_p"))
    t7_df = pd.DataFrame(t7)
    t7_df.to_csv(tables_dir / "T7_stability_stress.csv", index=False)

    # ======================= T8 E5 =======================
    t8, regime_rows, curves = [], [], {}
    gpu_stage: dict[str, float] = {}
    for m in MAIN_MODELS:
        for s in ("M1", "M2"):
            gpu_stage[f"{m}_{s}"] = sum(float(r.get("latency_s") or 0.0) for r in recs_by.get(f"{m}_{s}", []))
    gpu_cum: dict[str, float] = {}
    gpu_cum["Pooled_M1"] = sum(gpu_stage[f"{m}_M1"] for m in MAIN_MODELS)
    # M2 requires M1 to run first; report cumulative (M1+M2) GPU-seconds as primary and M2-only as secondary
    gpu_cum["Pooled_M2"] = gpu_cum["Pooled_M1"] + sum(gpu_stage[f"{m}_M2"] for m in MAIN_MODELS)
    gpu_stage["Pooled_M1"] = gpu_cum["Pooled_M1"]
    gpu_stage["Pooled_M2"] = sum(gpu_stage[f"{m}_M2"] for m in MAIN_MODELS)

    b6_fc = bl_eval[bl_eval["model"] == "B6"]
    meth_fc = {**{f"Pooled_{s}": pooled_fc[s] for s in pooled_fc}, **{m: bl_eval[bl_eval["model"] == m] for m in ("B6", "B8", "B9")}, "B9_smooth": b9s_fc}
    meth_pan = {**{f"Pooled_{s}": pooled_panels[s] for s in pooled_panels}, **{m: base_panels[m] for m in ("B6", "B8", "B9", "B9_smooth")}}
    pr_idx = port_rets.copy()
    pr_idx.index = pd.to_datetime(pr_idx.index).strftime("%Y-%m-%d")
    pr_next = pr_idx.shift(-1)
    for meth, fc in meth_fc.items():
        dser = pd.Series(diff(meth_pan[meth], b6_panel), index=meth_pan[meth].index.intersection(b6_panel.index))
        reg = evaluate_e5_regime_did(dser, port_rets, n_boot=n_boot)
        if meth != "B6":
            regime_rows.append({"method": meth, "mean_high_pct": reg.get("mean_high_pct"), "mean_low_pct": reg.get("mean_low_pct")})
            if meth.startswith("Pooled"):
                add_f3(f"E5_regime_DiD_{meth}", "RQ5", reg.get("did_regime_pct"), reg.get("p_value"))
        ov = evaluate_e5_overlays(fc, port_rets, b6_fc_df=b6_fc, n_boot=min(n_boot, 1000))
        g_cum = gpu_cum.get(meth, 0.0)
        g_stg = gpu_stage.get(meth, 0.0)
        gain = round((-100.0 * float(dser.mean())) / g_cum, 6) if g_cum > 0 else None
        for mode in ("vol_target", "var_limit", "buy_hold"):
            for cb in ("0bps", "10bps", "25bps"):
                st = ov.get(mode, {}).get(cb, {})
                t8.append({
                    "method": meth, "overlay": mode, "cost": cb, "did_regime_pct": reg.get("did_regime_pct"),
                    "regime_ci_low": (reg.get("ci95_pct") or [None, None])[0],
                    "regime_ci_high": (reg.get("ci95_pct") or [None, None])[1],
                    "regime_p": reg.get("p_value"), "n_high": reg.get("n_high"), "n_low": reg.get("n_low"),
                    "sharpe": st.get("sharpe"), "sharpe_diff_vs_b6": st.get("sharpe_diff_vs_b6"),
                    "sharpe_diff_ci_low": (st.get("sharpe_diff_ci95") or [None, None])[0],
                    "sharpe_diff_ci_high": (st.get("sharpe_diff_ci95") or [None, None])[1],
                    "ann_return": st.get("ann_return"), "ann_vol": st.get("ann_vol"), "max_drawdown": st.get("max_drawdown"),
                    "turnover": st.get("mean_daily_turnover"), "worst_5pct_day": st.get("worst_5pct_day"),
                    "gpu_seconds": g_cum or None, "gpu_seconds_stage_only": g_stg or None, "gain_pct_per_gpu_s": gain,
                })
        f_sub = fc.copy(); f_sub["forecast_date"] = f_sub["forecast_date"].astype(str)
        pcs = []
        for pid, gg in f_sub.groupby("portfolio"):
            gg = gg.sort_values("forecast_date").drop_duplicates("forecast_date")
            rn = pr_next.reindex(gg["forecast_date"])[pid].to_numpy(float) if pid in pr_next.columns else None
            if rn is None:
                continue
            exp = np.clip(0.10 / np.maximum(gg["vol_10d"].to_numpy(float) * math.sqrt(25.2), 1e-6), 0.0, 1.5)
            mk = np.isfinite(rn) & np.isfinite(exp)
            if mk.sum() > 2:
                de = np.abs(np.diff(exp[mk], prepend=exp[mk][0]))
                pcs.append(pd.Series(exp[mk] * rn[mk] - 0.001 * de, index=gg["forecast_date"].to_numpy()[mk]))
        if pcs:
            curves[meth] = (1.0 + pd.concat(pcs, axis=1).mean(axis=1).sort_index()).cumprod()
    pd.DataFrame(t8).to_csv(tables_dir / "T8_regimes_economic.csv", index=False)

    # ======================= T9 E6 =======================
    t9 = []
    nb9 = min(n_boot, 1000)

    def add_t9(check: str, series_a: pd.Series, series_b: pd.Series, note: str = "") -> None:
        d = diff(series_a, series_b)
        if len(d) < 10:
            t9.append({"check": check, "note": "insufficient data"})
            return
        r = evaluate_f1_vs_b6(d, n_boot=nb9)
        t9.append({
            "check": check, "diff_pct": r["pct_diff_vs_b6"], "ci_low": r["ci95_mbb_pct"][0],
            "ci_high": r["ci95_mbb_pct"][1], "p_value": r["p_two_sided"],
            "verdict_uncorrected": r["verdict"], "note": note,
        })

    if pooled_panels:
        for s in ("M1", "M2"):
            for step, tag in ((2, "biweekly_hold"), (4, "monthly_hold")):
                cells = []
                for m in MAIN_MODELS:
                    sr = recs_by.get(f"{m}_{s}")
                    if sr:
                        dm = expand_weekly_weights_to_daily(sr, eval_dates, hold_step=step)
                        cells.append(normalized_cell_losses(combine_candidate_rows(bl_eval, dm, model_label="h"), tgt_eval, scales))
                if cells:
                    add_t9(f"{tag}_{s}_vs_B6", pooled_llm_panel({str(i): c for i, c in enumerate(cells)}), b6_panel)
            # Valid-only using exact cell-matched differential vs B6
            d_vo = pooled_vo_diff[s].to_numpy(dtype=float)
            if len(d_vo) >= 10:
                rv = evaluate_f1_vs_b6(d_vo, n_boot=nb9)
                t9.append({
                    "check": f"valid_only_{s}_vs_B6", "diff_pct": rv["pct_diff_vs_b6"],
                    "ci_low": rv["ci95_mbb_pct"][0], "ci_high": rv["ci95_mbb_pct"][1],
                    "p_value": rv["p_two_sided"], "verdict_uncorrected": rv["verdict"],
                    "note": "cell-matched valid-only (imputed weeks omitted)",
                })
            add_t9(f"raw_sum_08_12_to_B6_{s}_vs_B6", pooled_se[s], b6_panel)
        mid = len(eval_dates) // 2
        h1, h2 = set(eval_dates[:mid]), set(eval_dates[mid:])
        for s in ("M1", "M2"):
            for tag, ds in (("split_half_1", h1), ("split_half_2", h2)):
                a = pooled_panels[s][pooled_panels[s].index.isin(ds)]
                add_t9(f"{tag}_{s}_vs_B6", a, b6_panel)
        ports = sorted(base_cells["B6"]["portfolio"].unique())
        for s in ("M1", "M2"):
            ks = {f"{m}_{s}": llm_cells[f"{m}_{s}"] for m in MAIN_MODELS if f"{m}_{s}" in llm_cells}
            for dp in ports:
                keep = [p for p in ports if p != dp]
                add_t9(f"LOPO_drop_{dp}_{s}_vs_B6", pooled_llm_panel(ks, keep), baseline_panel(base_cells["B6"], keep))
        for alt in ("B4b", "B5", "B6_7", "B8", "B9", "B9_smooth"):
            for s in ("M1", "M2"):
                add_t9(f"Pooled_{s}_vs_{alt}", pooled_panels[s], base_panels[alt])
        for s in ("M1", "M2"):
            r = sens_f1[s]
            t9.append({
                "check": f"sensitivity_08_12_F1_Pooled_{s}", "diff_pct": r["pct_diff_vs_b6"],
                "p_value": r["p_holm"], "verdict_uncorrected": r["verdict"],
                "note": f"Holm across M1&M2; verified={sens_flags[f'F1_{s}']['verified']}",
            })
        t9.append({
            "check": "sensitivity_08_12_F2_IUT", "p_value": sens_f2["p_iut"],
            "verdict_uncorrected": "reject" if sens_f2["p_iut"] <= 0.05 else "not_rejected",
            "note": f"verified={sens_flags['F2']['verified']}",
        })

    # P5 Coinbase-aligned crypto sensitivity check (Spec 4.1 & 5.6)
    coinbase_p5_info: dict[str, Any] = {"computed": False}
    p_prices = prices_path if prices_path is not None else (REPO_ROOT / "data" / "processed" / "prices_full.parquet")
    cb_cache = coinbase_p5_cache if coinbase_p5_cache is not None else (out_dir / "coinbase_p5_targets.parquet")
    if not skip_coinbase_fetch and p_prices.exists():
        try:
            cb_tgt, cb_stats = build_coinbase_p5_targets(p_prices, eval_start, eval_end, cache_path=cb_cache)
            cb_dev = cb_tgt[(cb_tgt["forecast_date"] >= DEV_START) & (cb_tgt["forecast_date"] <= DEV_END)]
            b6_p5_dev = in_dev(bl_all[(bl_all["model"] == "B6") & (bl_all["portfolio"] == "P5")]).merge(
                cb_dev[["forecast_date", "portfolio", "loss_1d"]], on=["forecast_date", "portfolio"])
            cb_scale_p5 = float(np.mean(pinball_loss(b6_p5_dev["loss_1d"].to_numpy(float), b6_p5_dev["var_1d_95"].to_numpy(float), 0.95))) if len(b6_p5_dev) else scales["P5"]
            cb_scales = {"P5": max(cb_scale_p5, 1e-12)}
            cb_eval = cb_tgt[(cb_tgt["forecast_date"] >= eval_start) & (cb_tgt["forecast_date"] <= eval_end)]
            b6_p5_cb = baseline_panel(normalized_cell_losses(bl_eval[(bl_eval["model"] == "B6") & (bl_eval["portfolio"] == "P5")], cb_eval, cb_scales))
            note_cb = f"Coinbase P5 corr={cb_stats.get('corr_p5_yahoo_vs_coinbase')}, n_gt3pct={cb_stats.get('n_days_gt_3pct')}"
            for s in ("M1", "M2"):
                ks = [f"{m}_{s}" for m in MAIN_MODELS if f"{m}_{s}" in llm_fc]
                if ks:
                    cb_cells = {k: normalized_cell_losses(llm_fc[k][llm_fc[k]["portfolio"] == "P5"], cb_eval, cb_scales) for k in ks}
                    add_t9(f"P5_coinbase_aligned_Pooled_{s}_vs_B6", pooled_llm_panel(cb_cells), b6_p5_cb, note=note_cb)
            for bm in ("B8", "B9"):
                bm_cb = baseline_panel(normalized_cell_losses(bl_eval[(bl_eval["model"] == bm) & (bl_eval["portfolio"] == "P5")], cb_eval, cb_scales))
                add_t9(f"P5_coinbase_aligned_{bm}_vs_B6", bm_cb, b6_p5_cb, note=note_cb)
            coinbase_p5_info = {"computed": True, "cache_path": str(cb_cache), **cb_stats}
        except Exception as exc:
            t9.append({"check": "P5_coinbase_aligned_crypto_check", "note": f"FAILED: {exc}"})
            coinbase_p5_info = {"computed": False, "error": str(exc)}
    else:
        t9.append({"check": "P5_coinbase_aligned_crypto_check", "note": "SKIPPED (--skip-coinbase-fetch or prices_full.parquet missing)"})

    # TOP1 and qwen3-4b (strictly matched against 4-portfolio E2_PORTS B6 panel!)
    top1 = top1_to_weights([r for r in e6_recs if r.get("system") == "TOP1"])
    if top1:
        for m in sorted({r.get("model_key") for r in top1}):
            sub = [r for r in top1 if r.get("model_key") == m]
            dm = expand_weekly_weights_to_daily(sub, eval_dates)
            pan = baseline_panel(normalized_cell_losses(combine_candidate_rows(bl_eval, dm, model_label="t1"), tgt_eval, scales), E2_PORTS)
            add_t9(f"E6_TOP1_{m}_vs_B6", pan, b6_e2_panel, note="spaced weeks; 4 portfolios (P2,P4,P5,P6)")
            cont = [r for r in recs_by.get(f"{m}_M1", []) if r["portfolio"] in E2_PORTS and str(r["decision_date"]) in {str(x["decision_date"]) for x in sub}]
            if cont:
                dmc = expand_weekly_weights_to_daily(cont, eval_dates)
                panc = baseline_panel(normalized_cell_losses(combine_candidate_rows(bl_eval, dmc, model_label="c"), tgt_eval, scales), E2_PORTS)
                add_t9(f"E6_TOP1_{m}_vs_continuous_M1_same_cells", pan, panc)
    for s in ("M1", "M2"):
        q4 = [r for r in e6_recs if r.get("model_key") == "qwen3-4b" and r.get("system") == s]
        if q4:
            dm = expand_weekly_weights_to_daily(q4, eval_dates)
            pan = baseline_panel(normalized_cell_losses(combine_candidate_rows(bl_eval, dm, model_label="q4"), tgt_eval, scales), E2_PORTS)
            add_t9(f"E6_qwen3_4b_{s}_vs_B6", pan, b6_e2_panel, note="biweekly; 4 portfolios (P2,P4,P5,P6)")
            k8 = [r for r in recs_by.get(f"qwen3-8b_{s}", []) if r["portfolio"] in E2_PORTS and str(r["decision_date"]) in {str(x["decision_date"]) for x in q4}]
            if k8:
                dm8 = expand_weekly_weights_to_daily(k8, eval_dates)
                p8 = baseline_panel(normalized_cell_losses(combine_candidate_rows(bl_eval, dm8, model_label="q8"), tgt_eval, scales), E2_PORTS)
                add_t9(f"E6_qwen3_4b_{s}_vs_qwen3_8b_{s}_same_cells", pan, p8)
    t9.append({"check": "E6_optional_FOMC_variant",
               "note": f"decision={fomc_decision}; records={len(fomc_recs)}; stray FOMC records excluded from other inputs={stray_fomc}; exploratory"})
    for r in t9:
        if r.get("p_value") is not None and not str(r["check"]).startswith("sensitivity"):
            add_f3(f"E6_{r['check']}", "E6", r.get("diff_pct"), r["p_value"])

    # BH FDR across the whole F3 family
    pv = [float(x["p_value"]) if x.get("p_value") is not None and np.isfinite(x["p_value"]) else 1.0 for x in f3]
    adj = bh_fdr_adjust(pv) if pv else []
    for x, a in zip(f3, adj):
        x["bh_fdr_q"] = round(a, 6)
        x["significant_q05"] = bool(a <= 0.05)
    pd.DataFrame(f3).to_csv(tables_dir / "F3_secondary_family.csv", index=False)
    qmap = {x["test"].replace("E6_", "", 1): x["bh_fdr_q"] for x in f3 if x["test"].startswith("E6_")}
    for r in t9:
        r["bh_fdr_q"] = qmap.get(r["check"])
    pd.DataFrame(t9).to_csv(tables_dir / "T9_robustness.csv", index=False)

    # per-LLM rows appended to T4 (protocol: co-reported in T3/T4)
    pd.DataFrame(t4 + per_llm_rows).to_csv(tables_dir / "T4_dm_iut_mcs.csv", index=False)
    (tables_dir / "sensitivity_verified.json").write_text(json.dumps(sens_flags, indent=2) + "\n")

    # ======================= D-044 / D-045 temperature-0 reorder noise floor (secondary) =======================
    noise_floor = None
    if noise_floor_path is not None:
        noise_floor = noise_floor_diagnostic(e1_recs, nf_recs)
        nf_rows = []
        for m, v in noise_floor["per_model"].items():
            nf_rows.append({"model": m, "system": "M1+M2", **v})
        for k, v in noise_floor["per_model_system"].items():
            m, sy = k.split("|")
            nf_rows.append({"model": m, "system": sy, **v})
        nf_rows.append({"model": "Overall", "system": "M1+M2", **noise_floor["overall"]})
        pd.DataFrame(nf_rows).to_csv(tables_dir / "noise_floor_temp0_reorder.csv", index=False)

    # ======================= D-046 exploratory FOMC (after F3; no p-values) =======================
    fomc_rows: list[dict[str, Any]] = []
    if fomc_path is not None:
        fomc_rows = score_fomc(
            fomc_records=fomc_recs, e1_by_lab=recs_by, baselines=bl_eval[bl_eval["portfolio"].isin(["P2", "P6"])],
            targets=tgt_eval, scales=scales, noise_e1=e1_recs,
            noise_records=nf_recs if noise_floor_path is not None else None, strict=True,
        )
        t9.extend(fomc_rows)
        pd.DataFrame(t9).to_csv(tables_dir / "T9_robustness.csv", index=False)

    # ======================= figures =======================
    plot_f1_architecture(figs_dir / "F1_architecture.pdf")
    plot_f2_forest_vs_b6(t3_df[~t3_df["method"].str.contains("_MC", regex=False)], figs_dir / "F2_forest_vs_b6.pdf")
    plot_f3_leakage_bars(t5_df, figs_dir / "F3_leakage_bars.pdf")

    def _rel_arrays(fc_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if len(fc_df) == 0 or "drawdown_event_10d" not in tgt_eval.columns:
            return np.array([]), np.array([])
        mr = fc_df.merge(tgt_eval[["forecast_date", "portfolio", "drawdown_event_10d"]], on=["forecast_date", "portfolio"]).dropna(subset=["p_drawdown_10d", "drawdown_event_10d"])
        return mr["p_drawdown_10d"].to_numpy(float), mr["drawdown_event_10d"].to_numpy(float)

    rel_p, rel_y = _rel_arrays(pooled_fc["M2"]) if "M2" in pooled_fc else (np.array([]), np.array([]))
    extra_rel = {}
    if "M1" in pooled_fc:
        extra_rel["Pooled M1"] = _rel_arrays(pooled_fc["M1"])
    extra_rel["B6"] = _rel_arrays(bl_eval[bl_eval["model"] == "B6"])
    extra_rel["B9"] = _rel_arrays(bl_eval[bl_eval["model"] == "B9"])

    def _weekly_shares(rr: list[dict[str, Any]]) -> pd.DataFrame:
        rows: dict[str, list[np.ndarray]] = {}
        for r in rr:
            w = r.get("weights")
            if w:
                a = np.array([float(w[c]) for c in CANDIDATES])
                a = a / max(a.sum(), 1e-12)
                rows.setdefault(str(r["decision_date"]), []).append(a)
        return pd.DataFrame({d: np.mean(v, axis=0) for d, v in rows.items()}, index=CANDIDATES).T if rows else pd.DataFrame()

    evo = {
        "M1 (pooled)": _weekly_shares([r for m in MAIN_MODELS for r in recs_by.get(f"{m}_M1", [])]),
        "M2 (pooled)": _weekly_shares([r for m in MAIN_MODELS for r in recs_by.get(f"{m}_M2", [])]),
        "B9": _weekly_shares(b9_recs),
    }
    plot_f4_evolution_and_reliability(evo, rel_p, rel_y, figs_dir / "F4_weight_evolution_and_reliability.pdf", extra_reliability=extra_rel)
    plot_f5_stress_responses(t7_df, figs_dir / "F5_stress_responses.pdf")
    plot_f6_regimes_and_overlays(regime_rows, curves, figs_dir / "F6_regimes_and_overlays.pdf")

    # ======================= blinded audit =======================
    blinded = build_blinded_sheets(e1_recs, out_dir / "audit_blinded", out_dir / "audit_key", n_total=60, briefings_by_key=briefings_map)

    summary = {
        "lock": lock, "mock_dev": mock_dev, "eval_window": [eval_start, eval_end], "pre_window": [pre_start, pre_end],
        "n_eval_days": len(eval_dates), "n_boot": n_boot, "n_perm": n_perm,
        "primary_f1": primary_f1, "primary_f2": primary_f2, "sensitivity_f1": sens_f1, "sensitivity_f2": sens_f2,
        "sensitivity_verified": sens_flags,
        "coinbase_p5_check": coinbase_p5_info,
        "tables": sorted(p.name for p in tables_dir.glob("*.csv")) + ["sensitivity_verified.json"],
        "figures": sorted(p.name for p in figs_dir.glob("F*.pdf")),
        "blinded_audit": blinded,
        "zero_cost_mc": {k: v for k, v in (zc["mc_summary"].items() if zc else []) if not k.endswith("rep_means")},
        "f3_tests": len(f3),
        "noise_floor_temp0_reorder": noise_floor,
        "input_validation": input_validation,
        "fomc_exploratory": fomc_rows,
    }
    (out_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


def _score_probes(recs: list[dict[str, Any]]) -> dict[str, Any]:
    pr = score_e2_probes(recs)
    ids = [r for r in recs if r.get("condition") == "probe_anon_id"]
    max_id = max(pr["anon_id_pct"], pr["anon_id_ticker_correct_pct"]) if ids else None
    pr["anon_id_threshold"] = probe_threshold_label(max_id) if ids else "n/a"
    return {
        k: pr[k]
        for k in (
            "mem_pre_pct", "mem_post_pct", "anon_id_pct",
            "anon_id_ticker_named_pct", "anon_id_ticker_correct_pct",
            "anon_id_threshold", "residual_fingerprint_flag",
        )
    }


def _did_rows(A: dict[str, pd.Series], n_boot: int) -> dict[str, Any]:
    def arr(s: pd.Series) -> np.ndarray:
        return s.to_numpy(float)

    def pair(x: str, y: str) -> tuple[np.ndarray, np.ndarray]:
        cm = A[x].index.intersection(A[y].index)
        return A[x].loc[cm].to_numpy(float), A[y].loc[cm].to_numpy(float)

    pn, pa = pair("pn", "pa")
    qn, qa = pair("qn", "qa")
    dt = did_with_ci(arr(A["pn"]), None, arr(A["qn"]), None, n_boot=n_boot)
    dap = paired_mean_ci(pn - pa, n_boot=n_boot) if len(pn) else {"estimate": None}
    daq = paired_mean_ci(qn - qa, n_boot=n_boot) if len(qn) else {"estimate": None}
    dd = did_with_ci(pn, pa, qn, qa, n_boot=n_boot)
    r = lambda v: None if v is None else round(100 * v, 4)
    return {
        "A_pre_named": r(float(A["pn"].mean())) if len(A["pn"]) else None,
        "A_pre_anon": r(float(A["pa"].mean())) if len(A["pa"]) else None,
        "A_post_named": r(float(A["qn"].mean())) if len(A["qn"]) else None,
        "A_post_anon": r(float(A["qa"].mean())) if len(A["qa"]) else None,
        "DiD_time": r(dt["estimate"]), "ci_low": r(dt["ci_low"]), "ci_high": r(dt["ci_high"]), "DiD_time_p": dt["p_boot"],
        "DiD_anon_pre": r(dap["estimate"]), "DiD_anon_pre_ci_low": r(dap.get("ci_low")), "DiD_anon_pre_ci_high": r(dap.get("ci_high")),
        "DiD_anon_post": r(daq["estimate"]), "DiD_anon_post_ci_low": r(daq.get("ci_low")), "DiD_anon_post_ci_high": r(daq.get("ci_high")),
        "DiD_double": r(dd["estimate"]), "DiD_double_ci_low": r(dd["ci_low"]), "DiD_double_ci_high": r(dd["ci_high"]), "DiD_double_p": dd["p_boot"],
    }


def _w(r: dict[str, Any]) -> np.ndarray:
    w = r.get("weights") or {c: 1 / 9 for c in CANDIDATES}
    a = np.array([float(w[c]) for c in CANDIDATES])
    return a / max(a.sum(), 1e-12)


def _cv(r: dict[str, Any], briefings_map: dict[tuple[str, str], dict[str, Any]]) -> float:
    b = briefings_map.get((r["portfolio"], str(r["decision_date"])))
    if not b or "cand_var95_bps" not in b:
        return float("nan")
    return float(sum(float(r["weights"][c]) * float(b["cand_var95_bps"][c]) for c in CANDIDATES)) if r.get("weights") else float("nan")


def _e4_extra(base: list[dict[str, Any]], e4: list[dict[str, Any]], briefings_map: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    bm = {(str(r.get("model_key", "")), str(r.get("system", "")), r["portfolio"], str(r["decision_date"])): r for r in base}
    ir = [CANDIDATES.index(c) for c in REACTIVE_MODELS]
    out: dict[str, Any] = {}
    strict = n = 0
    for r in e4:
        k = (str(r.get("model_key", "")), str(r.get("system", "")), r["portfolio"], str(r["decision_date"]))
        if r.get("condition") != "PT1" or k not in bm:
            continue
        b = bm[k]
        n += 1
        if _w(r)[ir].sum() > _w(b)[ir].sum() and _cv(r, briefings_map) > _cv(b, briefings_map) + 1e-9:
            strict += 1
    out["pt1_pass_pct_strict_gt0_diagnostic"] = round(100 * strict / n, 2) if n else None
    pt4 = [
        r for r in e4
        if r.get("condition") == "PT4"
        and (str(r.get("model_key", "")), str(r.get("system", "")), r["portfolio"], str(r["decision_date"])) in bm
    ]
    if pt4:
        up_w = up_v = 0
        for r in pt4:
            b = bm[(str(r.get("model_key", "")), str(r.get("system", "")), r["portfolio"], str(r["decision_date"]))]
            up_w += _w(r)[ir].sum() > _w(b)[ir].sum()
            up_v += _cv(r, briefings_map) > _cv(b, briefings_map)
        out["pt4_reactive_weight_up_pct"] = round(100 * up_w / len(pt4), 2)
        out["pt4_var95_up_pct"] = round(100 * up_v / len(pt4), 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e1", nargs="+", required=True, help="E1 JSONL file(s), dir, or glob")
    ap.add_argument("--e2", nargs="+", default=None, help="E2 JSONL file(s), dir, or glob")
    ap.add_argument("--e4", nargs="+", default=None, help="E4 JSONL file(s), dir, or glob")
    ap.add_argument("--e6", nargs="+", default=None, help="E6 JSONL file(s), dir, or glob")
    ap.add_argument("--briefings-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    ap.add_argument("--baselines", type=Path, default=REPO_ROOT / "results" / "forecasts" / "baselines_v2.parquet")
    ap.add_argument("--targets", type=Path, default=REPO_ROOT / "data" / "processed" / "targets_full.parquet")
    ap.add_argument("--port-rets", type=Path, default=REPO_ROOT / "data" / "processed" / "portfolio_returns_full.parquet")
    ap.add_argument("--prices", type=Path, default=REPO_ROOT / "data" / "processed" / "prices_full.parquet")
    ap.add_argument("--coinbase-p5-cache", type=Path, default=None)
    ap.add_argument("--skip-coinbase-fetch", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--eval-start", default=POST_START)
    ap.add_argument("--eval-end", default=POST_END)
    ap.add_argument("--pre-start", default=PRE_START)
    ap.add_argument("--pre-end", default=PRE_END)
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--mock-dev", action="store_true")
    ap.add_argument("--unlock-test-scoring", action="store_true")
    ap.add_argument("--fomc-decision", default="not_recorded", choices=["not_recorded", "run", "skip"])
    ap.add_argument("--fomc", nargs="+", default=None, help="D-046 exploratory FOMC outputs (JSONL file(s), dir, or glob)")
    ap.add_argument("--noise-floor", nargs="+", default=None,
                    help="D-044/D-045 temp-0 reorder repeat calls (JSONL file(s), dir, or glob)")
    a = ap.parse_args()
    s = run_full_analysis(
        e1_path=a.e1, e2_path=a.e2, e4_path=a.e4, e6_path=a.e6, briefings_dir=a.briefings_dir, baselines_path=a.baselines,
        targets_path=a.targets, port_rets_path=a.port_rets, out_dir=a.out_dir, prices_path=a.prices,
        coinbase_p5_cache=a.coinbase_p5_cache, skip_coinbase_fetch=a.skip_coinbase_fetch,
        eval_start=a.eval_start, eval_end=a.eval_end, pre_start=a.pre_start, pre_end=a.pre_end,
        n_perm=a.n_perm, n_boot=a.n_boot, mock_dev=a.mock_dev, unlocked=a.unlock_test_scoring,
        fomc_decision=a.fomc_decision, noise_floor_path=a.noise_floor, fomc_path=a.fomc,
    )
    print(json.dumps({k: s[k] for k in ("lock", "tables", "figures", "blinded_audit", "sensitivity_verified", "coinbase_p5_check")}, indent=2, default=str))


if __name__ == "__main__":
    main()
