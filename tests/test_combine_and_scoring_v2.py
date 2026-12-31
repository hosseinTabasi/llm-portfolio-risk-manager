"""Day 5 combination & scoring unit tests (validated strictly on mock outputs and DEV window only)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.models.combiners_b8_b9 import CANDIDATES, DEV_END, DEV_START, build_weekly_decision_dates
from src.scoring.combine_v2 import (
    build_b9_smooth_forecasts,
    build_zero_cost_benchmarks,
    combine_candidate_rows,
    expand_weekly_weights_to_daily,
)
from src.scoring.evaluate_v2 import (
    INCONCLUSIVE_VERDICT,
    bh_fdr_adjust,
    compute_daily_panel_series,
    compute_weight_dynamics,
    evaluate_e2_leakage_did,
    evaluate_e5_overlays,
    evaluate_f1_vs_b6,
    evaluate_f2_iut,
    holm_adjust,
    score_forecast_table,
)
from src.scoring.metrics import pinball_loss

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FC = ROOT / "results" / "forecasts"


def _load_dev_only():
    fc = pd.read_parquet(FC / "baselines_v2.parquet")
    fc["forecast_date"] = fc["forecast_date"].astype(str)
    fc_dev = fc[(fc["forecast_date"] >= DEV_START) & (fc["forecast_date"] <= DEV_END)].copy()
    tgt = pd.read_parquet(PROC / "targets_full.parquet").reset_index()
    tgt["forecast_date"] = pd.to_datetime(tgt["date"]).dt.strftime("%Y-%m-%d")
    tgt_dev = tgt[(tgt["forecast_date"] >= DEV_START) & (tgt["forecast_date"] <= DEV_END)].copy()
    # Dev B6 mean 1d 95% pinball per portfolio
    b6 = fc_dev[fc_dev["model"] == "B6"].merge(tgt_dev[["forecast_date", "portfolio", "loss_1d"]], on=["forecast_date", "portfolio"])
    b6["ql95"] = pinball_loss(b6["loss_1d"].to_numpy(dtype=float), b6["var_1d_95"].to_numpy(dtype=float), 0.95)
    scales = b6.groupby("portfolio")["ql95"].mean().to_dict()
    return fc_dev, tgt_dev, scales


def test_1_convex_combo_coherence_and_sensitivity_band():
    fc_dev, tgt_dev, scales = _load_dev_only()
    sub = fc_dev[fc_dev["portfolio"].isin(["P2", "P4"]) & (fc_dev["forecast_date"] <= "2020-03-31")].copy()
    dates = sorted(sub["forecast_date"].unique().tolist())
    decs = build_weekly_decision_dates(dates)

    # Synthetic weekly records: one normal, one outside [0.8, 1.2]
    recs = []
    for i, d in enumerate(decs):
        for pid in ("P2", "P4"):
            w = {c: (0.40 if c == "B4b" else 0.60 / 8.0) for c in CANDIDATES}
            recs.append({
                "portfolio": pid,
                "decision_date": d,
                "system": "M2",
                "action": "revise" if i % 2 == 0 else "keep",
                "status": "valid_normalized",
                "raw_sum": 0.45 if i == 0 else 1.05,
                "weights": w,
            })

    daily_main = expand_weekly_weights_to_daily(recs, dates)
    daily_sens = expand_weekly_weights_to_daily(recs, dates, sensitivity_band=(0.8, 1.2))
    # First week raw_sum=0.45 must be replaced by B6 equal weights under sensitivity_band=(0.8, 1.2)
    assert abs(daily_sens[("P2", decs[0])]["B4b"] - 1.0 / 9.0) < 1e-9
    assert abs(daily_main[("P2", decs[0])]["B4b"] - 0.40) < 1e-9

    comb = combine_candidate_rows(sub, daily_main, model_label="MOCK_M2")
    assert len(comb) > 0
    # Coherence: VaR95 <= VaR975 <= VaR99 and VaR975 <= ES975
    assert (comb["var_1d_95"] <= comb["var_1d_975"] + 1e-12).all()
    assert (comb["var_1d_975"] <= comb["var_1d_99"] + 1e-12).all()
    assert (comb["var_1d_975"] <= comb["es_1d_975"] + 1e-12).all()

    dyn = compute_weight_dynamics(recs)
    assert dyn["raw_sum_outside_08_12_pct"] > 0.0
    assert dyn["m2_revise_rate_pct"] is not None


def test_2_b9_smooth_and_zero_cost_benchmarks_on_dev():
    fc_dev, tgt_dev, scales = _load_dev_only()
    sub = fc_dev[fc_dev["portfolio"].isin(["P2", "P6"]) & (fc_dev["forecast_date"] <= "2020-06-30")].copy()
    dates = sorted(sub["forecast_date"].unique().tolist())
    decs = build_weekly_decision_dates(dates)

    b9s, wh = build_b9_smooth_forecasts(sub, tgt_dev, decs, scales, eta=1.0, gamma=0.02)
    assert len(b9s) > 0 and b9s["var_1d_95"].notna().all()
    # B9_smooth should be less concentrated than winner-take-all (gamma=0.02 floor)
    b9s_recs = [r for pid in wh for r in wh[pid]]
    dyn_b9s = compute_weight_dynamics(b9s_recs)
    assert dyn_b9s["mean_effective_n"] > 1.5

    bm = build_zero_cost_benchmarks(sub, tgt_dev, b9s_recs, dates, dev_b6_mean_ql95_by_port=scales, n_perm=10, seed=42)
    assert {"P_SHUF", "P_DIR", "ORACLE_WK", "ORACLE_STATIC", "mc_summary"}.issubset(bm.keys())
    sc_oracle = score_forecast_table(bm["ORACLE_WK"], tgt_dev)
    sc_b6 = score_forecast_table(sub[sub["model"] == "B6"], tgt_dev)
    assert sc_oracle["ql_1d_95_bps"] <= sc_b6["ql_1d_95_bps"]


def test_3_f1_inconclusive_tost_and_f2_iut_and_fdr():
    rng = np.random.default_rng(7)
    # Noisy near-zero diff with large SE -> neither superior nor equivalent within +/-5% -> INCONCLUSIVE_VERDICT
    d_noisy = rng.normal(loc=0.0, scale=0.35, size=80)
    res_inc = evaluate_f1_vs_b6(d_noisy, d_valid_only=d_noisy, n_boot=300)
    assert res_inc["verdict"] == INCONCLUSIVE_VERDICT
    assert len(res_inc["ci90_hac_pct"]) == 2

    # Tiny tight diff -> equivalent_within_5pct
    d_tight = rng.normal(loc=0.002, scale=0.01, size=250)
    res_eq = evaluate_f1_vs_b6(d_tight, d_valid_only=d_tight, n_boot=300)
    assert res_eq["tost_equivalent"] is True and res_eq["verdict"] == "equivalent_within_5pct"

    # Clear superiority -> superior_to_B6
    d_sup = rng.normal(loc=-0.08, scale=0.02, size=250)
    res_sup = evaluate_f1_vs_b6(d_sup, d_valid_only=d_sup, n_boot=300)
    assert res_sup["verdict"] == "superior_to_B6"

    # Holm & BH FDR
    assert holm_adjust([0.01, 0.04]) == [0.02, 0.04]
    bh = bh_fdr_adjust([0.01, 0.04, 0.20])
    assert bh[0] <= bh[1] <= bh[2]

    # F2 IUT
    idx = [f"2020-01-{i:02d}" for i in range(1, 31)]
    s_m2 = pd.Series(np.full(30, 0.85) + rng.normal(0, 0.01, 30), index=idx)
    s_m1 = pd.Series(np.full(30, 0.95) + rng.normal(0, 0.01, 30), index=idx)
    s_b8 = pd.Series(np.full(30, 1.00) + rng.normal(0, 0.01, 30), index=idx)
    s_b9 = pd.Series(np.full(30, 0.98) + rng.normal(0, 0.01, 30), index=idx)
    iut = evaluate_f2_iut(s_m2, s_m1, s_b8, s_b9, lag=3)
    assert iut["m2_strictly_dominates_all"] is True and iut["p_iut"] < 0.05


def test_4_e2_did_and_e5_overlays_on_dev():
    rng = np.random.default_rng(11)
    did = evaluate_e2_leakage_did(
        rng.normal(0.05, 0.02, 60),
        rng.normal(0.01, 0.02, 60),
        rng.normal(0.01, 0.02, 60),
        rng.normal(0.01, 0.02, 60),
        n_boot=200,
    )
    assert did["DiD_time"] > 0 and "DiD_double" in did

    fc_dev, tgt_dev, _ = _load_dev_only()
    pr = pd.read_parquet(PROC / "portfolio_returns_full.parquet")
    b6_dev = fc_dev[(fc_dev["model"] == "B6") & (fc_dev["portfolio"].isin(["P2", "P6"])) & (fc_dev["forecast_date"] <= "2020-06-30")]
    ov = evaluate_e5_overlays(b6_dev, pr)
    assert set(ov["vol_target"].keys()) == {"0bps", "10bps", "25bps"}
    assert ov["vol_target"]["0bps"]["ann_return"] >= ov["vol_target"]["25bps"]["ann_return"]
