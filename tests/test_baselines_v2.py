"""Mandatory Baseline Validation Gate tests for Research Spec v2 (Section 4.3)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.models.b7_quantile_ml import build_features_for_portfolio, run_b7_for_portfolio
from src.models.combiners_b8_b9 import (
    CANDIDATES,
    build_weekly_decision_dates,
    compute_weekly_b8_weights,
    compute_weekly_b9_weights,
    update_b9_hedge_weights,
)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FC = ROOT / "results" / "forecasts"


def test_1_baselines_v2_completeness_and_coherence():
    df = pd.read_parquet(FC / "baselines_v2.parquet")
    expected_models = set(CANDIDATES) | {"B6", "B6_7", "B8", "B9"}
    assert set(df["model"].unique()) == expected_models
    assert len(df) == 1895 * 8 * len(expected_models)

    num_cols = [
        "var_1d_95", "var_1d_975", "var_1d_99", "es_1d_975",
        "var_10d_95", "var_10d_975", "var_10d_99", "es_10d_975",
        "vol_10d", "p_drawdown_10d",
    ]
    assert np.all(np.isfinite(df[num_cols].values)), "Found NaN or Inf in baselines_v2.parquet"

    assert (df["var_1d_95"] > 0).all()
    assert (df["var_1d_95"] <= df["var_1d_975"] + 1e-12).all()
    assert (df["var_1d_975"] <= df["var_1d_99"] + 1e-12).all()
    assert (df["es_1d_975"] >= df["var_1d_975"] - 1e-12).all()

    assert (df["var_10d_95"] > 0).all()
    assert (df["var_10d_95"] <= df["var_10d_975"] + 1e-12).all()
    assert (df["var_10d_975"] <= df["var_10d_99"] + 1e-12).all()
    assert (df["es_10d_975"] >= df["var_10d_975"] - 1e-12).all()

    assert (df["vol_10d"] > 0).all()
    assert ((df["p_drawdown_10d"] >= 0.0) & (df["p_drawdown_10d"] <= 1.0)).all()


def test_2_dev_window_calibration_gate():
    """Every model B1..B9 satisfies Section 4.3 dev calibration gate."""
    df = pd.read_parquet(FC / "baselines_v2.parquet")
    dev = df[df["window"] == "dev"].copy()
    targets = pd.read_parquet(PROC / "targets_full.parquet").reset_index()
    targets["forecast_date"] = pd.to_datetime(targets["date"]).dt.strftime("%Y-%m-%d")
    m = dev.merge(
        targets[["forecast_date", "portfolio", "loss_1d", "drawdown_event_10d"]],
        on=["forecast_date", "portfolio"],
        how="inner",
    )
    for mname, g in m.groupby("model"):
        hit95 = float((g["loss_1d"] > g["var_1d_95"]).mean() * 100.0)
        hit99 = float((g["loss_1d"] > g["var_1d_99"]).mean() * 100.0)
        brier = float(((g["p_drawdown_10d"] - g["drawdown_event_10d"]) ** 2).mean())
        pdd_std = float(g["p_drawdown_10d"].std())
        assert 3.0 <= hit95 <= 9.0, f"{mname} dev hit95={hit95:.2f}% outside [3.0, 9.0]"
        assert 0.3 <= hit99 <= 3.5, f"{mname} dev hit99={hit99:.2f}% outside [0.3, 3.5]"
        assert brier <= 0.190, f"{mname} dev brier={brier:.4f} > 0.190"
        assert pdd_std > 0.02, f"{mname} dev std(p_drawdown_10d)={pdd_std:.4f} <= 0.02"


def test_3_strict_pit_perturbation_b7_b8_b9():
    """Perturbing prices/macro at t+1 changes zero outputs at t (max_abs_diff == 0.0)."""
    port_rets = pd.read_parquet(PROC / "portfolio_returns_full.parquet")
    port_rets.index = pd.to_datetime(port_rets.index)
    macro = pd.read_parquet(PROC / "macro_pit_v2.parquet")
    macro.index = pd.to_datetime(macro.index)
    targets = pd.read_parquet(PROC / "targets_full.parquet").reset_index()
    targets["date"] = pd.to_datetime(targets["date"])
    thresh = pd.read_csv(ROOT / "configs" / "thresholds.csv").set_index("portfolio")["theta_p"].to_dict()

    # Pick a dev-window date t = 2021-03-01 (monthly refit day!) and perturb strictly after t
    t_cut = pd.Timestamp("2021-03-01")
    r_orig = port_rets["P1"].copy()
    m_orig = macro.copy()
    t_orig = targets[targets["portfolio"] == "P1"].set_index("date").copy()

    # Perturb everything strictly after t_cut (and target at t_cut itself, which realizes at t_cut+1!)
    r_pert = r_orig.copy()
    r_pert.loc[r_pert.index > t_cut] += 0.50
    m_pert = m_orig.copy()
    m_pert.loc[m_pert.index > t_cut] += 99.0
    t_pert = t_orig.copy()
    t_pert.loc[t_pert.index >= t_cut, ["loss_1d", "loss_10d", "dd_10d", "rv10_sum"]] += 5.0

    # Check features at t_cut
    f1 = build_features_for_portfolio(r_orig, m_orig).loc[t_cut]
    f2 = build_features_for_portfolio(r_pert, m_pert).loc[t_cut]
    assert float(np.max(np.abs(f1.values - f2.values))) == 0.0

    # Check full B7_QR forecast at t_cut
    wmap = {d.strftime("%Y-%m-%d"): "dev" for d in r_orig.index}
    out1 = pd.DataFrame(run_b7_for_portfolio("P1", r_orig.loc[: "2021-03-05"], m_orig.loc[: "2021-03-05"], t_orig.loc[: "2021-03-05"], float(thresh["P1"]), wmap))
    out2 = pd.DataFrame(run_b7_for_portfolio("P1", r_pert.loc[: "2021-03-05"], m_pert.loc[: "2021-03-05"], t_pert.loc[: "2021-03-05"], float(thresh["P1"]), wmap))
    row1 = out1[out1["forecast_date"] == "2021-03-01"].iloc[0]
    row2 = out2[out2["forecast_date"] == "2021-03-01"].iloc[0]
    for c in ["var_1d_95", "var_1d_975", "var_1d_99", "es_1d_975", "var_10d_95", "var_10d_975", "var_10d_99", "es_10d_975", "vol_10d", "p_drawdown_10d"]:
        assert abs(float(row1[c]) - float(row2[c])) == 0.0, f"PIT violation in B7_QR {c}"

    # Check B8 and B9 weights at t_w = 2021-03-05 when QL at 2021-03-05 (realizes next day) is perturbed
    dates = [d.strftime("%Y-%m-%d") for d in r_orig.loc["2020-01-02":"2021-03-10"].index]
    decs = build_weekly_decision_dates(dates)
    rng = np.random.default_rng(42)
    ql1 = pd.DataFrame(rng.uniform(0.001, 0.005, size=(len(dates), len(CANDIDATES))), index=dates, columns=CANDIDATES)
    ql2 = ql1.copy()
    ql2.loc["2021-03-05":] = 999.0  # perturb at t_w and after (unobserved at close of t_w!)
    b8_1 = compute_weekly_b8_weights({"P1": ql1}, dates, decs)[("P1", "2021-03-05")]
    b8_2 = compute_weekly_b8_weights({"P1": ql2}, dates, decs)[("P1", "2021-03-05")]
    assert float(np.max(np.abs(b8_1 - b8_2))) == 0.0
    b9_1 = compute_weekly_b9_weights({"P1": ql1}, {"P1": 0.002}, dates, decs, 1.0, 0.02)[("P1", "2021-03-05")]
    b9_2 = compute_weekly_b9_weights({"P1": ql2}, {"P1": 0.002}, dates, decs, 1.0, 0.02)[("P1", "2021-03-05")]
    assert float(np.max(np.abs(b9_1 - b9_2))) == 0.0


def test_4_weekly_calendar_and_b9_simplex():
    df = pd.read_parquet(FC / "baselines_v2.parquet")
    all_dates = sorted(df["forecast_date"].unique().tolist())
    decs = build_weekly_decision_dates(all_dates)
    post_decs = [d for d in decs if "2025-05-07" <= d <= "2026-12-14"]
    assert len(post_decs) == 85
    assert post_decs[0] == "2025-05-07"
    assert post_decs[1] == "2025-05-09"
    assert post_decs[-1] == "2026-12-11"

    w = update_b9_hedge_weights(np.full(9, 1.0 / 9.0), np.arange(1, 10, dtype=float) * 0.001, 0.002, 1.0, 0.05)
    assert np.all(w >= 0.05 / 9.0 - 1e-12)
    assert abs(float(np.sum(w)) - 1.0) < 1e-12
    assert w[0] > w[-1]
