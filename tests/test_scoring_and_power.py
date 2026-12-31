"""Unit tests for Stage 3 scoring functions, baselines, and phase-averaged power_protocol.csv."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.scoring.metrics import (
    brier_score,
    diebold_mariano,
    fz0_loss,
    kupiec_uc_pvalue,
    pinball_loss,
    qlike_loss,
)

ROOT = Path(__file__).resolve().parents[1]


def test_pinball_nonnegative_and_exact():
    loss = np.array([0.05, 0.01, 0.02])
    var = np.array([0.02, 0.02, 0.02])
    ql = pinball_loss(loss, var, level=0.95)
    assert np.all(ql >= 0.0)
    assert np.isclose(ql[0], 0.95 * 0.03)
    assert np.isclose(ql[1], 0.05 * 0.01)
    assert np.isclose(ql[2], 0.0)


def test_fz0_strictly_consistent_normal():
    rng = np.random.default_rng(42)
    losses = rng.normal(0.0, 0.02, size=50000)
    alpha = 0.025
    z = stats.norm.ppf(1.0 - alpha)
    true_var = z * 0.02
    true_es = (stats.norm.pdf(z) / alpha) * 0.02
    l_true = float(np.mean(fz0_loss(losses, np.full_like(losses, true_var), np.full_like(losses, true_es), alpha)))
    l_under = float(np.mean(fz0_loss(losses, np.full_like(losses, true_var * 0.8), np.full_like(losses, true_es * 0.8), alpha)))
    l_over = float(np.mean(fz0_loss(losses, np.full_like(losses, true_var * 1.2), np.full_like(losses, true_es * 1.2), alpha)))
    assert l_true < l_under
    assert l_true < l_over


def test_qlike_and_brier():
    assert np.isclose(qlike_loss(np.array([0.04]), np.array([0.2]))[0], np.log(0.04) + 1.0)
    assert np.isclose(brier_score(np.array([0.2, 0.8]), np.array([0.0, 1.0])), 0.04)


def test_dm_and_kupiec():
    rng = np.random.default_rng(123)
    d = rng.normal(-0.5, 1.0, size=200)
    d_bar, dm_star, pval = diebold_mariano(d, lag=5, h_step=1)
    assert d_bar < 0 and dm_star < 0 and pval < 0.01
    lr, kp = kupiec_uc_pvalue(np.array([1] * 25 + [0] * 175), p=0.05)
    assert lr > 3.841 and kp < 0.05


def test_power_protocol_csv_monotonic_and_no_leakage():
    csv_path = ROOT / "results/stats/power_protocol.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    assert len(df) == 48
    assert not df.isna().any().any()
    assert (df["mde_1d_95_holm_pct"] > df["mde_1d_95_unadj_pct"]).all()
    for (sched, P, pair), grp in df.groupby(["schedule", "P_portfolios", "baseline_pair"]):
        grp = grp.sort_values("D_dates")
        vals = grp["mde_1d_95_holm_pct"].values
        assert np.all(np.diff(vals) <= 0.5), f"Non-monotonic MDE in {(sched, P, pair)}: {vals}"
    for fn in ("dev_prices_2017_2022.parquet", "dev_prices_noncrypto_2013_2022.parquet"):
        p = pd.read_parquet(ROOT / "data/processed" / fn)
        assert p.index.max() <= pd.Timestamp("2022-06-30")
    assert (ROOT / "data/manifest.csv").exists()
