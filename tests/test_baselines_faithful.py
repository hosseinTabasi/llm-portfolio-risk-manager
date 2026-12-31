"""Stage 7 mandatory validation tests for faithful standard baselines (B1-B6 + B_HAR)."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from arch import arch_model

from src.models.standard_baselines import (
    ewma_next_day_sigma,
    forecast_b1,
    forecast_b2a,
    forecast_b2b,
    forecast_b3,
    forecast_b4a_and_b5,
    forecast_b4b,
    forecast_b6,
    forecast_b_har,
)

ROOT = Path(__file__).resolve().parents[1]


def test_1_b2a_normal_100k_within_1pct():
    rng = np.random.default_rng(42)
    sigma = 0.015
    mu = 0.0003
    sim = rng.normal(mu, sigma, size=100_000)
    fc = forecast_b2a(sim, theta_p=0.05, rng=np.random.default_rng(99), window=100_000, n_sim=2000)
    true_var95 = -mu + 1.6448536 * sigma
    true_es975 = -mu + 2.3378028 * sigma
    assert abs(fc.var_1d_95 - true_var95) / true_var95 < 0.01
    assert abs(fc.es_1d_975 - true_es975) / true_es975 < 0.01


def test_2_b2b_student_t_nu5_within_5pct():
    rng = np.random.default_rng(123)
    nu, scale = 5.0, 0.01
    sim = rng.standard_t(df=nu, size=20_000) * scale
    fc = forecast_b2b(sim, theta_p=0.05, rng=np.random.default_rng(124), window=20_000, n_sim=2000)
    from scipy import stats
    t95 = float(stats.t.ppf(0.95, df=nu))
    t975 = float(stats.t.ppf(0.975, df=nu))
    f975 = float(stats.t.pdf(t975, df=nu))
    true_var95 = scale * t95
    true_es975 = scale * (f975 / 0.025) * ((nu + t975 ** 2) / (nu - 1.0))
    assert abs(fc.var_1d_95 - true_var95) / true_var95 < 0.05
    assert abs(fc.es_1d_975 - true_es975) / true_es975 < 0.05


def test_3_ewma_recursion_by_hand():
    r = np.array([0.01, -0.02, 0.015, -0.005, 0.02])
    lam = 0.94
    sig = ewma_next_day_sigma(r, lam=lam, init_window=2)
    # At i=1 (init_window=2): var of r[:2]
    v = float(np.var(r[:2], ddof=1))
    assert abs(sig[1] - math.sqrt(v)) < 1e-12
    for i in range(2, 5):
        v = lam * v + (1.0 - lam) * (r[i] ** 2)
        assert abs(sig[i] - math.sqrt(v)) < 1e-12


def test_4_garch_matches_arch_library_forecast():
    p_rets = pd.read_parquet(ROOT / "data" / "processed" / "portfolio_returns_full.parquet")
    hist = p_rets["P1"].loc[:"2021-06-15"].values[-1000:]
    am = arch_model(hist * 100.0, mean="Zero", vol="Garch", p=1, o=0, q=1, dist="t")
    res = am.fit(disp="off", show_warning=False)
    v_next = float(res.forecast(horizon=1, reindex=False).variance.values[-1, 0])
    sig1 = math.sqrt(v_next) / 100.0
    nu = float(res.params["nu"])
    from scipy import stats
    expected_var95 = sig1 * math.sqrt((nu - 2.0) / nu) * float(stats.t.ppf(0.95, df=nu))

    b3_fb = forecast_b3(0.01, 0.03, np.random.default_rng(1), n_sim=500)
    b4a, _ = forecast_b4a_and_b5(hist, 0.03, b3_fb, np.random.default_rng(2), np.random.default_rng(3), n_sim=1000)
    assert abs(b4a.var_1d_95 - expected_var95) / expected_var95 < 1e-4


def test_5_saved_continuous_baselines_complete_coherent_and_native():
    path = ROOT / "results" / "forecasts" / "baselines_full.parquet"
    if not path.exists():
        return
    df = pd.read_parquet(path)
    expected_methods = {"B1", "B2a", "B2b", "B3", "B4a", "B4b", "B5", "B6", "B_HAR"}
    assert set(df["method"].unique()) == expected_methods
    assert df["forecast_date"].min() <= "2019-06-05"
    assert df["forecast_date"].max() >= "2026-12-14"
    # Zero ES < VaR violations
    assert (df["es_1d_975"] >= df["var_1d_975"] - 1e-12).all()
    assert (df["es_10d_975"] >= df["var_10d_975"] - 1e-12).all()
    # Distinct p_drawdown_10d per method (not shared!)
    sample = df[(df["portfolio"] == "P1") & (df["forecast_date"] == "2021-06-15")]
    assert sample["p_drawdown_10d"].nunique() >= 4
