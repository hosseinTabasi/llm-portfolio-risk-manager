"""Faithful Stage 7 & Part J implementation of candidate standard risk models:
B1 (HS), B2a (Normal), B2b (Student-t), B3 (EWMA), B4a (GARCH(1,1)-t),
B4b (GJR-GARCH(1,1)-t), B5 (FHS), B6 (Equal-weight ensemble of B1..B5), and B_HAR.

Every one of the 10 C.11 outputs (var_1d_95, var_1d_99, var_1d_975, var_10d_95,
var_10d_99, var_10d_975, es_1d_975, es_10d_975, vol_10d, p_drawdown_10d) is
computed natively from each method itself:
- Exact J.3 fractional-weighted empirical ES for historical & simulated distributions.
- Exact J.4 Normal and Student-t analytical 1-day formulas.
- Exact J.5 EWMA recursion (sigma2_{t+1} = lam * sigma2_t + (1 - lam) * r_t^2).
- Daily GARCH(1,1)-t and GJR-GARCH(1,1)-t refits on every forecast date, using
  day t+1 conditional variance, retry with Powell on convergence failure, and
  flagged EWMA fallback (never silent).
- 10,000 simulated 10-day paths per method using C.9 derived seeds.
- Continuous daily forecasts across 2019-06-03..2026-12-14 so trailing performance
  history is available before every evaluation window.
- Parallelized across 8 CPU cores; prints ONLY structural metadata (never post-cutoff scores).
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

from src.models.baselines import derived_seed

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
OUT_DIR = ROOT / "results" / "forecasts"

N_SIM = 10_000
CONTINUOUS_START = "2019-06-03"  # ~145 trading days before Dev start (2020-01-02)


@dataclass
class FullForecast:
    var_1d_95: float
    var_1d_99: float
    var_1d_975: float
    var_10d_95: float
    var_10d_99: float
    var_10d_975: float
    es_1d_975: float
    es_10d_975: float
    vol_10d: float
    p_drawdown_10d: float
    fallback_flag: str = ""


def empirical_var_es_j3(losses: np.ndarray, level: float) -> tuple[float, float]:
    """Exact J.3 empirical quantile (linear) and fractional-weighted Expected Shortfall."""
    s = np.sort(np.asarray(losses, dtype=float))
    n = len(s)
    var = float(np.quantile(s, level, method="linear"))
    k = level * n
    k_ceil = int(math.ceil(k))
    # 1-indexed formula in J.3: L_(i) for i > ceil(k) -> 0-indexed s[k_ceil:]
    tail_sum = float(np.sum(s[k_ceil:])) if k_ceil < n else 0.0
    frac_term = (k_ceil - k) * float(s[min(k_ceil - 1, n - 1)]) if k_ceil >= 1 else 0.0
    es = (tail_sum + frac_term) / max((1.0 - level) * n, 1e-12)
    es = max(es, var)
    return var, es


def _sim_10d_summary(
    r_paths: np.ndarray,
    theta_p: float,
) -> tuple[float, float, float, float, float, float]:
    """Given (10, n_sim) daily simple return paths, compute 10d VaR 95/97.5/99, ES 97.5, vol_10d, p_dd."""
    cum = np.cumprod(1.0 + r_paths, axis=0)
    r10 = cum[-1] - 1.0
    losses10 = -r10
    v95, _ = empirical_var_es_j3(losses10, 0.95)
    v975, es975 = empirical_var_es_j3(losses10, 0.975)
    v99, _ = empirical_var_es_j3(losses10, 0.99)
    vol10 = float(np.std(r10, ddof=1))
    min_path = np.min(cum, axis=0)
    dd = 1.0 - min_path
    p_dd = float(np.mean(dd > theta_p))
    return v95, v99, v975, es975, vol10, p_dd


def forecast_b1(hist: np.ndarray, theta_p: float, window: int = 500) -> FullForecast:
    x = hist[-window:] if len(hist) >= 250 else hist
    losses1 = -x
    v1_95, _ = empirical_var_es_j3(losses1, 0.95)
    v1_975, es1_975 = empirical_var_es_j3(losses1, 0.975)
    v1_99, _ = empirical_var_es_j3(losses1, 0.99)

    # Overlapping 10-day windows from the same historical slice (J.3 / Stage 7)
    n = len(x)
    r10 = np.empty(n - 9, dtype=float)
    dd10 = np.empty(n - 9, dtype=float)
    for i in range(n - 9):
        path = np.cumprod(1.0 + x[i : i + 10])
        r10[i] = path[-1] - 1.0
        dd10[i] = 1.0 - float(np.min(path))
    losses10 = -r10
    v10_95, _ = empirical_var_es_j3(losses10, 0.95)
    v10_975, es10_975 = empirical_var_es_j3(losses10, 0.975)
    v10_99, _ = empirical_var_es_j3(losses10, 0.99)
    vol10 = float(np.std(r10, ddof=1))
    p_dd = float(np.mean(dd10 > theta_p))
    return FullForecast(v1_95, v1_99, v1_975, v10_95, v10_99, v10_975, es1_975, es10_975, vol10, p_dd)


def forecast_b2a(hist: np.ndarray, theta_p: float, rng: np.random.Generator, window: int = 500, n_sim: int = N_SIM) -> FullForecast:
    x = hist[-window:]
    mu = float(np.mean(x))
    sig = max(float(np.std(x, ddof=1)), 1e-8)
    z95 = float(stats.norm.ppf(0.95))
    z975 = float(stats.norm.ppf(0.975))
    z99 = float(stats.norm.ppf(0.99))
    es_fac = float(stats.norm.pdf(z975) / 0.025)
    v1_95 = -mu + sig * z95
    v1_975 = -mu + sig * z975
    v1_99 = -mu + sig * z99
    es1_975 = -mu + sig * es_fac

    # 10-day paths from fitted normal N(mu, sig) for 10d VaR/ES/vol/drawdown
    r_paths = np.clip(rng.normal(mu, sig, size=(10, n_sim)), -0.99, 5.0)
    v10_95, v10_99, v10_975, es10_975, vol10, p_dd = _sim_10d_summary(r_paths, theta_p)
    return FullForecast(v1_95, v1_99, v1_975, v10_95, v10_99, v10_975, es1_975, es10_975, vol10, p_dd)


def forecast_b2b(hist: np.ndarray, theta_p: float, rng: np.random.Generator, window: int = 500, n_sim: int = N_SIM) -> FullForecast:
    x = hist[-window:]
    try:
        nu, mu, s = stats.t.fit(x)
        nu = float(max(nu, 2.2))
        s = float(max(s, 1e-8))
        mu = float(mu)
        fb = ""
    except Exception:
        mu = float(np.mean(x))
        sig = max(float(np.std(x, ddof=1)), 1e-8)
        nu = 10.0
        s = sig * math.sqrt((nu - 2.0) / nu)
        fb = "t_fit_fallback"

    # Exact J.4 Student-t formulas with scale s
    t95 = float(stats.t.ppf(0.95, df=nu))
    t975 = float(stats.t.ppf(0.975, df=nu))
    t99 = float(stats.t.ppf(0.99, df=nu))
    f975 = float(stats.t.pdf(t975, df=nu))
    v1_95 = -mu + s * t95
    v1_975 = -mu + s * t975
    v1_99 = -mu + s * t99
    es1_975 = -mu + s * (f975 / 0.025) * ((nu + t975 ** 2) / (nu - 1.0))

    r_paths = np.clip(mu + s * rng.standard_t(df=nu, size=(10, n_sim)), -0.99, 5.0)
    v10_95, v10_99, v10_975, es10_975, vol10, p_dd = _sim_10d_summary(r_paths, theta_p)
    return FullForecast(v1_95, v1_99, v1_975, v10_95, v10_99, v10_975, es1_975, es10_975, vol10, p_dd, fb)


def ewma_next_day_sigma(rets: np.ndarray, lam: float = 0.94, init_window: int = 60) -> np.ndarray:
    """Exact J.5 EWMA recursion: out[t] = sigma_{t+1} using returns strictly up to r_t."""
    n = len(rets)
    out = np.empty(n, dtype=float)
    v = float(np.var(rets[:init_window], ddof=1))
    for i in range(n):
        if i < init_window:
            v = float(np.var(rets[: max(i + 1, 2)], ddof=1)) if i > 0 else v
        else:
            v = lam * v + (1.0 - lam) * (float(rets[i]) ** 2)
        out[i] = math.sqrt(max(v, 1e-12))
    return out


def forecast_b3(sigma_next: float, theta_p: float, rng: np.random.Generator, n_sim: int = N_SIM) -> FullForecast:
    sig = max(float(sigma_next), 1e-8)
    z95 = float(stats.norm.ppf(0.95))
    z975 = float(stats.norm.ppf(0.975))
    z99 = float(stats.norm.ppf(0.99))
    es_fac = float(stats.norm.pdf(z975) / 0.025)
    s10 = sig * math.sqrt(10.0)
    r_paths = np.clip(rng.normal(0.0, sig, size=(10, n_sim)), -0.99, 5.0)
    cum = np.cumprod(1.0 + r_paths, axis=0)
    p_dd = float(np.mean((1.0 - np.min(cum, axis=0)) > theta_p))
    return FullForecast(
        var_1d_95=sig * z95, var_1d_99=sig * z99, var_1d_975=sig * z975,
        var_10d_95=s10 * z95, var_10d_99=s10 * z99, var_10d_975=s10 * z975,
        es_1d_975=sig * es_fac, es_10d_975=s10 * es_fac, vol_10d=s10, p_drawdown_10d=p_dd,
    )


def _fit_arch_with_retry(x_pct: np.ndarray, o_term: int):
    """Fit GARCH(1,1)-t (o=0) or GJR-GARCH(1,1)-t (o=1); retry once with Powell on failure."""
    am = arch_model(x_pct, mean="Zero", vol="Garch", p=1, o=o_term, q=1, dist="t")
    for method in ("SLSQP", "Powell"):
        try:
            res = am.fit(disp="off", show_warning=False, options={"maxiter": 300}) if method == "SLSQP" else am.fit(disp="off", show_warning=False, update_freq=0, options={"maxiter": 500})
            if res.convergence_flag == 0 and np.all(np.isfinite(res.params.values)):
                return res
        except Exception:
            continue
    return None


def forecast_b4a_and_b5(
    hist: np.ndarray,
    theta_p: float,
    b3_fallback: FullForecast,
    rng_garch: np.random.Generator,
    rng_fhs: np.random.Generator,
    window: int = 1000,
    n_sim: int = N_SIM,
) -> tuple[FullForecast, FullForecast]:
    x = hist[-window:] if len(hist) >= 500 else hist
    x_pct = x * 100.0
    res = _fit_arch_with_retry(x_pct, o_term=0)
    if res is None:
        fb4 = FullForecast(**{**asdict(b3_fallback), "fallback_flag": "garch_fallback_ewma"})
        fb5 = FullForecast(**{**asdict(b3_fallback), "fallback_flag": "fhs_fallback_ewma"})
        return fb4, fb5

    p = res.params
    omega = float(p["omega"])
    alpha = float(p["alpha[1]"])
    beta = float(p["beta[1]"])
    nu = max(2.2, float(p["nu"]))
    # True day t+1 conditional variance from arch forecast(horizon=1)
    v_next_pct = max(float(res.forecast(horizon=1, reindex=False).variance.values[-1, 0]), 1e-8)
    sig1 = math.sqrt(v_next_pct) / 100.0

    # B4a 1-day exact J.4 Student-t (arch uses unit-variance t -> scale s = sig1 * sqrt((nu-2)/nu))
    sf = math.sqrt((nu - 2.0) / nu)
    s = sig1 * sf
    t95 = float(stats.t.ppf(0.95, df=nu))
    t975 = float(stats.t.ppf(0.975, df=nu))
    t99 = float(stats.t.ppf(0.99, df=nu))
    f975 = float(stats.t.pdf(t975, df=nu))
    v1_95 = s * t95
    v1_975 = s * t975
    v1_99 = s * t99
    es1_975 = s * (f975 / 0.025) * ((nu + t975 ** 2) / (nu - 1.0))

    # B4a 10,000 simulated 10-day paths updating GARCH variance along each path
    vp = np.full(n_sim, v_next_pct, dtype=float)
    r_paths = np.empty((10, n_sim), dtype=float)
    z_all = rng_garch.standard_t(df=nu, size=(10, n_sim)) * sf
    for d in range(10):
        rp = np.sqrt(vp) * z_all[d]
        r_paths[d] = np.clip(rp / 100.0, -0.99, 5.0)
        vp = np.maximum(omega + alpha * (rp ** 2) + beta * vp, 1e-8)
    v10_95, v10_99, v10_975, es10_975, vol10, p_dd = _sim_10d_summary(r_paths, theta_p)
    b4a = FullForecast(v1_95, v1_99, v1_975, v10_95, v10_99, v10_975, es1_975, es10_975, vol10, p_dd)

    # B5 Filtered Historical Simulation (J.6) using standardized residuals
    std_res = np.asarray(res.std_resid, dtype=float)
    std_res = std_res[np.isfinite(std_res)]
    fhs_losses1 = -(sig1 * std_res)
    f5_v1_95, _ = empirical_var_es_j3(fhs_losses1, 0.95)
    f5_v1_975, f5_es1 = empirical_var_es_j3(fhs_losses1, 0.975)
    f5_v1_99, _ = empirical_var_es_j3(fhs_losses1, 0.99)

    vp5 = np.full(n_sim, v_next_pct, dtype=float)
    r_paths5 = np.empty((10, n_sim), dtype=float)
    idx_draw = rng_fhs.integers(0, len(std_res), size=(10, n_sim))
    for d in range(10):
        rp = np.sqrt(vp5) * std_res[idx_draw[d]]
        r_paths5[d] = np.clip(rp / 100.0, -0.99, 5.0)
        vp5 = np.maximum(omega + alpha * (rp ** 2) + beta * vp5, 1e-8)
    f5_10_95, f5_10_99, f5_10_975, f5_es10, f5_vol10, f5_pdd = _sim_10d_summary(r_paths5, theta_p)
    b5 = FullForecast(f5_v1_95, f5_v1_99, f5_v1_975, f5_10_95, f5_10_99, f5_10_975, f5_es1, f5_es10, f5_vol10, f5_pdd)
    return b4a, b5


def forecast_b4b(
    hist: np.ndarray,
    theta_p: float,
    b3_fallback: FullForecast,
    rng: np.random.Generator,
    window: int = 1000,
    n_sim: int = N_SIM,
) -> FullForecast:
    x = hist[-window:] if len(hist) >= 500 else hist
    x_pct = x * 100.0
    res = _fit_arch_with_retry(x_pct, o_term=1)
    if res is None:
        return FullForecast(**{**asdict(b3_fallback), "fallback_flag": "gjr_fallback_ewma"})

    p = res.params
    omega = float(p["omega"])
    alpha = float(p["alpha[1]"])
    gamma = float(p["gamma[1]"])
    beta = float(p["beta[1]"])
    nu = max(2.2, float(p["nu"]))
    # True day t+1 conditional variance from arch forecast(horizon=1)
    v_next_pct = max(float(res.forecast(horizon=1, reindex=False).variance.values[-1, 0]), 1e-8)
    sig1 = math.sqrt(v_next_pct) / 100.0

    sf = math.sqrt((nu - 2.0) / nu)
    s = sig1 * sf
    t95 = float(stats.t.ppf(0.95, df=nu))
    t975 = float(stats.t.ppf(0.975, df=nu))
    t99 = float(stats.t.ppf(0.99, df=nu))
    f975 = float(stats.t.pdf(t975, df=nu))
    v1_95 = s * t95
    v1_975 = s * t975
    v1_99 = s * t99
    es1_975 = s * (f975 / 0.025) * ((nu + t975 ** 2) / (nu - 1.0))

    vp = np.full(n_sim, v_next_pct, dtype=float)
    r_paths = np.empty((10, n_sim), dtype=float)
    z_all = rng.standard_t(df=nu, size=(10, n_sim)) * sf
    for d in range(10):
        rp = np.sqrt(vp) * z_all[d]
        r_paths[d] = np.clip(rp / 100.0, -0.99, 5.0)
        ind = (rp < 0.0).astype(float)
        vp = np.maximum(omega + (alpha + gamma * ind) * (rp ** 2) + beta * vp, 1e-8)
    v10_95, v10_99, v10_975, es10_975, vol10, p_dd = _sim_10d_summary(r_paths, theta_p)
    return FullForecast(v1_95, v1_99, v1_975, v10_95, v10_99, v10_975, es1_975, es10_975, vol10, p_dd)


def forecast_b_har(hist: np.ndarray, theta_p: float, rng: np.random.Generator, window: int = 500, n_sim: int = N_SIM) -> FullForecast:
    """Corsi (2009) HAR-RV volatility model with native 1d/10d VaR, ES, vol, and p_drawdown."""
    x = hist[-window:]
    rv = x ** 2
    n = len(rv)
    if n < 60:
        sig1 = max(float(np.std(x, ddof=1)), 1e-8)
    else:
        rv_d = rv[21:-1]
        rv_w = np.array([np.mean(rv[i - 4 : i + 1]) for i in range(21, n - 1)])
        rv_m = np.array([np.mean(rv[i - 21 : i + 1]) for i in range(21, n - 1)])
        y = rv[22:]
        X = np.column_stack([np.ones(len(y)), rv_d, rv_w, rv_m])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        x_now = np.array([1.0, rv[-1], float(np.mean(rv[-5:])), float(np.mean(rv[-22:]))])
        pred_var = float(x_now @ coef)
        if not math.isfinite(pred_var) or pred_var <= 1e-12:
            pred_var = float(np.var(x[-60:], ddof=1))
        sig1 = math.sqrt(max(pred_var, 1e-12))

    z95 = float(stats.norm.ppf(0.95))
    z975 = float(stats.norm.ppf(0.975))
    z99 = float(stats.norm.ppf(0.99))
    es_fac = float(stats.norm.pdf(z975) / 0.025)
    r_paths = np.clip(rng.normal(0.0, sig1, size=(10, n_sim)), -0.99, 5.0)
    v10_95, v10_99, v10_975, es10_975, vol10, p_dd = _sim_10d_summary(r_paths, theta_p)
    return FullForecast(sig1 * z95, sig1 * z99, sig1 * z975, v10_95, v10_99, v10_975, sig1 * es_fac, es10_975, vol10, p_dd)


def forecast_b6(members: list[FullForecast]) -> FullForecast:
    """Exact Stage 7 B6: arithmetic mean of B1, B2a, B2b, B3, B4a, B4b, B5 for each output."""
    fields = (
        "var_1d_95", "var_1d_99", "var_1d_975",
        "var_10d_95", "var_10d_99", "var_10d_975",
        "es_1d_975", "es_10d_975", "vol_10d", "p_drawdown_10d",
    )
    vals = {f: float(np.mean([getattr(m, f) for m in members])) for f in fields}
    return FullForecast(**vals)


def _window_label(ds: str, win_meta: dict) -> str:
    if win_meta["dev_window"][0] <= ds <= win_meta["dev_window"][1]:
        return "dev"
    if win_meta["pre_window"][0] <= ds <= win_meta["pre_window"][1]:
        return "pre"
    if win_meta["post_window"][0] <= ds <= win_meta["post_window"][1]:
        return "post"
    return "continuous_history"


def _run_portfolio(args: tuple) -> tuple[str, list[dict], dict[str, int]]:
    pid, dates_str, arr, theta_p, win_meta = args
    ewma_sig = ewma_next_day_sigma(arr)
    last_date = win_meta["post_window"][1]
    rows: list[dict] = []
    fallbacks: dict[str, int] = {}

    for i, ds in enumerate(dates_str):
        if ds < CONTINUOUS_START or ds > last_date:
            continue
        hist = arr[: i + 1]
        if len(hist) < 250:
            continue

        rng_b2a = np.random.default_rng(derived_seed(f"B2a|{pid}|{ds}"))
        rng_b2b = np.random.default_rng(derived_seed(f"B2b|{pid}|{ds}"))
        rng_b3 = np.random.default_rng(derived_seed(f"B3|{pid}|{ds}"))
        rng_b4a = np.random.default_rng(derived_seed(f"B4a|{pid}|{ds}"))
        rng_b4b = np.random.default_rng(derived_seed(f"B4b|{pid}|{ds}"))
        rng_b5 = np.random.default_rng(derived_seed(f"B5|{pid}|{ds}"))
        rng_har = np.random.default_rng(derived_seed(f"B_HAR|{pid}|{ds}"))

        b1 = forecast_b1(hist, theta_p)
        b2a = forecast_b2a(hist, theta_p, rng_b2a)
        b2b = forecast_b2b(hist, theta_p, rng_b2b)
        b3 = forecast_b3(float(ewma_sig[i]), theta_p, rng_b3)
        b4a, b5 = forecast_b4a_and_b5(hist, theta_p, b3, rng_b4a, rng_b5)
        b4b = forecast_b4b(hist, theta_p, b3, rng_b4b)
        b6 = forecast_b6([b1, b2a, b2b, b3, b4a, b4b, b5])
        b_har = forecast_b_har(hist, theta_p, rng_har)

        wlab = _window_label(ds, win_meta)
        for mname, fc in [
            ("B1", b1), ("B2a", b2a), ("B2b", b2b), ("B3", b3),
            ("B4a", b4a), ("B4b", b4b), ("B5", b5), ("B6", b6), ("B_HAR", b_har),
        ]:
            if fc.fallback_flag:
                fallbacks[fc.fallback_flag] = fallbacks.get(fc.fallback_flag, 0) + 1
            d = asdict(fc)
            fb = d.pop("fallback_flag")
            rows.append({
                "run_id": "standard-baselines-v2",
                "experiment": "baselines",
                "method": mname,
                "model_key": None,
                "model_id_returned": None,
                "portfolio": pid,
                "forecast_date": ds,
                "window": wlab,
                "condition": "named",
                "repeat": 1,
                "status": "valid",
                "flags": [fb] if fb else [],
                **d,
            })
    return pid, rows, fallbacks


def main() -> None:
    t0 = time.perf_counter()
    p_rets = pd.read_parquet(PROC / "portfolio_returns_full.parquet")
    p_rets.index = pd.to_datetime(p_rets.index)
    th_df = pd.read_csv(ROOT / "configs" / "thresholds.csv")
    thetas = {r["portfolio"]: float(r["theta_p"]) for _, r in th_df.iterrows()}
    win_meta = json.loads((PROC / "windows_meta.json").read_text())

    dates_str = [d.strftime("%Y-%m-%d") for d in p_rets.index]
    tasks = [(pid, dates_str, p_rets[pid].values.copy(), thetas[pid], win_meta) for pid in p_rets.columns]

    all_rows: list[dict] = []
    all_fallbacks: dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_run_portfolio, t) for t in tasks]
        for f in as_completed(futs):
            pid, rows, fbs = f.result()
            all_rows.extend(rows)
            for k, v in fbs.items():
                all_fallbacks[k] = all_fallbacks.get(k, 0) + v

    df = pd.DataFrame(all_rows).sort_values(["portfolio", "forecast_date", "method"]).reset_index(drop=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_DIR / "baselines_full.parquet", index=False)

    # Save B6 anchors lookup
    b6_df = df[df["method"] == "B6"]
    fields = ["var_1d_95", "var_1d_99", "var_1d_975", "var_10d_95", "var_10d_99", "var_10d_975", "es_1d_975", "es_10d_975", "vol_10d", "p_drawdown_10d"]
    anchors = {
        f"{r['portfolio']}|{r['forecast_date']}": {k: float(r[k]) for k in fields}
        for _, r in b6_df.iterrows()
    }
    (OUT_DIR / "anchors_b6.json").write_text(json.dumps(anchors) + "\n")

    # Structural integrity checks only (NEVER post-cutoff loss scores!)
    es_lt_var = int(((df["es_1d_975"] < df["var_1d_975"] - 1e-12) | (df["es_10d_975"] < df["var_10d_975"] - 1e-12)).sum())
    v99_lt_v95 = int(((df["var_1d_99"] < df["var_1d_95"] - 1e-12) | (df["var_10d_99"] < df["var_10d_95"] - 1e-12)).sum())
    meta = {
        "rows": int(len(df)),
        "first_date": str(df["forecast_date"].min()),
        "last_date": str(df["forecast_date"].max()),
        "n_unique_dates": int(df["forecast_date"].nunique()),
        "methods": sorted(df["method"].unique().tolist()),
        "windows": df["window"].value_counts().to_dict(),
        "missing_numeric": int(df[fields].isna().sum().sum()),
        "es_lt_var_violations": es_lt_var,
        "var99_lt_var95_violations": v99_lt_v95,
        "fallbacks": all_fallbacks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (ROOT / "results" / "stats" / "baseline_build_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
