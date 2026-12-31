"""Reusable standard risk baselines (B1, B2a, B2b, B3, B4a, B5, B6, B_HAR) and P1-P8 portfolio builder.

Used in Stage 3 strictly on development-window data (never post-cutoff) for real-data
power/MDE estimation, and reused directly in Stage 7.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats


@dataclass
class BaselineForecast:
    var_1d_95: float
    var_1d_975: float
    es_1d_975: float
    var_10d_95: float
    sigma_10d: float


@dataclass
class GarchState:
    omega: float
    alpha: float
    beta: float
    nu: float
    var_pct: float
    std_res: np.ndarray


def derived_seed(label: str, master_seed: str = "20261230") -> int:
    digest = hashlib.sha256(f"{master_seed}|{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def build_portfolios(
    prices: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    portfolio_ids: tuple[str, ...] = ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"),
    master_seed: str = "20261230",
) -> tuple[dict[str, pd.Series], dict[str, dict[str, float]]]:
    """Compute daily simple portfolio returns with drifting weights between rebalances (C.4)."""
    rets = prices.pct_change().dropna(how="all")
    cols = list(prices.columns)
    n_assets = len(cols)
    rebal_set = set(rebalance_dates)

    # Fixed Dirichlet(1,...,1) weights for P7 and P8 (C.4)
    rand_weights: dict[str, np.ndarray] = {}
    for pid in ("P7", "P8"):
        if pid in portfolio_ids:
            rng = np.random.default_rng(derived_seed(pid, master_seed))
            rand_weights[pid] = rng.dirichlet(np.ones(n_assets))

    def target_weights(pid: str, dt: pd.Timestamp) -> np.ndarray:
        w = np.zeros(n_assets, dtype=float)
        if pid == "P1":
            w[:] = 1.0 / n_assets
        elif pid == "P2":
            w[cols.index("SPY")] = 0.60
            w[cols.index("IEF")] = 0.40
        elif pid == "P3":
            hist = rets.loc[:dt].tail(60)
            if len(hist) < 60:
                w[:] = 1.0 / n_assets
                return w
            sig = hist.std(ddof=1).replace(0.0, np.nan).fillna(hist.std(ddof=1).median())
            inv = 1.0 / sig.values
            w = inv / inv.sum()
        elif pid == "P4":
            w[cols.index("XLK")] = 0.50
            w[cols.index("QQQ")] = 0.25
            w[cols.index("SPY")] = 0.25
        elif pid == "P5":
            w[cols.index("BTC-USD")] = 0.40
            w[cols.index("ETH-USD")] = 0.20
            w[cols.index("SPY")] = 0.25
            w[cols.index("IEF")] = 0.15
        elif pid == "P6":
            w[cols.index("SPY")] = 0.20
            w[cols.index("IEF")] = 0.30
            w[cols.index("TLT")] = 0.30
            w[cols.index("LQD")] = 0.20
        elif pid in ("P7", "P8"):
            w = rand_weights[pid].copy()
        else:
            raise ValueError(f"Unsupported portfolio id: {pid}")
        return w

    out: dict[str, pd.Series] = {}
    meta_w: dict[str, dict[str, float]] = {}
    dates = rets.index
    for pid in portfolio_ids:
        # P3 starts with equal weights until 60 daily returns exist (no look-ahead).
        w = target_weights(pid, dates[0] if pid == "P3" else dates[min(60, len(dates) - 1)])
        if pid in ("P7", "P8"):
            meta_w[pid] = {c: round(float(v), 4) for c, v in zip(cols, w)}
        p_rets = np.zeros(len(dates), dtype=float)
        vals = rets.values
        for i, dt in enumerate(dates):
            r_day = vals[i]
            pr = float(np.dot(w, r_day))
            p_rets[i] = pr
            denom = 1.0 + pr
            if denom > 0:
                w = w * (1.0 + r_day) / denom
            if dt in rebal_set:
                w = target_weights(pid, dt)
        out[pid] = pd.Series(p_rets, index=dates, name=pid)
    return out, meta_w


def compute_forward_targets(p_ret: pd.Series) -> pd.DataFrame:
    """For each date t, compute 1-day loss, 10-day simple return/loss, 10-day drawdown, and summed RV."""
    r = p_ret.values
    n = len(r)
    l1 = np.full(n, np.nan)
    r10 = np.full(n, np.nan)
    l10 = np.full(n, np.nan)
    d10 = np.full(n, np.nan)
    rv10_sum = np.full(n, np.nan)
    for i in range(n - 1):
        l1[i] = -r[i + 1]
    for i in range(n - 10):
        seg = r[i + 1 : i + 11]
        path = np.cumprod(1.0 + seg)
        r10[i] = path[-1] - 1.0
        l10[i] = -r10[i]
        d10[i] = 1.0 - float(np.min(path))
        rv10_sum[i] = float(np.sum(seg ** 2))
    return pd.DataFrame(
        {"loss_1d": l1, "ret_10d": r10, "loss_10d": l10, "dd_10d": d10, "rv10_sum": rv10_sum},
        index=p_ret.index,
    )


def _empirical_var_es(losses: np.ndarray, level: float) -> tuple[float, float]:
    losses = np.sort(np.asarray(losses, dtype=float))
    var = float(np.quantile(losses, level, method="linear"))
    tail = losses[losses >= var]
    es = float(np.mean(tail)) if len(tail) > 0 else var
    return var, max(es, var, 1e-6)


def forecast_b1_hs(hist_rets: np.ndarray, window: int = 500) -> BaselineForecast:
    r = hist_rets[-min(len(hist_rets), window):]
    l1 = -r
    var95, _ = _empirical_var_es(l1, 0.95)
    var975, es975 = _empirical_var_es(l1, 0.975)
    if len(r) >= 20:
        c = np.cumprod(1.0 + r)
        r10 = c[10:] / c[:-10] - 1.0
        var10_95, _ = _empirical_var_es(-r10, 0.95)
        sig10 = float(np.std(r10, ddof=1))
    else:
        var10_95 = var95 * math.sqrt(10.0)
        sig10 = float(np.std(r, ddof=1)) * math.sqrt(10.0)
    return BaselineForecast(var95, var975, es975, var10_95, max(sig10, 1e-6))


def forecast_b2a_normal(hist_rets: np.ndarray, window: int = 500) -> BaselineForecast:
    r = hist_rets[-min(len(hist_rets), window):]
    mu = float(np.mean(r))
    sig = max(float(np.std(r, ddof=1)), 1e-6)
    z95 = stats.norm.ppf(0.95)
    z975 = stats.norm.ppf(0.975)
    es_mult = stats.norm.pdf(z975) / 0.025
    s10 = sig * math.sqrt(10.0)
    return BaselineForecast(
        var_1d_95=float(z95 * sig - mu),
        var_1d_975=float(z975 * sig - mu),
        es_1d_975=float(max(es_mult * sig - mu, z975 * sig - mu, 1e-6)),
        var_10d_95=float(z95 * s10 - 10.0 * mu),
        sigma_10d=float(max(s10, 1e-6)),
    )


def forecast_b2b_student_t(hist_rets: np.ndarray, window: int = 500) -> BaselineForecast:
    r = hist_rets[-min(len(hist_rets), window):]
    try:
        df, loc, scale = stats.t.fit(r)
        df = float(np.clip(df, 2.2, 60.0))
        scale = max(float(scale), 1e-6)
        loc = float(loc)
        q95 = float(stats.t.ppf(0.95, df=df))
        q975 = float(stats.t.ppf(0.975, df=df))
        es_raw = float((stats.t.pdf(q975, df=df) / 0.025) * ((df + q975 ** 2) / (df - 1.0)))
        sig1 = scale * math.sqrt(df / (df - 2.0))
        s10 = sig1 * math.sqrt(10.0)
        return BaselineForecast(
            var_1d_95=float(q95 * scale - loc),
            var_1d_975=float(q975 * scale - loc),
            es_1d_975=float(max(es_raw * scale - loc, q975 * scale - loc, 1e-6)),
            var_10d_95=float(q95 * scale * math.sqrt(10.0) - 10.0 * loc),
            sigma_10d=float(max(s10, 1e-6)),
        )
    except Exception:
        return forecast_b2a_normal(hist_rets, window)


def compute_ewma_series(p_ret: pd.Series, lam: float = 0.94, init_window: int = 60) -> pd.Series:
    r = p_ret.values
    var_s = np.zeros(len(r), dtype=float)
    init_v = float(np.var(r[:init_window], ddof=1))
    var_s[:init_window] = init_v
    v = init_v
    for i in range(init_window, len(r)):
        v = lam * v + (1.0 - lam) * (r[i] ** 2)
        var_s[i] = v
    return pd.Series(np.sqrt(np.maximum(var_s, 1e-12)), index=p_ret.index)


def forecast_b3_ewma(sigma_1d: float) -> BaselineForecast:
    z95 = stats.norm.ppf(0.95)
    z975 = stats.norm.ppf(0.975)
    es_mult = stats.norm.pdf(z975) / 0.025
    s10 = sigma_1d * math.sqrt(10.0)
    return BaselineForecast(
        var_1d_95=float(z95 * sigma_1d),
        var_1d_975=float(z975 * sigma_1d),
        es_1d_975=float(es_mult * sigma_1d),
        var_10d_95=float(z95 * s10),
        sigma_10d=float(max(s10, 1e-6)),
    )


def fit_garch_t_state(hist_rets: np.ndarray, window: int = 1000) -> GarchState | None:
    """Fit GARCH(1,1)-t parameters and state on last <=1000 daily returns."""
    r = hist_rets[-min(len(hist_rets), window):]
    r_pct = r * 100.0
    try:
        am = arch_model(r_pct, mean="Zero", vol="Garch", p=1, q=1, dist="t", rescale=False)
        res = am.fit(disp="off", show_warning=False)
        omega = max(float(res.params["omega"]), 1e-8)
        alpha = max(float(res.params["alpha[1]"]), 0.0)
        beta = max(float(res.params["beta[1]"]), 0.0)
        nu = float(np.clip(res.params["nu"], 2.2, 60.0))
        cond_vol = np.asarray(res.conditional_volatility, dtype=float)
        last_var = float(cond_vol[-1] ** 2)
        next_var = max(omega + alpha * (r_pct[-1] ** 2) + beta * last_var, 1e-8)
        std_res = r_pct / np.maximum(cond_vol, 1e-8)
        return GarchState(omega=omega, alpha=alpha, beta=beta, nu=nu, var_pct=next_var, std_res=std_res)
    except Exception:
        return None


def step_garch_state(state: GarchState, realized_ret: float) -> GarchState:
    """Propagate the true GARCH(1,1) conditional variance recursion forward by 1 trading day."""
    r_pct = realized_ret * 100.0
    next_var = max(state.omega + state.alpha * (r_pct ** 2) + state.beta * state.var_pct, 1e-8)
    return GarchState(
        omega=state.omega,
        alpha=state.alpha,
        beta=state.beta,
        nu=state.nu,
        var_pct=next_var,
        std_res=state.std_res,
    )


def forecasts_from_garch_state(
    state: GarchState,
    rng: np.random.Generator,
    n_sim: int = 500,
) -> tuple[BaselineForecast, BaselineForecast]:
    """Compute B4a (GARCH-t) and B5 (FHS) forecasts from current GarchState."""
    sig1 = math.sqrt(state.var_pct) / 100.0
    nu = state.nu
    scale_factor = math.sqrt((nu - 2.0) / nu)
    t95 = float(stats.t.ppf(0.95, df=nu) * scale_factor)
    t975 = float(stats.t.ppf(0.975, df=nu) * scale_factor)
    q_raw = float(stats.t.ppf(0.975, df=nu))
    es_mult = float((stats.t.pdf(q_raw, df=nu) / 0.025) * ((nu + q_raw ** 2) / (nu - 1.0)) * scale_factor)

    # 10-day GARCH-t simulation
    vp = np.full(n_sim, state.var_pct)
    cum = np.ones(n_sim)
    for _ in range(10):
        z = stats.t.rvs(df=nu, size=n_sim, random_state=rng) * scale_factor
        eps = np.sqrt(np.maximum(vp, 1e-8)) * z
        cum *= 1.0 + eps / 100.0
        vp = state.omega + state.alpha * (eps ** 2) + state.beta * vp
    r10_g = cum - 1.0
    var10_95_g, _ = _empirical_var_es(-r10_g, 0.95)
    b4a = BaselineForecast(
        var_1d_95=t95 * sig1,
        var_1d_975=t975 * sig1,
        es_1d_975=max(es_mult * sig1, t975 * sig1, 1e-6),
        var_10d_95=var10_95_g,
        sigma_10d=max(float(np.std(r10_g, ddof=1)), 1e-6),
    )

    # B5: Filtered Historical Simulation
    q95_z, _ = _empirical_var_es(-state.std_res, 0.95)
    q975_z, es975_z = _empirical_var_es(-state.std_res, 0.975)
    vpf = np.full(n_sim, state.var_pct)
    cumf = np.ones(n_sim)
    draws = rng.integers(0, len(state.std_res), size=(10, n_sim))
    for k in range(10):
        z = state.std_res[draws[k]]
        eps = np.sqrt(np.maximum(vpf, 1e-8)) * z
        cumf *= 1.0 + eps / 100.0
        vpf = state.omega + state.alpha * (eps ** 2) + state.beta * vpf
    r10_f = cumf - 1.0
    var10_95_f, _ = _empirical_var_es(-r10_f, 0.95)
    b5 = BaselineForecast(
        var_1d_95=q95_z * sig1,
        var_1d_975=q975_z * sig1,
        es_1d_975=max(es975_z * sig1, q975_z * sig1, 1e-6),
        var_10d_95=var10_95_f,
        sigma_10d=max(float(np.std(r10_f, ddof=1)), 1e-6),
    )
    return b4a, b5


def forecast_har_vol(hist_rets: np.ndarray, window: int = 500) -> BaselineForecast:
    """Corsi (2009) HAR-type daily volatility baseline with empirical standardized tail quantiles."""
    r = hist_rets[-min(len(hist_rets), window):]
    abs_r = np.abs(r)
    if len(r) < 80:
        return forecast_b3_ewma(float(np.std(r, ddof=1)))
    eps = 1e-6
    y = np.log(abs_r[22:] + eps)
    x1 = np.log(abs_r[21:-1] + eps)
    c5 = np.convolve(abs_r, np.ones(5) / 5.0, mode="valid")
    c22 = np.convolve(abs_r, np.ones(22) / 22.0, mode="valid")
    x5 = np.log(c5[17:-1] + eps)
    x22 = np.log(c22[:-1] + eps)
    X = np.column_stack([np.ones(len(y)), x1, x5, x22])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    x_next = np.array([
        1.0,
        math.log(abs_r[-1] + eps),
        math.log(float(np.mean(abs_r[-5:])) + eps),
        math.log(float(np.mean(abs_r[-22:])) + eps),
    ])
    pred_abs = math.exp(float(np.dot(coef, x_next)))
    fitted_abs = np.exp(X @ coef)
    scale = float(np.std(r[22:] / np.maximum(fitted_abs, 1e-6), ddof=1))
    sig1 = max(pred_abs * scale, 1e-6)
    std_res = r[22:] / np.maximum(fitted_abs * scale, 1e-6)
    q95, _ = _empirical_var_es(-std_res, 0.95)
    q975, es975 = _empirical_var_es(-std_res, 0.975)
    s10 = sig1 * math.sqrt(10.0)
    return BaselineForecast(
        var_1d_95=q95 * sig1,
        var_1d_975=q975 * sig1,
        es_1d_975=max(es975 * sig1, q975 * sig1, 1e-6),
        var_10d_95=q95 * s10,
        sigma_10d=max(s10, 1e-6),
    )


def forecast_b6_ensemble(members: list[BaselineForecast]) -> BaselineForecast:
    """B6 simple arithmetic average ensemble across B1, B2a, B2b, B3, B4a, B5."""
    return BaselineForecast(
        var_1d_95=float(np.mean([m.var_1d_95 for m in members])),
        var_1d_975=float(np.mean([m.var_1d_975 for m in members])),
        es_1d_975=float(np.mean([m.es_1d_975 for m in members])),
        var_10d_95=float(np.mean([m.var_10d_95 for m in members])),
        sigma_10d=float(np.mean([m.sigma_10d for m in members])),
    )
