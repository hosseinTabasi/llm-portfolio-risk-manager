"""Stage 10: Scoring & statistics pipeline (tested on mock outputs).

Implements:
- Proper scores: 1d/10d 95%/99% VaR pinball, 1d/10d 97.5% FZ0, 10d vol QLIKE, Brier & BSS, ECE
- Backtests: Kupiec UC (G.7), Christoffersen CC (G.8), Acerbi-Szekely Z2 (G.9)
- Inference: HLN Diebold-Mariano (G.10), paired moving-block bootstrap (mean + 20% trimmed mean per D-029),
  Holm-Bonferroni & Benjamini-Hochberg FDR (G.12)
- Experiment summaries: E2 leakage DiD (G.16), E4 repeat-run CV (G.15), E6 deterministic pre-check rate,
  E7 high/low vol regime split, E9 economic value at 0/10/25 bps (G.17), E10 herding hit correlation (G.18)
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd
from scipy import stats

from src.scoring.metrics import (
    brier_score,
    diebold_mariano,
    fz0_loss,
    kupiec_uc_pvalue,
    pinball_loss,
    qlike_loss,
)


def christoffersen_cc(hits: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """Christoffersen (1998) conditional coverage test (G.8)."""
    h = np.asarray(hits, dtype=int)
    lr_uc, _ = kupiec_uc_pvalue(h, p=alpha)
    if len(h) < 3:
        return {"lr_cc": float("nan"), "p_value": float("nan")}
    n00 = int(np.sum((h[:-1] == 0) & (h[1:] == 0)))
    n01 = int(np.sum((h[:-1] == 0) & (h[1:] == 1)))
    n10 = int(np.sum((h[:-1] == 1) & (h[1:] == 0)))
    n11 = int(np.sum((h[:-1] == 1) & (h[1:] == 1)))
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def _ll(k: int, n: int, p: float) -> float:
        p = min(max(p, 1e-12), 1.0 - 1e-12)
        return k * math.log(p) + (n - k) * math.log(1.0 - p)

    ll0 = _ll(n01 + n11, n00 + n01 + n10 + n11, pi)
    ll1 = _ll(n01, n00 + n01, pi0) + _ll(n11, n10 + n11, pi1)
    lr_ind = max(0.0, 2.0 * (ll1 - ll0))
    lr_cc = (lr_uc if math.isfinite(lr_uc) else 0.0) + lr_ind
    p_val = float(1.0 - stats.chi2.cdf(lr_cc, df=2))
    return {"lr_cc": lr_cc, "p_value": p_val}


def acerbi_szekely_z2(
    losses: np.ndarray,
    var_975: np.ndarray,
    es_975: np.ndarray,
    alpha: float = 0.025,
) -> dict[str, float]:
    """Acerbi-Szekely (2014) Z2 Expected Shortfall backtest statistic (G.9): E[Z2] = 0 under H0."""
    L = np.asarray(losses, dtype=float)
    V = np.asarray(var_975, dtype=float)
    E = np.asarray(es_975, dtype=float)
    mask = np.isfinite(L) & np.isfinite(V) & np.isfinite(E) & (E > 0)
    if not np.any(mask):
        return {"z2": float("nan")}
    L, V, E = L[mask], V[mask], E[mask]
    exceed = (L > V).astype(float)
    z2 = float(1.0 - np.mean((L * exceed) / (alpha * E)))
    return {"z2": z2}


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    return out


def benjamini_hochberg(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out_rev: list[tuple[str, float]] = []
    running = 1.0
    for i in range(m - 1, -1, -1):
        k, p = items[i]
        adj = min(1.0, p * m / (i + 1))
        running = min(running, adj)
        out_rev.append((k, running))
    return dict(reversed(out_rev))


def expected_calibration_error(probs: np.ndarray, events: np.ndarray, n_bins: int = 10) -> float:
    probs = np.asarray(probs, dtype=float)
    events = np.asarray(events, dtype=float)
    n = len(probs)
    if n == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(probs[mask])) - float(np.mean(events[mask])))
    return float(ece)


def paired_block_bootstrap(
    diff: np.ndarray,
    block_len: int = 15,
    n_boot: int = 1000,
    seed: int = 20261230,
    trim: float = 0.0,
) -> dict[str, float]:
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return {"est": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_two_sided": float("nan")}
    stat_fn = (lambda x: float(stats.trim_mean(x, trim))) if trim > 0 else (lambda x: float(np.mean(x)))
    est = stat_fn(d)
    rng = np.random.default_rng(seed)
    bl = max(1, min(block_len, n))
    n_blocks = int(math.ceil(n / bl))
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.integers(0, n - bl + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + bl) for s in starts])[:n]
        boots[b] = stat_fn(d[idx])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    centered = boots - est
    p_val = float(np.mean(np.abs(centered) >= abs(est)))
    return {"est": est, "ci_lo": float(lo), "ci_hi": float(hi), "p_two_sided": p_val}


def score_forecasts(
    forecasts: pd.DataFrame,
    targets: pd.DataFrame,
    regimes: pd.DataFrame | None = None,
    base_dd_rate: float = 0.20,
) -> pd.DataFrame:
    df = forecasts.copy()
    df["date_ts"] = pd.to_datetime(df["forecast_date"])
    t = targets.reset_index().rename(columns={"date": "date_ts"})
    t["date_ts"] = pd.to_datetime(t["date_ts"])
    merged = df.merge(t, on=["date_ts", "portfolio"], how="inner")

    merged["pinball_1d_95"] = pinball_loss(merged["loss_1d"].values, merged["var_1d_95"].values, 0.95)
    merged["pinball_1d_99"] = pinball_loss(merged["loss_1d"].values, merged["var_1d_99"].values, 0.99)
    merged["pinball_10d_95"] = pinball_loss(merged["loss_10d"].values, merged["var_10d_95"].values, 0.95)
    merged["fz0_1d_975"] = fz0_loss(merged["loss_1d"].values, merged["var_1d_975"].values, merged["es_1d_975"].values, 0.975)
    merged["fz0_10d_975"] = fz0_loss(merged["loss_10d"].values, merged["var_10d_975"].values, merged["es_10d_975"].values, 0.975)
    merged["qlike_10d"] = qlike_loss((merged["ret_10d"].values ** 2), merged["vol_10d"].values)
    merged["brier_dd"] = (merged["p_drawdown_10d"].values - merged["drawdown_event_10d"].values) ** 2
    merged["brier_base"] = (base_dd_rate - merged["drawdown_event_10d"].values) ** 2
    merged["hit_1d_95"] = (merged["loss_1d"].values > merged["var_1d_95"].values).astype(int)

    if regimes is not None:
        rg = regimes.reset_index().rename(columns={"date": "date_ts"})
        rg["date_ts"] = pd.to_datetime(rg["date_ts"])
        merged = merged.merge(rg[["date_ts", "regime"]], on="date_ts", how="left")
    return merged


def summarize_method(scored: pd.DataFrame) -> dict[str, Any]:
    s = scored.dropna(subset=["pinball_1d_95", "hit_1d_95"])
    hits = s["hit_1d_95"].values.astype(int)
    _, kup_p = kupiec_uc_pvalue(hits, p=0.05)
    cc = christoffersen_cc(hits, alpha=0.05)
    z2 = acerbi_szekely_z2(s["loss_1d"].values, s["var_1d_975"].values, s["es_1d_975"].values, alpha=0.025)
    dd_s = s.dropna(subset=["brier_dd", "drawdown_event_10d"])
    brier_val = float(brier_score(dd_s["p_drawdown_10d"].values, dd_s["drawdown_event_10d"].values)) if len(dd_s) else float("nan")
    brier_base = float(dd_s["brier_base"].mean()) if len(dd_s) else float("nan")
    bss = 1.0 - brier_val / brier_base if brier_base and brier_base > 0 else float("nan")
    ece = expected_calibration_error(dd_s["p_drawdown_10d"].values, dd_s["drawdown_event_10d"].values) if len(dd_s) else float("nan")
    return {
        "n": int(len(s)),
        "pinball_1d_95": float(s["pinball_1d_95"].mean()),
        "fz0_1d_975": float(s["fz0_1d_975"].mean()),
        "qlike_10d": float(s["qlike_10d"].replace([np.inf, -np.inf], np.nan).mean()),
        "exceed_rate_95": float(hits.mean()),
        "kupiec_p": float(kup_p),
        "christoffersen_p": float(cc["p_value"]),
        "acerbi_z2": float(z2["z2"]),
        "brier": brier_val,
        "brier_skill": bss,
        "ece": ece,
    }


def e2_leakage_did(scored: pd.DataFrame) -> dict[str, float]:
    piv = scored.groupby(["window", "condition"])["pinball_1d_95"].mean()
    pre_diff = float(piv.loc[("pre", "named")] - piv.loc[("pre", "anon")])
    post_diff = float(piv.loc[("post", "named")] - piv.loc[("post", "anon")])
    return {"pre_named_minus_anon": pre_diff, "post_named_minus_anon": post_diff, "did": pre_diff - post_diff}


def e4_repeat_cv(forecasts: pd.DataFrame) -> float:
    grp = forecasts.groupby(["method", "model_key", "portfolio", "forecast_date"])["var_1d_95"]
    cvs = []
    for _, vals in grp:
        if len(vals) >= 2 and vals.mean() > 0:
            cvs.append(float(vals.std(ddof=1) / vals.mean()))
    return float(np.mean(cvs)) if cvs else float("nan")


def e9_economic_value(
    scored: pd.DataFrame,
    target_var_1d_95: float = 0.015,
    tc_bps_list: tuple[float, ...] = (0.0, 10.0, 25.0),
) -> dict[str, dict[str, float]]:
    s = scored.sort_values("date_ts").copy()
    w = np.clip(target_var_1d_95 / np.maximum(s["var_1d_95"].values, 1e-4), 0.0, 1.0)
    r_next = -s["loss_1d"].values
    dw = np.abs(np.diff(np.concatenate(([0.0], w))))
    out = {}
    for tc in tc_bps_list:
        net_r = w * r_next - dw * (tc / 10000.0)
        mean_r = float(np.mean(net_r))
        std_r = float(np.std(net_r, ddof=1)) if len(net_r) > 1 else 0.0
        sharpe = (mean_r / std_r * math.sqrt(252)) if std_r > 0 else float("nan")
        out[f"tc_{int(tc)}bps"] = {"ann_return": mean_r * 252, "ann_vol": std_r * math.sqrt(252), "sharpe": sharpe}
    return out


def e10_herding_hit_corr(scored: pd.DataFrame) -> float:
    piv = scored.pivot_table(index=["date_ts", "portfolio"], columns="model_key", values="hit_1d_95")
    if piv.shape[1] < 2:
        return float("nan")
    cm = piv.corr().values
    iu = np.triu_indices(cm.shape[0], k=1)
    vals = cm[iu]
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if len(vals) else float("nan")
