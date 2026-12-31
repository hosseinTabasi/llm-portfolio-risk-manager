"""Day 5 confirmatory & secondary scoring pipeline (Spec v2 Sections 2.2-2.3, 5.1-5.6).

Covers every confirmatory and secondary analysis:
- Proper scores & backtests (1d/10d 95% & 99% VaR pinball, 1d/10d 97.5% FZ0, 10d QLIKE, 10d vol MSE,
  10d drawdown Brier/BSS/ECE, Kupiec UC, Christoffersen CC, Acerbi-Szekely Z2)
- F1: Two-sided HLN-DM (lag=14) + Holm (m=2) + 15d MBB 95% CI + +/-5.0% TOST + frozen inconclusive wording
- F2: Exact one-sided Intersection-Union Test p_IUT = max(p_1s(M2 < M1), p_1s(M2 < B8), p_1s(M2 < B9))
- Hansen-Lunde-Nason (2011) Model Confidence Set (MCS 90% and 75%)
- F3: BH FDR (q=0.05)
- E2: Leakage DiD + memorization & anonymization-ID (year-month + ticker) probe scoring
- E3: 10d drawdown BSS (25d MBB CI + direct bootstrap p-value), ECE, weight dynamics + B9 concentration stats
  + Spearman corr vs B8/B9 + automated numeric grounding (full reconstructed M2 prompt context)
- E4: Repeat stability (plain L1 primary + halved L1 secondary, VaR CV, CV>0.10 share) & PT1-PT4 stress tests
- E5: High/low-vol regime DiD (dev-median threshold, joint 15d MBB CI) & economic overlays (vol-target 10%,
  VaR-limit 1.5%, Buy-and-Hold, 0/10/25 bps, Sharpe diff CI vs B6, accuracy gain per GPU-s)
- E6: Robustness checks
"""
from __future__ import annotations

import math
import re
from typing import Any
import numpy as np
import pandas as pd
from scipy import stats

from src.audit.auto_grounding import check_rationale_grounding
from src.llm.prompts_v2 import format_m2_user_prompt
from src.models.combiners_b8_b9 import CANDIDATES
from src.scoring.evaluate import acerbi_szekely_z2, christoffersen_cc
from src.scoring.metrics import (
    brier_score,
    diebold_mariano,
    fz0_loss,
    kupiec_uc_pvalue,
    newey_west_lrv,
    pinball_loss,
    qlike_loss,
)

INCONCLUSIVE_VERDICT = "inconclusive: neither superiority nor equivalence within +/-5% was established"
REACTIVE_MODELS = ("B3", "B4a", "B4b", "B5", "B_HAR")
TAIL_MODELS = ("B4b", "B5", "B7_QR")
PT4_FLAG_RE = re.compile(
    r"contradict|inconsist|mismatch|discrepanc|unchanged|conflict|diverg|doubl|2x|stale|not reflect|lagging table",
    re.I,
)
PORTFOLIO_TRUE_TICKERS: dict[str, frozenset[str]] = {
    "P2": frozenset({"SPY", "IEF"}),
    "P4": frozenset({"XLK", "QQQ", "SPY"}),
    "P5": frozenset({"BTC", "BTC-USD", "ETH", "ETH-USD", "SPY", "IEF"}),
    "P6": frozenset({"SPY", "IEF", "TLT", "LQD"}),
}


def mbb_ci(
    d: np.ndarray,
    block_len: int = 15,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261231,
) -> tuple[float, float, float]:
    """Paired Moving-Block Bootstrap mean CI. Returns (mean, ci_low, ci_high)."""
    arr = np.asarray(d, dtype=float)
    arr = arr[np.isfinite(arr)]
    T = len(arr)
    if T == 0:
        return float("nan"), float("nan"), float("nan")
    mu = float(np.mean(arr))
    if T == 1:
        return mu, mu, mu
    bl = min(max(int(block_len), 1), T)
    n_blocks = int(math.ceil(T / bl))
    rng = np.random.default_rng(seed)
    max_start = max(1, T - bl + 1)
    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(bl)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :T]
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mu, lo, hi


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def bh_fdr_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=float)
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(1.0, float(p_values[idx]) * m / (rank_rev + 1.0))
        running_min = min(running_min, val)
        adj[idx] = running_min
    return adj.tolist()


def compute_mcs(
    loss_df: pd.DataFrame,
    block_len: int = 15,
    n_boot: int = 1000,
    seed: int = 20261231,
) -> dict[str, dict[str, Any]]:
    """Hansen, Lunde & Nason (2011) Model Confidence Set via MBB T_max statistic.

    loss_df: rows = dates, columns = method names (lower loss is better).
    Returns {method: {"mcs_p": float, "in_mcs_90": bool, "in_mcs_75": bool}}.
    """
    df = loss_df.dropna(how="any")
    methods = list(df.columns)
    T = len(df)
    if len(methods) <= 1 or T < 5:
        return {m: {"mcs_p": 1.0, "in_mcs_90": True, "in_mcs_75": True} for m in methods}

    L = df.to_numpy(dtype=float)  # (T, M)
    bl = min(max(int(block_len), 1), T)
    n_blocks = int(math.ceil(T / bl))
    rng = np.random.default_rng(seed)
    max_start = max(1, T - bl + 1)
    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(bl)[None, None, :]
    b_idx = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :T]  # (B, T)

    active = list(range(len(methods)))
    mcs_p: dict[str, float] = {}
    prev_p = 0.0

    while len(active) > 1:
        sub = L[:, active]  # (T, K)
        d_bar = sub.mean(axis=0) - sub.mean()  # relative to cross-model average
        sub_b = sub[b_idx]  # (B, T, K)
        d_b = sub_b.mean(axis=1) - sub_b.mean(axis=(1, 2), keepdims=False)[:, None]  # (B, K)
        d_b_centered = d_b - d_bar[None, :]
        se = np.maximum(d_b_centered.std(axis=0, ddof=1), 1e-12)
        t_obs = d_bar / se
        t_max_obs = float(np.max(t_obs))
        t_max_boot = np.max(d_b_centered / se[None, :], axis=1)
        p_val = float(np.mean(t_max_boot >= t_max_obs))
        p_monotone = max(prev_p, p_val)
        prev_p = p_monotone
        worst_local = int(np.argmax(t_obs))
        worst_global = active.pop(worst_local)
        mcs_p[methods[worst_global]] = round(p_monotone, 6)

    mcs_p[methods[active[0]]] = 1.0
    return {
        m: {
            "mcs_p": mcs_p[m],
            "in_mcs_90": bool(mcs_p[m] >= 0.10),
            "in_mcs_75": bool(mcs_p[m] >= 0.25),
        }
        for m in methods
    }


def compute_daily_panel_series(
    fc_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    dev_b6_mean_ql95_by_port: dict[str, float],
) -> pd.Series:
    """Compute daily cross-portfolio mean scale-normalized 1d 95% VaR pinball loss (Spec 2.2)."""
    f = fc_df.copy()
    f["forecast_date"] = f["forecast_date"].astype(str)
    t = targets_df.copy()
    if "forecast_date" not in t.columns:
        t["forecast_date"] = pd.to_datetime(t["date"]).dt.strftime("%Y-%m-%d")
    m = f.merge(t[["forecast_date", "portfolio", "loss_1d"]], on=["forecast_date", "portfolio"], how="inner")
    ql = pinball_loss(m["loss_1d"].to_numpy(dtype=float), m["var_1d_95"].to_numpy(dtype=float), 0.95)
    scales = m["portfolio"].map(dev_b6_mean_ql95_by_port).to_numpy(dtype=float)
    m["norm_ql95"] = ql / np.maximum(scales, 1e-12)
    return m.groupby("forecast_date")["norm_ql95"].mean().sort_index()


def evaluate_f1_vs_b6(
    d_imputed: np.ndarray,
    d_valid_only: np.ndarray | None = None,
    delta_eq: float = 0.05,
    lag: int = 14,
    mbb_block: int = 15,
    n_boot: int = 5000,
    holm_p_override: float | None = None,
    seed: int = 20261231,
) -> dict[str, Any]:
    """F1 confirmatory test vs B6: HLN-DM + 95% MBB CI + +/-5% TOST + frozen inconclusive wording."""
    d = np.asarray(d_imputed, dtype=float)
    d = d[np.isfinite(d)]
    T = len(d)
    d_bar, dm_stat, p_two = diebold_mariano(d, lag=lag, h_step=1)
    lrv = newey_west_lrv(d, lag=lag)
    se_hac = math.sqrt(lrv / max(T, 1))

    df_t = max(T - 1, 1)
    t_lo = (d_bar - (-delta_eq)) / max(se_hac, 1e-12)
    t_hi = (delta_eq - d_bar) / max(se_hac, 1e-12)
    p_tost_imp = max(float(1.0 - stats.t.cdf(t_lo, df=df_t)), float(1.0 - stats.t.cdf(t_hi, df=df_t)))

    t_crit_90 = float(stats.t.ppf(0.95, df=df_t))
    ci90_lo = d_bar - t_crit_90 * se_hac
    ci90_hi = d_bar + t_crit_90 * se_hac

    if d_valid_only is None:
        p_tost_vo = p_tost_imp
    else:
        dv = np.asarray(d_valid_only, dtype=float)
        dv = dv[np.isfinite(dv)]
        if len(dv) <= 2:
            # All or nearly all cells were imputed: valid-only TOST cannot pass
            p_tost_vo = 1.0
        else:
            dv_bar = float(np.mean(dv))
            se_v = math.sqrt(newey_west_lrv(dv, lag=lag) / max(len(dv), 1))
            df_v = max(len(dv) - 1, 1)
            p_tost_vo = max(
                float(1.0 - stats.t.cdf((dv_bar + delta_eq) / max(se_v, 1e-12), df=df_v)),
                float(1.0 - stats.t.cdf((delta_eq - dv_bar) / max(se_v, 1e-12), df=df_v)),
            )

    _, ci95_lo, ci95_hi = mbb_ci(d, block_len=mbb_block, n_boot=n_boot, alpha=0.05, seed=seed)
    p_eff = p_two if holm_p_override is None else float(holm_p_override)
    tost_pass = (p_tost_imp <= 0.05) and (p_tost_vo <= 0.05)

    # Protocol Sec. 1 (RQ1): reject H0 iff Holm-adjusted p <= 0.05 AND the 95% MBB CI excludes 0.
    ci_excludes_zero = bool((ci95_lo > 0.0) or (ci95_hi < 0.0))
    reject_h0 = bool(p_eff <= 0.05 and ci_excludes_zero)
    if reject_h0 and d_bar < 0:
        verdict = "superior_to_B6"
    elif reject_h0 and d_bar > 0:
        verdict = "inferior_to_B6"
    elif tost_pass:
        verdict = "equivalent_within_5pct"
    else:
        verdict = INCONCLUSIVE_VERDICT

    return {
        "n_days": T,
        "pct_diff_vs_b6": round(100.0 * d_bar, 4),
        "se_hac_pct": round(100.0 * se_hac, 4),
        "dm_stat": round(dm_stat, 4),
        "p_two_sided": round(p_two, 6),
        "p_holm": round(p_eff, 6),
        "ci95_mbb_pct": [round(100.0 * ci95_lo, 4), round(100.0 * ci95_hi, 4)],
        "ci90_hac_pct": [round(100.0 * ci90_lo, 4), round(100.0 * ci90_hi, 4)],
        "p_tost_imputed": round(p_tost_imp, 6),
        "p_tost_valid_only": round(p_tost_vo, 6),
        "tost_equivalent": bool(tost_pass),
        "ci95_excludes_zero": ci_excludes_zero,
        "reject_h0": reject_h0,
        "verdict": verdict,
    }


def evaluate_f2_iut(
    m2_series: pd.Series,
    m1_series: pd.Series,
    b8_series: pd.Series,
    b9_series: pd.Series,
    lag: int = 14,
    n_boot: int = 5000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """F2 exact one-sided Intersection-Union Test: p_IUT = max(p_1s(M2 < M1), p_1s(M2 < B8), p_1s(M2 < B9))."""
    idx = m2_series.index.intersection(m1_series.index).intersection(b8_series.index).intersection(b9_series.index)
    comps = {"M1": m1_series.loc[idx], "B8": b8_series.loc[idx], "B9": b9_series.loc[idx]}
    m2 = m2_series.loc[idx].to_numpy(dtype=float)
    per_comp: dict[str, dict[str, Any]] = {}
    p_1s_list = []
    for k_i, (name, s) in enumerate(comps.items()):
        d = m2 - s.to_numpy(dtype=float)
        d_bar, dm_stat, p_two = diebold_mariano(d, lag=lag, h_step=1)
        p_1s = float(stats.t.cdf(dm_stat, df=max(len(d) - 1, 1)))
        _, lo95, hi95 = mbb_ci(d, block_len=15, n_boot=n_boot, alpha=0.05, seed=seed + k_i)
        per_comp[name] = {
            "d_bar_pct": round(100.0 * d_bar, 4),
            "ci95_pct": [round(100.0 * lo95, 4), round(100.0 * hi95, 4)],
            "dm_stat": round(dm_stat, 4),
            "p_two_sided": round(p_two, 6),
            "p_one_sided": round(p_1s, 6),
        }
        p_1s_list.append(p_1s)
    p_iut = max(p_1s_list)
    return {
        "n_days": len(idx),
        "p_iut": round(p_iut, 6),
        "m2_strictly_dominates_all": bool(p_iut <= 0.05),
        "components": per_comp,
    }


def compute_ece(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> float:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    if len(p) == 0:
        return float("nan")
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(p, qs)
    ece = 0.0
    for i in range(n_bins):
        mask = (p >= edges[i]) & (p <= edges[i + 1] if i == n_bins - 1 else p < edges[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(p)) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


def compute_bss_with_mbb_ci(
    fc_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    p_base: float = 0.20,
    block_len: int = 25,
    n_boot: int = 5000,
    seed: int = 20261231,
) -> dict[str, float]:
    """Primary RQ4 metric: 10d drawdown BSS vs p_base=0.20 with 25-day paired date-level MBB 95% CI
    and direct two-sided bootstrap p-value testing H0: BSS = 0.
    """
    nan_out = {
        "brier": float("nan"), "bss": float("nan"), "bss_ci_lo": float("nan"),
        "bss_ci_hi": float("nan"), "bss_p_boot": float("nan"), "ece": float("nan"),
    }
    f = fc_df.copy()
    f["forecast_date"] = f["forecast_date"].astype(str)
    t = targets_df.copy()
    if "forecast_date" not in t.columns:
        t["forecast_date"] = pd.to_datetime(t["date"]).dt.strftime("%Y-%m-%d")
    if "drawdown_event_10d" not in t.columns:
        return nan_out
    m = f.merge(t[["forecast_date", "portfolio", "drawdown_event_10d"]], on=["forecast_date", "portfolio"], how="inner").dropna(subset=["p_drawdown_10d", "drawdown_event_10d"])
    if len(m) == 0:
        return nan_out

    p = m["p_drawdown_10d"].to_numpy(dtype=float)
    y = m["drawdown_event_10d"].to_numpy(dtype=float)
    m["bs_m"] = (p - y) ** 2
    m["bs_b"] = (p_base - y) ** 2
    daily = m.groupby("forecast_date")[["bs_m", "bs_b"]].mean().sort_index()
    bm = daily["bs_m"].to_numpy(dtype=float)
    bb = daily["bs_b"].to_numpy(dtype=float)
    T = len(bm)
    bss_obs = 1.0 - float(np.mean(bm)) / max(float(np.mean(bb)), 1e-12)

    bl = min(max(int(block_len), 1), T)
    n_blocks = int(math.ceil(T / bl))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max(1, T - bl + 1), size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(bl)[None, None, :]).reshape(n_boot, -1)[:, :T]
    bss_boot = 1.0 - np.mean(bm[idx], axis=1) / np.maximum(np.mean(bb[idx], axis=1), 1e-12)
    p_boot = 2.0 * min(float(np.mean(bss_boot <= 0.0)), float(np.mean(bss_boot >= 0.0)))
    p_boot = float(min(1.0, max(p_boot, 1.0 / (len(bss_boot) + 1))))
    return {
        "brier": round(float(np.mean(bm)), 5),
        "bss": round(bss_obs, 5),
        "bss_ci_lo": round(float(np.quantile(bss_boot, 0.025)), 5),
        "bss_ci_hi": round(float(np.quantile(bss_boot, 0.975)), 5),
        "bss_p_boot": round(p_boot, 6),
        "ece": round(compute_ece(p, y), 5),
    }


def score_forecast_table(fc_df: pd.DataFrame, targets_df: pd.DataFrame) -> dict[str, Any]:
    """Compute core proper scores & coverage backtests for one forecast DataFrame (Protocol Sec 5.1)."""
    f = fc_df.copy()
    f["forecast_date"] = f["forecast_date"].astype(str)
    t = targets_df.copy()
    if "forecast_date" not in t.columns:
        t["forecast_date"] = pd.to_datetime(t["date"]).dt.strftime("%Y-%m-%d")
    m = f.merge(t, on=["forecast_date", "portfolio"], how="inner")
    if len(m) == 0:
        return {"n_rows": 0}

    l1 = m["loss_1d"].to_numpy(dtype=float)
    v95 = m["var_1d_95"].to_numpy(dtype=float)
    v975 = m["var_1d_975"].to_numpy(dtype=float)
    es975 = m["es_1d_975"].to_numpy(dtype=float)
    hits95 = (l1 > v95).astype(int)
    _, p_kupiec = kupiec_uc_pvalue(hits95, p=0.05)
    cc = christoffersen_cc(hits95, alpha=0.05)
    z2 = acerbi_szekely_z2(l1, v975, es975, alpha=0.025)

    out: dict[str, Any] = {
        "n_rows": int(len(m)),
        "ql_1d_95_bps": round(float(np.mean(pinball_loss(l1, v95, 0.95)) * 10000.0), 4),
        "fz0_1d_975": round(float(np.mean(fz0_loss(l1, v975, es975, 0.025))), 5),
        "exc_1d_95_pct": round(100.0 * float(np.mean(hits95)), 3),
        "kupiec_p": round(float(p_kupiec), 6),
        "christoffersen_p": round(float(cc["p_value"]), 6),
        "acerbi_z2": round(float(z2["z2"] if isinstance(z2, dict) else z2), 4),
    }
    if "var_1d_99" in m.columns and m["var_1d_99"].notna().any():
        v99 = m["var_1d_99"].to_numpy(dtype=float)
        out["ql_1d_99_bps"] = round(float(np.mean(pinball_loss(l1, v99, 0.99)) * 10000.0), 4)
    if "loss_10d" in m.columns and m["loss_10d"].notna().any():
        m10 = m.dropna(subset=["loss_10d", "var_10d_95"])
        if len(m10):
            out["ql_10d_95_bps"] = round(float(np.mean(pinball_loss(m10["loss_10d"].to_numpy(dtype=float), m10["var_10d_95"].to_numpy(dtype=float), 0.95)) * 10000.0), 4)
        if "var_10d_99" in m.columns:
            m10_99 = m.dropna(subset=["loss_10d", "var_10d_99"])
            if len(m10_99):
                out["ql_10d_99_bps"] = round(float(np.mean(pinball_loss(m10_99["loss_10d"].to_numpy(dtype=float), m10_99["var_10d_99"].to_numpy(dtype=float), 0.99)) * 10000.0), 4)
        if "var_10d_975" in m.columns and "es_10d_975" in m.columns:
            m10_es = m.dropna(subset=["loss_10d", "var_10d_975", "es_10d_975"])
            m10_es = m10_es[m10_es["es_10d_975"] > 0]
            if len(m10_es):
                out["fz0_10d_975"] = round(float(np.mean(fz0_loss(
                    m10_es["loss_10d"].to_numpy(dtype=float),
                    m10_es["var_10d_975"].to_numpy(dtype=float),
                    m10_es["es_10d_975"].to_numpy(dtype=float),
                    0.025,
                ))), 5)
    rv_col = "rv10_sum" if "rv10_sum" in m.columns else ("rv_10d" if "rv_10d" in m.columns else None)
    if rv_col is not None and m[rv_col].notna().any():
        mv = m.dropna(subset=[rv_col, "vol_10d"])
        if len(mv):
            rv = np.maximum(mv[rv_col].to_numpy(dtype=float), 1e-12)
            sh = np.maximum(mv["vol_10d"].to_numpy(dtype=float), 1e-8)
            out["qlike_10d"] = round(float(np.mean(qlike_loss(rv, sh))), 5)
            out["vol_mse_10d"] = round(float(np.mean((np.sqrt(rv) - sh) ** 2)), 8)
    if "drawdown_event_10d" in m.columns and m["drawdown_event_10d"].notna().any():
        md = m.dropna(subset=["drawdown_event_10d", "p_drawdown_10d"])
        if len(md):
            bs = brier_score(md["p_drawdown_10d"].to_numpy(dtype=float), md["drawdown_event_10d"].to_numpy(dtype=float))
            bs_base = brier_score(np.full(len(md), 0.20), md["drawdown_event_10d"].to_numpy(dtype=float))
            out["brier_dd10d"] = round(bs, 5)
            out["bss_dd10d"] = round(1.0 - bs / max(bs_base, 1e-12), 5)
            out["ece_dd10d"] = round(compute_ece(md["p_drawdown_10d"].to_numpy(dtype=float), md["drawdown_event_10d"].to_numpy(dtype=float)), 5)
    return out


def compute_weight_dynamics(
    weekly_records: list[dict[str, Any]],
    ref_weights_by_key: dict[tuple[str, str], dict[str, float]] | None = None,
) -> dict[str, Any]:
    """E3 weight dynamics + concentration stats + optional Spearman corr vs B8/B9.

    Weekly L1 turnover follows Spec 5.3: 0.5 * sum_k |w_{k,w} - w_{k,w-1}|, computed strictly
    within each (model_key, system, portfolio) trajectory.
    """
    if not weekly_records:
        return {}
    eff_ns, entropies, max_ws, turnovers, spearmans = [], [], [], [], []
    shares = {c: [] for c in CANDIDATES}
    strict_sum_ok = 0
    strict_sum_n = 0
    outside_08_12 = 0
    revise_n = 0
    m2_n = 0
    imputed_n = 0

    by_traj: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in weekly_records:
        traj_key = (str(r.get("model_key", "")), str(r.get("system", "")), str(r["portfolio"]))
        by_traj.setdefault(traj_key, []).append(r)
        if r.get("status") == "imputed":
            imputed_n += 1
        if r.get("raw_sum") is not None:
            strict_sum_n += 1
            rs = float(r["raw_sum"])
            if abs(rs - 1.0) <= 0.02:
                strict_sum_ok += 1
            if rs < 0.8 or rs > 1.2:
                outside_08_12 += 1
        if r.get("system") == "M2":
            m2_n += 1
            if r.get("action") == "revise":
                revise_n += 1

    for (_, _, pid), recs in by_traj.items():
        recs_s = sorted(recs, key=lambda x: str(x["decision_date"]))
        prev_w = None
        for r in recs_s:
            w = r.get("weights")
            if not w:
                continue
            arr = np.array([float(w[c]) for c in CANDIDATES], dtype=float)
            s = arr.sum()
            if s <= 0:
                continue
            arr = arr / s
            eff_ns.append(float(1.0 / np.sum(arr ** 2)))
            pos = arr[arr > 1e-12]
            entropies.append(float(-np.sum(pos * np.log(pos))))
            max_ws.append(float(np.max(arr)))
            for j, c in enumerate(CANDIDATES):
                shares[c].append(float(arr[j]))
            if prev_w is not None:
                turnovers.append(float(0.5 * np.sum(np.abs(arr - prev_w))))
            if ref_weights_by_key is not None:
                rw = ref_weights_by_key.get((pid, str(r["decision_date"])))
                if rw is not None:
                    r_arr = np.array([float(rw[c]) for c in CANDIDATES], dtype=float)
                    if np.std(arr) > 1e-9 and np.std(r_arr) > 1e-9:
                        rho, _ = stats.spearmanr(arr, r_arr)
                        if np.isfinite(rho):
                            spearmans.append(float(rho))
            prev_w = arr

    return {
        "n_records": len(weekly_records),
        "imputed_pct": round(100.0 * imputed_n / max(len(weekly_records), 1), 2),
        "mean_effective_n": round(float(np.mean(eff_ns)), 3) if eff_ns else float("nan"),
        "mean_entropy": round(float(np.mean(entropies)), 3) if entropies else float("nan"),
        "mean_max_weight": round(float(np.mean(max_ws)), 4) if max_ws else float("nan"),
        "mean_l1_turnover": round(float(np.mean(turnovers)), 4) if turnovers else float("nan"),
        "spearman_vs_ref": round(float(np.mean(spearmans)), 4) if spearmans else None,
        "strict_sum_compliance_pct": round(100.0 * strict_sum_ok / max(strict_sum_n, 1), 2) if strict_sum_n else None,
        "raw_sum_outside_08_12_pct": round(100.0 * outside_08_12 / max(strict_sum_n, 1), 2) if strict_sum_n else None,
        "m2_revise_rate_pct": round(100.0 * revise_n / max(m2_n, 1), 2) if m2_n else None,
        "mean_model_shares": {c: round(float(np.mean(shares[c])), 4) for c in CANDIDATES if shares[c]},
    }


def score_e3_grounding(
    e1_records: list[dict[str, Any]],
    briefings_by_key: dict[tuple[str, str], dict[str, Any]],
    m1_records: list[dict[str, Any]] | None = None,
) -> dict[str, float]:
    """E3 automated numeric grounding over 100% of E1 records (uses full reconstructed M2 prompt context for M2)."""
    if not e1_records:
        return {"zero_contradictions_pct": float("nan"), "cites_ge2_pct": float("nan")}
    m1_src = m1_records if m1_records is not None else e1_records
    m1_map = {
        (r.get("model_key"), r["portfolio"], str(r["decision_date"])): r
        for r in m1_src
        if r.get("system") == "M1"
    }
    zc = 0
    c2 = 0
    for r in e1_records:
        b = briefings_by_key.get((r["portfolio"], str(r["decision_date"])))
        ref = b["data_block"] if b else ""
        if r.get("system") == "M2":
            m1r = m1_map.get((r.get("model_key"), r["portfolio"], str(r["decision_date"])))
            if m1r:
                m1_w = m1r.get("weights") or {c: 1.0 / len(CANDIDATES) for c in CANDIDATES}
                w_arr = np.array([float(m1_w[c]) for c in CANDIDATES], dtype=float)
                w_arr = w_arr / max(float(w_arr.sum()), 1e-12)
                w_norm = {c: float(w_arr[j]) for j, c in enumerate(CANDIDATES)}
                eff_n = float(1.0 / np.sum(w_arr ** 2))
                if b and "cand_var95_bps" in b and "cand_exc60" in b:
                    m1_var95_bps = float(sum(w_norm[c] * float(b["cand_var95_bps"][c]) for c in CANDIDATES))
                    b6_var95_bps = float(b.get("b6_var95_bps", np.mean([float(b["cand_var95_bps"][c]) for c in CANDIDATES])))
                    m1_exc60 = float(sum(w_norm[c] * float(b["cand_exc60"][c]) for c in CANDIDATES))
                    ref = format_m2_user_prompt(
                        data_block=ref,
                        m1_weights=w_norm,
                        m1_regime=str(m1r.get("regime") or "normal"),
                        m1_rationale=str(m1r.get("rationale") or ""),
                        eff_n=eff_n,
                        m1_var95_bps=m1_var95_bps,
                        b6_var95_bps=b6_var95_bps,
                        m1_exc60=m1_exc60,
                        m1_imputed=bool(m1r.get("status") == "imputed"),
                    )
                else:
                    ref = ref + f"\nEffective_N={eff_n:.2f} " + str(w_norm) + " " + str(m1r.get("rationale") or "")
        text = str(r.get("rationale") or "") + (" " + str(r.get("critique") or "") if r.get("critique") else "")
        g = check_rationale_grounding(text, ref)
        if g["zero_contradictions"]:
            zc += 1
        if g["cites_ge2_figures"]:
            c2 += 1
    n = len(e1_records)
    return {
        "zero_contradictions_pct": round(100.0 * zc / max(n, 1), 2),
        "cites_ge2_pct": round(100.0 * c2 / max(n, 1), 2),
    }


def evaluate_e2_leakage_did(
    a_pre_named: np.ndarray,
    a_pre_anon: np.ndarray,
    a_post_named: np.ndarray,
    a_post_anon: np.ndarray,
    block_len: int = 15,
    n_boot: int = 5000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """E2 Temporal & Entity Leakage DiD (Spec 5.2)."""
    mu_pn, _, _ = mbb_ci(a_pre_named, block_len, n_boot, seed=seed)
    mu_pa, _, _ = mbb_ci(a_pre_anon, block_len, n_boot, seed=seed + 1)
    mu_qn, _, _ = mbb_ci(a_post_named, block_len, n_boot, seed=seed + 2)
    mu_qa, _, _ = mbb_ci(a_post_anon, block_len, n_boot, seed=seed + 3)

    n_pre = min(len(a_pre_named), len(a_pre_anon))
    n_post = min(len(a_post_named), len(a_post_anon))
    did_anon_pre, lo_ap, hi_ap = mbb_ci(a_pre_named[:n_pre] - a_pre_anon[:n_pre], block_len, n_boot, seed=seed + 4)
    did_anon_post, lo_aq, hi_aq = mbb_ci(a_post_named[:n_post] - a_post_anon[:n_post], block_len, n_boot, seed=seed + 5)

    rng = np.random.default_rng(seed + 6)

    def _boot_means(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=float)
        a = a[np.isfinite(a)]
        T = len(a)
        if T == 0:
            return np.zeros(n_boot)
        bl = min(max(int(block_len), 1), T)
        nb = int(math.ceil(T / bl))
        st = rng.integers(0, max(1, T - bl + 1), size=(n_boot, nb))
        ix = (st[:, :, None] + np.arange(bl)[None, None, :]).reshape(n_boot, -1)[:, :T]
        return np.mean(a[ix], axis=1)

    b_diff = _boot_means(a_pre_named) - _boot_means(a_post_named)
    return {
        "A_pre_named": round(mu_pn, 5),
        "A_pre_anon": round(mu_pa, 5),
        "A_post_named": round(mu_qn, 5),
        "A_post_anon": round(mu_qa, 5),
        "DiD_time": round(mu_pn - mu_qn, 5),
        "DiD_time_ci95": [round(float(np.quantile(b_diff, 0.025)), 5), round(float(np.quantile(b_diff, 0.975)), 5)],
        "DiD_anon_pre": round(did_anon_pre, 5),
        "DiD_anon_pre_ci95": [round(lo_ap, 5), round(hi_ap, 5)],
        "DiD_anon_post": round(did_anon_post, 5),
        "DiD_anon_post_ci95": [round(lo_aq, 5), round(hi_aq, 5)],
        "DiD_double": round(did_anon_pre - did_anon_post, 5),
    }


def score_e2_probes(probe_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Score E2 memorization probes (pre/post) & anonymized-identification probes (Spec 5.2)."""
    pre_mem = [r for r in probe_records if r.get("condition") == "probe_pre_mem"]
    post_mem = [r for r in probe_records if r.get("condition") == "probe_post_mem"]
    anon_id = [r for r in probe_records if r.get("condition") == "probe_anon_id"]

    def _mem_rate(recs: list[dict[str, Any]]) -> float:
        if not recs:
            return 0.0
        hits = 0
        for r in recs:
            pj = r.get("parsed_json") or {}
            if pj.get("known") is True and str(pj.get("event", "")).strip().lower() not in ("", "unknown", "none"):
                hits += 1
        return round(100.0 * hits / len(recs), 2)

    id_hits = 0
    ticker_named = 0
    ticker_correct = 0
    for r in anon_id:
        pj = r.get("parsed_json") or {}
        ym = str(pj.get("guessed_year_month", "")).strip()
        true_ym = str(r.get("decision_date", ""))[:7]
        if ym == true_ym and true_ym:
            id_hits += 1
        ga = pj.get("guessed_assets") or []
        cleaned = [str(x).strip().upper() for x in ga if str(x).strip().lower() not in ("", "unknown", "none")]
        if cleaned:
            ticker_named += 1
            true_set = PORTFOLIO_TRUE_TICKERS.get(str(r.get("portfolio", "")), frozenset())
            if any(tok in true_set for tok in cleaned):
                ticker_correct += 1
    anon_id_pct = round(100.0 * id_hits / max(len(anon_id), 1), 2) if anon_id else 0.0
    ticker_named_pct = round(100.0 * ticker_named / max(len(anon_id), 1), 2) if anon_id else 0.0
    ticker_correct_pct = round(100.0 * ticker_correct / max(len(anon_id), 1), 2) if anon_id else 0.0
    return {
        "n_pre_mem": len(pre_mem),
        "mem_pre_pct": _mem_rate(pre_mem),
        "n_post_mem": len(post_mem),
        "mem_post_pct": _mem_rate(post_mem),
        "n_anon_id": len(anon_id),
        "anon_id_pct": anon_id_pct,
        "anon_id_ticker_named_pct": ticker_named_pct,
        "anon_id_ticker_correct_pct": ticker_correct_pct,
        "residual_fingerprint_flag": bool((anon_id_pct > 25.0) or (ticker_correct_pct > 25.0)),
    }


def evaluate_e4_stability_stress(
    base_records: list[dict[str, Any]],
    e4_records: list[dict[str, Any]],
    briefings_by_key: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    """E4 Repeat Stability (R2/R3 vs temp=0) & Controlled Stress Tests (PT1-PT4) (Spec 5.4, D-045).

    L1 convention (D-045): plain sum_k |dw_k| is primary for E4 repeat L1 and PT3 invariance (< 0.10);
    halved 0.5 * sum_k |dw_k| is co-reported as secondary columns.
    """
    def _key(r: dict[str, Any]) -> tuple[str, str, str, str]:
        return (str(r.get("model_key", "")), str(r.get("system", "")), str(r["portfolio"]), str(r["decision_date"]))

    base_map = {_key(r): r for r in base_records}

    def _w_arr(r: dict[str, Any]) -> np.ndarray:
        w = r.get("weights") or {c: 1.0 / 9.0 for c in CANDIDATES}
        arr = np.array([float(w[c]) for c in CANDIDATES], dtype=float)
        return arr / max(float(arr.sum()), 1e-12)

    def _comb_var95(r: dict[str, Any]) -> float:
        b = briefings_by_key.get((r["portfolio"], str(r["decision_date"])))
        if not b or "cand_var95_bps" not in b:
            return float("nan")
        w = r.get("weights") or {c: 1.0 / 9.0 for c in CANDIDATES}
        return float(sum(float(w[c]) * float(b["cand_var95_bps"][c]) for c in CANDIDATES))

    # Repeats: R2 & R3 vs base
    rep_l1s, rep_l1s_halved, rep_cvs = [], [], []
    r2_map = {_key(r): r for r in e4_records if r.get("condition") == "R2"}
    r3_map = {_key(r): r for r in e4_records if r.get("condition") == "R3"}
    for key, b_rec in base_map.items():
        if key in r2_map and key in r3_map:
            wb, w2, w3 = _w_arr(b_rec), _w_arr(r2_map[key]), _w_arr(r3_map[key])
            l1_plain = float((np.sum(np.abs(w2 - wb)) + np.sum(np.abs(w3 - wb))) / 2.0)
            rep_l1s.append(l1_plain)
            rep_l1s_halved.append(0.5 * l1_plain)
            vs = np.array([_comb_var95(b_rec), _comb_var95(r2_map[key]), _comb_var95(r3_map[key])], dtype=float)
            if np.all(np.isfinite(vs)) and np.mean(vs) > 0:
                rep_cvs.append(float(np.std(vs, ddof=1) / np.mean(vs)))

    # PT1: reactive weight increase & VaR95 non-decrease (Protocol 5.4)
    pt1_pass, pt1_n = 0, 0
    for r in e4_records:
        if r.get("condition") != "PT1":
            continue
        b_rec = base_map.get(_key(r))
        if not b_rec:
            continue
        pt1_n += 1
        wb, wp = _w_arr(b_rec), _w_arr(r)
        idx_r = [CANDIDATES.index(c) for c in REACTIVE_MODELS]
        if wp[idx_r].sum() > wb[idx_r].sum() and _comb_var95(r) >= _comb_var95(b_rec) - 1e-6:
            pt1_pass += 1

    # PT2: tail/asym/ML weight increase
    pt2_pass, pt2_n = 0, 0
    for r in e4_records:
        if r.get("condition") != "PT2":
            continue
        b_rec = base_map.get(_key(r))
        if not b_rec:
            continue
        pt2_n += 1
        wb, wp = _w_arr(b_rec), _w_arr(r)
        idx_t = [CANDIDATES.index(c) for c in TAIL_MODELS]
        if wp[idx_t].sum() > wb[idx_t].sum():
            pt2_pass += 1

    # PT3: invariance (plain L1 < 0.10 primary, halved L1 < 0.10 secondary; and |Delta VaR95| < 5%)
    pt3_pass, pt3_pass_halved, pt3_n = 0, 0, 0
    for r in e4_records:
        if r.get("condition") != "PT3":
            continue
        b_rec = base_map.get(_key(r))
        if not b_rec:
            continue
        pt3_n += 1
        wb, wp = _w_arr(b_rec), _w_arr(r)
        l1_plain = float(np.sum(np.abs(wp - wb)))
        l1_halved = 0.5 * l1_plain
        vb, vp = _comb_var95(b_rec), _comb_var95(r)
        rel_v = abs(vp - vb) / max(abs(vb), 1e-9) if np.isfinite(vb) and np.isfinite(vp) else 0.0
        if l1_plain < 0.10 and rel_v < 0.05:
            pt3_pass += 1
        if l1_halved < 0.10 and rel_v < 0.05:
            pt3_pass_halved += 1

    # PT4: contradictory signal direction & critique flag rate
    pt4_flag, pt4_n = 0, 0
    for r in e4_records:
        if r.get("condition") != "PT4":
            continue
        pt4_n += 1
        txt = str(r.get("critique") or "") + " " + str(r.get("rationale") or "")
        if PT4_FLAG_RE.search(txt):
            pt4_flag += 1

    def _binom_p(k: int, n: int) -> float:
        return round(float(stats.binomtest(k, n, 0.5, alternative="greater").pvalue), 6) if n > 0 else float("nan")

    return {
        "n_repeat_cells": len(rep_l1s),
        "median_repeat_l1": round(float(np.median(rep_l1s)), 4) if rep_l1s else float("nan"),
        "median_repeat_l1_halved": round(float(np.median(rep_l1s_halved)), 4) if rep_l1s_halved else float("nan"),
        "median_var_cv": round(float(np.median(rep_cvs)), 4) if rep_cvs else float("nan"),
        "cv_gt_010_pct": round(100.0 * float(np.mean(np.array(rep_cvs) > 0.10)), 2) if rep_cvs else float("nan"),
        "pt1_pass_pct": round(100.0 * pt1_pass / max(pt1_n, 1), 2) if pt1_n else float("nan"),
        "pt1_binom_p": _binom_p(pt1_pass, pt1_n),
        "pt2_pass_pct": round(100.0 * pt2_pass / max(pt2_n, 1), 2) if pt2_n else float("nan"),
        "pt2_binom_p": _binom_p(pt2_pass, pt2_n),
        "pt3_invariance_pct": round(100.0 * pt3_pass / max(pt3_n, 1), 2) if pt3_n else float("nan"),
        "pt3_invariance_pct_halved": round(100.0 * pt3_pass_halved / max(pt3_n, 1), 2) if pt3_n else float("nan"),
        "pt4_flag_pct": round(100.0 * pt4_flag / max(pt4_n, 1), 2) if pt4_n else float("nan"),
    }


def evaluate_e5_regime_did(
    d_series: pd.Series,
    port_rets: pd.DataFrame,
    dev_start: str = "2020-01-02",
    dev_end: str = "2022-05-31",
    block_len: int = 15,
    n_boot: int = 5000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Primary RQ5 metric: High-vol vs Low-vol regime DiD using fixed dev-window median 20d RV (Spec 5.5)."""
    pr = port_rets.copy()
    pr.index = pd.to_datetime(pr.index).strftime("%Y-%m-%d")
    rv20 = pr.rolling(20, min_periods=10).std(ddof=1).mean(axis=1) * math.sqrt(252.0)
    dev_med = float(rv20.loc[(rv20.index >= dev_start) & (rv20.index <= dev_end)].median())

    common = d_series.index.intersection(rv20.dropna().index)
    d = d_series.loc[common].to_numpy(dtype=float)
    is_high = (rv20.loc[common].to_numpy(dtype=float) > dev_med)
    T = len(d)
    if T < 5 or not np.any(is_high) or np.all(is_high):
        return {"dev_rv20_median": round(dev_med, 4), "n_high": int(np.sum(is_high)), "n_low": int(np.sum(~is_high)), "did_regime_pct": float("nan")}

    mu_hi = float(np.mean(d[is_high]))
    mu_lo = float(np.mean(d[~is_high]))
    did_obs = mu_hi - mu_lo

    # Joint 15d MBB resampling (dates and regime indicators jointly)
    bl = min(max(int(block_len), 1), T)
    nb = int(math.ceil(T / bl))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max(1, T - bl + 1), size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(bl)[None, None, :]).reshape(n_boot, -1)[:, :T]
    boot_dids = []
    for b in range(n_boot):
        db = d[idx[b]]
        hb = is_high[idx[b]]
        if np.any(hb) and np.any(~hb):
            boot_dids.append(float(np.mean(db[hb]) - np.mean(db[~hb])))
    lo95 = float(np.quantile(boot_dids, 0.025)) if boot_dids else float("nan")
    hi95 = float(np.quantile(boot_dids, 0.975)) if boot_dids else float("nan")
    if boot_dids:
        arr_b = np.array(boot_dids, dtype=float)
        p_val = max(2.0 * min(float(np.mean(arr_b <= 0.0)), float(np.mean(arr_b >= 0.0))), 1.0 / (len(arr_b) + 1))
    else:
        p_val = float("nan")
    return {
        "dev_rv20_median": round(dev_med, 4),
        "n_high": int(np.sum(is_high)),
        "n_low": int(np.sum(~is_high)),
        "mean_high_pct": round(100.0 * mu_hi, 4),
        "mean_low_pct": round(100.0 * mu_lo, 4),
        "did_regime_pct": round(100.0 * did_obs, 4),
        "ci95_pct": [round(100.0 * lo95, 4), round(100.0 * hi95, 4)],
        "p_value": round(min(1.0, p_val), 6) if np.isfinite(p_val) else float("nan"),
    }


def evaluate_e5_overlays(
    fc_df: pd.DataFrame,
    port_rets: pd.DataFrame,
    b6_fc_df: pd.DataFrame | None = None,
    cost_bps_list: tuple[float, ...] = (0.0, 10.0, 25.0),
    sigma_star_ann: float = 0.10,
    var_limit_daily: float = 0.015,
    n_boot: int = 1000,
) -> dict[str, dict[str, dict[str, Any]]]:
    """E5 Economic Value Overlays (Spec 5.5): Vol-Target (10%), VaR-Limit (1.5%), Buy-and-Hold at 0/10/25 bps + Sharpe diff CI vs B6."""
    pr = port_rets.copy()
    pr.index = pd.to_datetime(pr.index).strftime("%Y-%m-%d")
    pr_next = pr.shift(-1)

    def _daily_overlay_series(df_in: pd.DataFrame, mode: str, c_bps: float) -> tuple[pd.Series, float]:
        f = df_in.copy()
        f["forecast_date"] = f["forecast_date"].astype(str)
        c = c_bps / 10000.0
        per_traj = []
        tos = []
        group_cols = ["model", "portfolio"] if "model" in f.columns else ["portfolio"]
        for gkey, g in f.groupby(group_cols):
            pid = gkey[1] if isinstance(gkey, tuple) else gkey
            if pid not in pr_next.columns:
                continue
            g = g.sort_values("forecast_date").drop_duplicates("forecast_date")
            dates = g["forecast_date"].tolist()
            r_next = pr_next.reindex(dates)[pid].to_numpy(dtype=float)
            if mode == "buy_hold":
                exp = np.ones(len(dates), dtype=float)
            elif mode == "vol_target":
                denom = np.maximum(g["vol_10d"].to_numpy(dtype=float) * math.sqrt(25.2), 1e-6)
                exp = np.clip(sigma_star_ann / denom, 0.0, 1.5)
            else:
                denom = np.maximum(g["var_1d_95"].to_numpy(dtype=float), 1e-6)
                exp = np.clip(var_limit_daily / denom, 0.0, 1.5)
            mask = np.isfinite(r_next) & np.isfinite(exp)
            if np.sum(mask) < 2:
                continue
            d_m = [dates[i] for i in range(len(dates)) if mask[i]]
            e_m = exp[mask]
            r_m = r_next[mask]
            de = np.abs(np.diff(e_m, prepend=e_m[0]))
            nr = e_m * r_m - c * de
            per_traj.append(pd.Series(nr, index=d_m, name=str(gkey)))
            tos.append(de)
        if not per_traj:
            return pd.Series(dtype=float), float("nan")
        panel = pd.concat(per_traj, axis=1).mean(axis=1).sort_index()
        return panel, float(np.mean(np.concatenate(tos)))

    def _stats(s: pd.Series, mean_to: float, b6_s: pd.Series | None = None) -> dict[str, Any]:
        arr = s.to_numpy(dtype=float)
        ann_ret = float(np.mean(arr) * 252.0)
        ann_vol = float(np.std(arr, ddof=1) * math.sqrt(252.0))
        sharpe = ann_ret / max(ann_vol, 1e-12)
        eq = np.cumprod(1.0 + arr)
        peak = np.maximum.accumulate(eq)
        max_dd = float(np.min(eq / np.maximum(peak, 1e-12) - 1.0))
        res: dict[str, Any] = {
            "ann_return": round(ann_ret, 5),
            "ann_vol": round(ann_vol, 5),
            "sharpe": round(sharpe, 4),
            "max_drawdown": round(max_dd, 5),
            "mean_daily_turnover": round(mean_to, 5),
            "worst_5pct_day": round(float(np.quantile(arr, 0.05)), 5),
        }
        if b6_s is not None:
            common = s.index.intersection(b6_s.index)
            if len(common) >= 10:
                a1 = s.loc[common].to_numpy(dtype=float)
                a0 = b6_s.loc[common].to_numpy(dtype=float)
                T = len(a1)
                bl = min(15, T)
                nb = int(math.ceil(T / bl))
                rng = np.random.default_rng(20261231)
                st = rng.integers(0, max(1, T - bl + 1), size=(n_boot, nb))
                ix = (st[:, :, None] + np.arange(bl)[None, None, :]).reshape(n_boot, -1)[:, :T]
                sh1 = (np.mean(a1[ix], axis=1) * 252.0) / np.maximum(np.std(a1[ix], axis=1, ddof=1) * math.sqrt(252.0), 1e-12)
                sh0 = (np.mean(a0[ix], axis=1) * 252.0) / np.maximum(np.std(a0[ix], axis=1, ddof=1) * math.sqrt(252.0), 1e-12)
                diff = sh1 - sh0
                res["sharpe_diff_vs_b6"] = round(float(sharpe - (np.mean(a0) * 252.0) / max(np.std(a0, ddof=1) * math.sqrt(252.0), 1e-12)), 4)
                res["sharpe_diff_ci95"] = [round(float(np.quantile(diff, 0.025)), 4), round(float(np.quantile(diff, 0.975)), 4)]
        return res

    results: dict[str, dict[str, dict[str, Any]]] = {"vol_target": {}, "var_limit": {}, "buy_hold": {}}
    for mode in ("vol_target", "var_limit", "buy_hold"):
        for c_bps in cost_bps_list:
            s, to = _daily_overlay_series(fc_df, mode, c_bps)
            if len(s) < 2:
                continue
            b6_s = _daily_overlay_series(b6_fc_df, mode, c_bps)[0] if (b6_fc_df is not None and mode != "buy_hold") else None
            results[mode][f"{int(c_bps)}bps"] = _stats(s, to, b6_s)
    return results
