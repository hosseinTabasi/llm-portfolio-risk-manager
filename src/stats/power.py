"""Stage 3 real-data power & MDE analysis on the development window (strictly <= 2022-06-30).

STRICT LEAKAGE GUARD:
- Uses ONLY development-window prices (dev_prices_2017_2022.parquet & dev_prices_noncrypto_2013_2022.parquet).
- NEVER loads or touches any pre-cutoff E2 or post-cutoff test-window data.

Implements:
- True daily GARCH(1,1)-t recursion (no EWMA scaling) + B1, B2a, B2b, B3, B4a, B5, B6, B_HAR across P1-P8.
- Phase-averaged moving block bootstrap with consistent calendar-time block lengths (15d for 1d, 25d for 10d).
- Exact binomial Kupiec UC power for 2x exceedance miscalibration (0.10 vs 0.05).
- Holm-adjusted MDE (Family F1 m=4 -> z=3.340) and unadjusted MDE (z=2.802).
- E2 DiD MDE, E7 regime-split MDE, QLIKE (summed squared daily returns) MDE, ex-COVID sensitivity,
  longer non-crypto (2015-2022) sensitivity, and 8x8 cross-portfolio correlation matrix.

Outputs:
- results/stats/power_protocol.csv
- results/stats/dev_baseline_summary.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.baselines import (
    build_portfolios,
    derived_seed,
    compute_ewma_series,
    compute_forward_targets,
    fit_garch_t_state,
    forecast_b1_hs,
    forecast_b2a_normal,
    forecast_b2b_student_t,
    forecast_b3_ewma,
    forecast_b6_ensemble,
    forecast_har_vol,
    forecasts_from_garch_state,
    step_garch_state,
)
from src.scoring.metrics import fz0_loss, pinball_loss, qlike_loss

E2_PORTS = ("P2", "P4", "P5", "P6")
E2_DATES = 120
POST_WINDOW_DAYS = 405
PRE_WINDOW_DAYS = 251
TARGET_EFFECT_PCT = 5.0

DEV_START = pd.Timestamp("2020-01-02")
DEV_END = pd.Timestamp("2022-05-31")
COVID_START = pd.Timestamp("2020-02-01")
COVID_END = pd.Timestamp("2020-04-30")
SEED = 20261230

# Two-sided alpha=0.05 unadjusted (2.8016) and Holm worst-case m=4 (alpha/4=0.0125 -> 3.3396)
Z_UNADJ = float(sp_stats.norm.ppf(0.975) + sp_stats.norm.ppf(0.80))
Z_HOLM_M4 = float(sp_stats.norm.ppf(1.0 - 0.05 / (2.0 * 4.0)) + sp_stats.norm.ppf(0.80))


def phase_averaged_block_se(
    daily_series: np.ndarray,
    stride: int,
    target_T: int,
    cal_block_days: int,
    n_boot: int,
    rng: np.random.Generator,
) -> float:
    """Average moving-block-bootstrap variance across ALL phases 0..stride-1 for stability & monotonicity."""
    block_len = max(2, int(round(cal_block_days / stride)))
    variances = []
    for phase in range(stride):
        sub = daily_series[phase::stride]
        n = len(sub)
        if n <= block_len:
            variances.append(float(np.var(sub, ddof=1) / max(target_T, 1)))
            continue
        max_start = n - block_len + 1
        n_blocks = int(math.ceil(target_T / block_len))
        starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
        offsets = np.arange(block_len)[None, None, :]
        idx = (starts[:, :, None] + offsets).reshape(n_boot, n_blocks * block_len)[:, :target_T]
        means = sub[idx].mean(axis=1)
        variances.append(float(np.var(means, ddof=1)))
    return math.sqrt(float(np.mean(variances)))


def spaced_series(series: np.ndarray, window_days: int, n_dates: int) -> list[np.ndarray]:
    """Subsample at the spacing of n_dates evenly spread over window_days, averaging several offsets."""
    spacing = max(1.0, (window_days - 1) / max(n_dates - 1, 1))
    if spacing <= 1.0:
        return [series]
    n_phases = max(1, int(math.ceil(spacing)))
    out = []
    for k in range(n_phases):
        phase = k * spacing / n_phases
        count = int(math.floor((len(series) - 1 - phase) / spacing)) + 1
        idx = np.unique(np.rint(phase + np.arange(count) * spacing).astype(int))
        out.append(series[idx])
    return out


def fractional_spaced_se(series, window_days, n_dates, n_boot, rng) -> float:
    spacing = max(1.0, (window_days - 1) / max(n_dates - 1, 1))
    block = max(2, int(round(15 / spacing)))
    variances = []
    for sub in spaced_series(series, window_days, n_dates):
        n_blocks = int(math.ceil(n_dates / block))
        starts = rng.integers(0, len(sub) - block + 1, size=(n_boot, n_blocks))
        idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n_dates]
        variances.append(float(np.var(sub[idx].mean(axis=1), ddof=1)))
    return math.sqrt(float(np.mean(variances)))


def regime_bootstrap_se(series, high, stride, target_T, n_boot, rng) -> float:
    """Date-block bootstrap SE of high-minus-low mean loss differential, resampling labels with losses."""
    block = max(2, int(round(15 / stride)))
    variances = []
    for phase in range(stride):
        x = series[phase::stride]
        h = high[phase::stride]
        n_blocks = int(math.ceil(target_T / block))
        starts = rng.integers(0, len(x) - block + 1, size=(n_boot, n_blocks))
        idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :target_T]
        xx, hh = x[idx], h[idx]
        nh = hh.sum(axis=1)
        nl = target_T - nh
        ok = (nh > 0) & (nl > 0)
        diff = (xx * hh).sum(axis=1)[ok] / nh[ok] - (xx * ~hh).sum(axis=1)[ok] / nl[ok]
        variances.append(float(np.var(diff, ddof=1)))
    return math.sqrt(float(np.mean(variances)))


def development_regimes(prices: pd.DataFrame, dev_dates: pd.DatetimeIndex):
    """Spec E7: cross-portfolio mean of trailing 20-day realized volatility, above its development median."""
    idx = prices.index
    weekly = idx.to_series().groupby([idx.isocalendar().year, idx.isocalendar().week]).last()
    portfolios, _ = build_portfolios(prices, pd.DatetimeIndex(weekly.values))
    vol = pd.concat({p: s.rolling(20).std(ddof=1) for p, s in portfolios.items()}, axis=1).mean(axis=1).loc[dev_dates]
    threshold = float(vol.median())
    return (vol.values > threshold), threshold


def exact_kupiec_power(D: int, p0: float = 0.05, p1: float = 0.10) -> float:
    """Exact binomial power of 5% Kupiec UC test under true exceedance rate p1."""
    crit = float(sp_stats.chi2.ppf(0.95, df=1))
    reject = np.zeros(D + 1, dtype=bool)
    for N in range(D + 1):
        pi = N / D
        ll0 = (0.0 if N == D else (D - N) * math.log(1.0 - p0)) + (0.0 if N == 0 else N * math.log(p0))
        ll1 = (0.0 if N == D else (D - N) * math.log(1.0 - pi)) + (0.0 if N == 0 else N * math.log(pi))
        reject[N] = (-2.0 * (ll0 - ll1)) > crit
    pmf = sp_stats.binom.pmf(np.arange(D + 1), D, p1)
    return float(np.sum(pmf[reject]))


def compute_dev_losses(
    prices: pd.DataFrame,
    pids: tuple[str, ...],
    start: pd.Timestamp,
    end: pd.Timestamp,
    refit_every: int = 10,
) -> tuple[dict, dict, pd.DatetimeIndex, dict]:
    idx = prices.index
    weekly_rebal = idx.to_series().groupby([idx.isocalendar().year, idx.isocalendar().week]).last()
    rebal_dates = pd.DatetimeIndex(weekly_rebal.values)
    portfolios, rand_w = build_portfolios(prices, rebal_dates, pids)
    targets = {pid: compute_forward_targets(s) for pid, s in portfolios.items()}

    dev_dates = prices.loc[start:end].index
    theta_p = {}
    for pid, tdf in targets.items():
        dd = tdf.loc[start:end, "dd_10d"].dropna()
        theta_p[pid] = round(float(np.quantile(dd, 0.80)), 3)

    methods = ["B1_HS", "B2a_Norm", "B2b_t", "B3_EWMA", "B4a_GARCH_t", "B5_FHS", "B6_Ens", "B_HAR"]
    losses = {
        "pinball_1d_95": {m: {} for m in methods},
        "fz0_1d_975": {m: {} for m in methods},
        "pinball_10d_95": {m: {} for m in methods},
        "qlike_10d_sum": {m: {} for m in methods},
    }

    rng = np.random.default_rng(derived_seed("baseline_simulation"))
    for pid in pids:
        s = portfolios[pid]
        tdf = targets[pid]
        ewma_s = compute_ewma_series(s)
        n_dev = len(dev_dates)
        v1_95 = {m: np.zeros(n_dev) for m in methods}
        v1_975 = {m: np.zeros(n_dev) for m in methods}
        es1_975 = {m: np.zeros(n_dev) for m in methods}
        v10_95 = {m: np.zeros(n_dev) for m in methods}
        sig10 = {m: np.zeros(n_dev) for m in methods}

        all_vals = s.values
        pos_map = {dt: i for i, dt in enumerate(s.index)}
        gstate = None
        last_f2b = None

        for j, dt in enumerate(dev_dates):
            pos = pos_map[dt]
            hist = all_vals[: pos + 1]
            f1 = forecast_b1_hs(hist)
            f2a = forecast_b2a_normal(hist)
            if j % refit_every == 0 or last_f2b is None:
                last_f2b = forecast_b2b_student_t(hist)
            f2b = last_f2b
            f3 = forecast_b3_ewma(float(ewma_s.loc[dt]))
            if j % refit_every == 0 or gstate is None:
                gstate = fit_garch_t_state(hist)
            else:
                # True daily GARCH(1,1) conditional variance recursion (NO EWMA scaling!)
                gstate = step_garch_state(gstate, float(all_vals[pos]))
            if gstate is not None:
                f4, f5 = forecasts_from_garch_state(gstate, rng, n_sim=300)
            else:
                f4, f5 = f3, f3
            f6 = forecast_b6_ensemble([f1, f2a, f2b, f3, f4, f5])
            fhar = forecast_har_vol(hist)

            for m, fc in zip(methods, [f1, f2a, f2b, f3, f4, f5, f6, fhar]):
                v1_95[m][j] = fc.var_1d_95
                v1_975[m][j] = fc.var_1d_975
                es1_975[m][j] = fc.es_1d_975
                v10_95[m][j] = fc.var_10d_95
                sig10[m][j] = fc.sigma_10d

        l1 = tdf.loc[dev_dates, "loss_1d"].values
        l10 = tdf.loc[dev_dates, "loss_10d"].values
        rv10 = np.maximum(tdf.loc[dev_dates, "rv10_sum"].values, 1e-12)
        for m in methods:
            losses["pinball_1d_95"][m][pid] = pinball_loss(l1, v1_95[m], 0.95)
            losses["fz0_1d_975"][m][pid] = fz0_loss(l1, v1_975[m], es1_975[m], 0.025)
            losses["pinball_10d_95"][m][pid] = pinball_loss(l10, v10_95[m], 0.95)
            losses["qlike_10d_sum"][m][pid] = qlike_loss(rv10, sig10[m])

    return losses, theta_p, dev_dates, rand_w


def main() -> None:
    prices_path = ROOT / "data/processed/dev_prices_2017_2022.parquet"
    prices = pd.read_parquet(prices_path)
    assert prices.index.max() <= pd.Timestamp("2022-06-30"), "LEAKAGE GUARD!"

    all_pids = ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8")
    losses, theta_p, dev_dates, rand_w = compute_dev_losses(prices, all_pids, DEV_START, DEV_END, refit_every=10)

    # Cross-portfolio 8x8 correlation matrix of B6 - B1 scale-normalized 1d 95% pinball differentials
    diff_df = pd.DataFrame({
        p: (losses["pinball_1d_95"]["B6_Ens"][p] - losses["pinball_1d_95"]["B1_HS"][p]) / np.mean(losses["pinball_1d_95"]["B6_Ens"][p])
        for p in all_pids
    }, index=dev_dates)
    corr_8x8 = diff_df.corr().round(3)

    # Observed relative differences between baselines on P1-P8 (scale-normalized to B6)
    pairs = [
        ("B6_vs_B1", "B6_Ens", "B1_HS"),
        ("B4a_vs_B1", "B4a_GARCH_t", "B1_HS"),
        ("B5_vs_B3", "B5_FHS", "B3_EWMA"),
        ("B6_vs_B3", "B6_Ens", "B3_EWMA"),
        ("B_HAR_vs_B1", "B_HAR", "B1_HS"),
    ]
    # Ex-COVID mask (exclude Feb-Apr 2020)
    excovid_mask = np.asarray(~((dev_dates >= COVID_START) & (dev_dates <= COVID_END)))

    def observed_gaps(mask, denominator_mask=None):
        def denom(met, pid):
            x = losses[met]["B6_Ens"][pid]
            return np.mean(x if denominator_mask is None else x[denominator_mask])

        out = {}
        for pname, mA, mB in pairs:
            vals = {}
            for label, met in (("1d_95", "pinball_1d_95"), ("10d_95", "pinball_10d_95")):
                L = losses[met]
                # Common denominator with the MDE grid: each portfolio's full-development mean B6 loss.
                common = np.mean([
                    np.mean(L[mA][p][mask] - L[mB][p][mask]) / denom(met, p)
                    for p in all_pids
                ]) * 100.0
                relative = np.mean([
                    np.mean(L[mA][p][mask] - L[mB][p][mask]) / np.mean(L[mB][p][mask])
                    for p in all_pids
                ]) * 100.0
                vals[f"obs_rel_{label}_pct"] = round(float(common), 2)
                vals[f"obs_rel_to_reference_{label}_pct"] = round(float(relative), 2)
            Lq = losses["qlike_10d_sum"]
            vals["obs_diff_qlike_10d_sum"] = round(float(np.mean([
                np.mean(Lq[mA][p][mask] - Lq[mB][p][mask]) for p in all_pids
            ])), 4)
            d_e2 = np.mean([
                (losses["pinball_1d_95"][mA][p] - losses["pinball_1d_95"][mB][p]) / denom("pinball_1d_95", p)
                for p in E2_PORTS
            ], axis=0)
            vals["obs_rel_1d_95_e2_ports_pct"] = round(float(np.mean(d_e2[mask]) * 100.0), 2)
            hi, lo = mask & regime_high, mask & ~regime_high
            d_all = np.mean([
                (losses["pinball_1d_95"][mA][p] - losses["pinball_1d_95"][mB][p]) / denom("pinball_1d_95", p)
                for p in all_pids
            ], axis=0)
            vals["obs_regime_did_1d_95_pct"] = round(float((d_all[hi].mean() - d_all[lo].mean()) * 100.0), 2)
            out[pname] = vals
        return out

    regime_high, regime_threshold = development_regimes(prices, dev_dates)
    obs_gaps = observed_gaps(np.ones(len(dev_dates), dtype=bool))
    obs_gaps_ex_full = observed_gaps(excovid_mask)
    obs_gaps_ex = observed_gaps(excovid_mask, excovid_mask)

    # Longer non-crypto sensitivity (2015-01-02 to 2022-05-31 on P2, P4, P6)
    prices_nc = pd.read_parquet(ROOT / "data/processed/dev_prices_noncrypto_2013_2022.parquet")
    assert prices_nc.index.max() <= pd.Timestamp("2022-06-30"), "LEAKAGE GUARD!"
    losses_nc, _, dev_dates_nc, _ = compute_dev_losses(
        prices_nc, ("P2", "P4", "P6"), pd.Timestamp("2015-01-02"), DEV_END, refit_every=15
    )

    p_sets = {
        4: ("P2", "P4", "P5", "P6"),  # Diversified 4-portfolio set (bond-60/40, tech-equity, crypto, bond-heavy)
        6: ("P1", "P2", "P3", "P4", "P5", "P6"),
        8: all_pids,
    }
    grid = [
        ("weekly", 48, 5),
        ("weekly", 80, 5),
        ("twice_weekly", 100, 2),
        ("twice_weekly", 160, 2),
        ("daily", 200, 1),
        ("daily", 250, 1),
        ("daily", 320, 1),
        ("daily", 400, 1),
    ]

    final_pair_results = {}
    excovid_qlike = {}
    boot_rng = np.random.default_rng(derived_seed("bootstrap"))
    aux_rng = np.random.default_rng(derived_seed("bootstrap_secondary"))
    ex_rng = np.random.default_rng(derived_seed("bootstrap_excovid"))
    rows = []

    # E2 uses 120 dates evenly spread over each window: ~405 post-cutoff and 251 pre-cutoff trading days.
    full_mask = np.ones(len(dev_dates), dtype=bool)
    e2_design = {"full_dev": {}, "excovid": {}, "excovid_fulldev_denom": {}}
    for label, mask, dm in (
        ("full_dev", full_mask, full_mask),
        ("excovid_fulldev_denom", excovid_mask, full_mask),
        ("excovid", excovid_mask, excovid_mask),
    ):
        e2_rng = ex_rng if label == "excovid" else aux_rng
        for pname, mA, mB in pairs:
            L = losses["pinball_1d_95"]
            de2 = np.mean([(L[mA][p] - L[mB][p]) / np.mean(L["B6_Ens"][p][dm]) for p in E2_PORTS], axis=0)[mask]
            se_post = fractional_spaced_se(de2, POST_WINDOW_DAYS, E2_DATES, 2000, e2_rng)
            se_pre = fractional_spaced_se(de2, PRE_WINDOW_DAYS, E2_DATES, 2000, e2_rng)
            # Time DiD: independent pre-cutoff and post-cutoff windows.
            se_time = math.sqrt(se_post ** 2 + se_pre ** 2)
            # Anonymization DiD in one window: upper bound treating named and anonymized differentials as independent.
            e2_design[label][pname] = {
                "se_post_pct": round(se_post * 100, 3),
                "se_pre_pct": round(se_pre * 100, 3),
                "mde_time_did_pct": round(Z_UNADJ * se_time * 100, 2),
                "mde_post_anon_did_upper_pct": round(Z_UNADJ * math.sqrt(2) * se_post * 100, 2),
                "mde_pre_anon_did_upper_pct": round(Z_UNADJ * math.sqrt(2) * se_pre * 100, 2),
            }
        e2_design[label]["MEDIAN_5_PAIRS"] = {
            k: round(float(np.median([e2_design[label][p[0]][k] for p in pairs])), 3)
            for k in e2_design[label][pairs[0][0]]
        }
    for sched, D, stride in grid:
        exp_exc_95 = round(D * 0.05, 2)
        exp_exc_99 = round(D * 0.01, 2)
        kup_pwr = round(exact_kupiec_power(D, 0.05, 0.10), 4)
        for P, pids in p_sets.items():
            pair_rows = []
            for pname, mA, mB in pairs:
                d1 = np.mean([
                    (losses["pinball_1d_95"][mA][p] - losses["pinball_1d_95"][mB][p]) / np.mean(losses["pinball_1d_95"]["B6_Ens"][p])
                    for p in pids
                ], axis=0)
                se1 = phase_averaged_block_se(d1, stride, D, 15, 2000, boot_rng)
                se1_ex = phase_averaged_block_se(d1[excovid_mask], stride, D, 15, 2000, boot_rng)

                d1_exnorm = np.mean([
                    (losses["pinball_1d_95"][mA][p] - losses["pinball_1d_95"][mB][p])
                    / np.mean(losses["pinball_1d_95"]["B6_Ens"][p][excovid_mask])
                    for p in pids
                ], axis=0)
                se1_exnorm = phase_averaged_block_se(d1_exnorm[excovid_mask], stride, D, 15, 2000, ex_rng)
                d10_exnorm = np.mean([
                    (losses["pinball_10d_95"][mA][p] - losses["pinball_10d_95"][mB][p])
                    / np.mean(losses["pinball_10d_95"]["B6_Ens"][p][excovid_mask])
                    for p in pids
                ], axis=0)
                se10_exnorm = phase_averaged_block_se(d10_exnorm[excovid_mask], stride, D, 25, 2000, ex_rng)

                dfz = np.mean([losses["fz0_1d_975"][mA][p] - losses["fz0_1d_975"][mB][p] for p in pids], axis=0)
                se_fz = phase_averaged_block_se(dfz, stride, D, 15, 2000, boot_rng)

                d10 = np.mean([
                    (losses["pinball_10d_95"][mA][p] - losses["pinball_10d_95"][mB][p]) / np.mean(losses["pinball_10d_95"]["B6_Ens"][p])
                    for p in pids
                ], axis=0)
                se10 = phase_averaged_block_se(d10, stride, D, 25, 2000, boot_rng)

                dql = np.mean([losses["qlike_10d_sum"][mA][p] - losses["qlike_10d_sum"][mB][p] for p in pids], axis=0)
                se_ql = phase_averaged_block_se(dql, stride, D, 25, 2000, boot_rng)

                se_e7 = regime_bootstrap_se(d1, regime_high, stride, D, 300, aux_rng)
                se_e7_ex = regime_bootstrap_se(d1[excovid_mask], regime_high[excovid_mask], stride, D, 300, aux_rng)

                se_e7_exnorm = regime_bootstrap_se(d1_exnorm[excovid_mask], regime_high[excovid_mask], stride, D, 300, ex_rng)

                z_crit = float(sp_stats.norm.ppf(1.0 - 0.05 / 8.0))
                power_target = lambda se: float(sp_stats.norm.cdf(TARGET_EFFECT_PCT / (100 * se) - z_crit)
                                               + sp_stats.norm.cdf(-TARGET_EFFECT_PCT / (100 * se) - z_crit))
                pair_rows.append({
                    "pair": pname,
                    "mde_1d_95_holm_pct": round(Z_HOLM_M4 * se1 * 100.0, 2),
                    "mde_1d_95_unadj_pct": round(Z_UNADJ * se1 * 100.0, 2),
                    "mde_1d_95_excovid_holm_pct": round(Z_HOLM_M4 * se1_exnorm * 100.0, 2),
                    "mde_1d_95_excovid_unadj_pct": round(Z_UNADJ * se1_exnorm * 100.0, 2),
                    "mde_e2_did_unadj_pct": e2_design["full_dev"][pname]["mde_time_did_pct"],
                    "mde_e2_did_excovid_unadj_pct": e2_design["excovid"][pname]["mde_time_did_pct"],
                    "mde_e7_regime_unadj_pct": round(Z_UNADJ * se_e7 * 100.0, 2),
                    "mde_e7_regime_excovid_unadj_pct": round(Z_UNADJ * se_e7_exnorm * 100.0, 2),
                    "mde_10d_95_excovid_holm_pct": round(Z_HOLM_M4 * se10_exnorm * 100.0, 2),
                    "mde_1d_95_excovid_holm_fulldev_denom_pct": round(Z_HOLM_M4 * se1_ex * 100.0, 2),
                    "mde_1d_95_excovid_unadj_fulldev_denom_pct": round(Z_UNADJ * se1_ex * 100.0, 2),
                    "mde_e2_did_excovid_unadj_fulldev_denom_pct": e2_design["excovid_fulldev_denom"][pname]["mde_time_did_pct"],
                    "mde_e7_regime_excovid_unadj_fulldev_denom_pct": round(Z_UNADJ * se_e7_ex * 100.0, 2),
                    "mde_1d_fz0_holm": round(Z_HOLM_M4 * se_fz, 4),
                    "mde_10d_95_holm_pct": round(Z_HOLM_M4 * se10 * 100.0, 2),
                    "mde_10d_qlike_sum_holm": round(Z_HOLM_M4 * se_ql, 4),
                    "power_target_5pct_holm": round(power_target(se1), 3),
                    "power_target_5pct_excovid_holm": round(power_target(se1_exnorm), 3),
                    "power_target_5pct_excovid_holm_fulldev_denom": round(power_target(se1_ex), 3),
                })
                if D == 400 and P == 8:
                    se_ql_ex = phase_averaged_block_se(dql[excovid_mask], stride, D, 25, 1000, aux_rng)
                    excovid_qlike[pname] = round(Z_HOLM_M4 * se_ql_ex, 4)
                    final_pair_results[pname] = {
                        **{k: v for k, v in pair_rows[-1].items() if k != "pair"}
                    }

            metric_names = [k for k in pair_rows[0] if k != "pair"]
            for label in ("B6_vs_B1", "MEDIAN_5_PAIRS"):
                if label == "B6_vs_B1":
                    metrics = {k: pair_rows[0][k] for k in metric_names}
                else:
                    metrics = {k: round(float(np.median([r[k] for r in pair_rows])), 4) for k in metric_names}
                rows.append({
                    "schedule": sched, "D_dates": D, "P_portfolios": P,
                    "portfolios": "+".join(pids), "baseline_pair": label,
                    **metrics,
                    "exp_exc_95_per_port": exp_exc_95,
                    "exp_exc_99_per_port": exp_exc_99,
                    "kupiec_power_2x_exact": kup_pwr,
                })

    # Longer non-crypto history (2015-2022) sensitivity for B6_vs_B1 at D=200 and D=400 daily
    nc_sens = {}
    d1_nc = np.mean([
        (losses_nc["pinball_1d_95"]["B6_Ens"][p] - losses_nc["pinball_1d_95"]["B1_HS"][p]) / np.mean(losses_nc["pinball_1d_95"]["B6_Ens"][p])
        for p in ("P2", "P4", "P6")
    ], axis=0)
    dql_nc = np.mean([
        losses_nc["qlike_10d_sum"]["B6_Ens"][p] - losses_nc["qlike_10d_sum"]["B1_HS"][p]
        for p in ("P2", "P4", "P6")
    ], axis=0)
    for D_nc in (100, 200, 250, 400):
        se_nc = phase_averaged_block_se(d1_nc, 1, D_nc, 15, 2000, boot_rng)
        se_ql_nc = phase_averaged_block_se(dql_nc, 1, D_nc, 25, 2000, boot_rng)
        nc_sens[f"daily_D{D_nc}_P2_P4_P6"] = {
            "mde_1d_95_holm_pct": round(Z_HOLM_M4 * se_nc * 100.0, 2),
            "mde_10d_qlike_sum_holm": round(Z_HOLM_M4 * se_ql_nc, 4),
        }

    out_dir = ROOT / "results/stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "power_protocol.csv", index=False)

    summary = {
        "dev_window": [str(DEV_START.date()), str(DEV_END.date())],
        "n_dev_daily_dates": len(dev_dates),
        "provisional_theta_p_80pct": theta_p,
        "random_portfolio_weights": rand_w,
        "observed_baseline_gaps_P1_P8": obs_gaps,
        "observed_baseline_gaps_P1_P8_excovid": obs_gaps_ex,
        "observed_baseline_gaps_P1_P8_excovid_fulldev_denom": obs_gaps_ex_full,
        "excovid_denominator_ratios": {
            pid: round(float(np.mean(losses["pinball_1d_95"]["B6_Ens"][pid]) /
                             np.mean(losses["pinball_1d_95"]["B6_Ens"][pid][excovid_mask])), 4)
            for pid in all_pids
        },
        "n_development_dates_excovid": int(excovid_mask.sum()),
        "regime_volatility_threshold_provisional": round(regime_threshold, 6),
        "regime_high_share_full_dev": round(float(regime_high.mean()), 4),
        "regime_high_share_excovid": round(float(regime_high[excovid_mask].mean()), 4),
        "e2_design": {"portfolios": list(E2_PORTS), "dates_per_window": E2_DATES,
                      "post_window_days": POST_WINDOW_DAYS, "pre_window_days": PRE_WINDOW_DAYS,
                      "mde": e2_design},
        "final_design_all_pairs": final_pair_results,
        "final_design_qlike_excovid_holm": excovid_qlike,
        "cross_portfolio_corr_B6_minus_B1": corr_8x8.to_dict(),
        "noncrypto_2015_2022_sensitivity_B6_vs_B1": nc_sens,
        "mean_pinball_1d_95_x100": {
            m: {p: round(float(np.mean(losses["pinball_1d_95"][m][p]) * 100.0), 4) for p in all_pids}
            for m in ("B1_HS", "B3_EWMA", "B4a_GARCH_t", "B5_FHS", "B6_Ens", "B_HAR")
        },
        "mean_qlike_10d_sum": {
            m: {p: round(float(np.mean(losses["qlike_10d_sum"][m][p])), 4) for p in all_pids}
            for m in ("B1_HS", "B3_EWMA", "B4a_GARCH_t", "B5_FHS", "B6_Ens", "B_HAR")
        },
    }
    (out_dir / "dev_baseline_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Wrote {len(df)} rows to power_protocol.csv")
    print("OBSERVED BASELINE GAPS (P1-P8):", json.dumps(obs_gaps, indent=2))
    print("PROVISIONAL THETA_P:", theta_p)
    print("CROSS-PORTFOLIO CORR (B6-B1):\n" + corr_8x8.to_string())
    print("NON-CRYPTO 2015-2022 SENSITIVITY:", json.dumps(nc_sens, indent=2))
    print("POWER GRID (P=8, B6_vs_B1 & MEDIAN_5_PAIRS):\n" + df[df["P_portfolios"] == 8][
        ["schedule", "D_dates", "baseline_pair", "mde_1d_95_holm_pct", "mde_1d_95_unadj_pct", "mde_1d_95_excovid_holm_pct", "mde_e2_did_unadj_pct", "mde_10d_qlike_sum_holm", "kupiec_power_2x_exact"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
