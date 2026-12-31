"""Recompute final v2 power analysis strictly on the development window (Spec v2 Sections 2.3 & 4.3).

Computes full-dev (2020-01-02..2022-05-31) and ex-COVID (2020-06-01..2022-05-31)
scale-normalized 1d 95% VaR pinball loss differentials, Newey-West HAC (lag=14)
SE scaled to D=404 post-cutoff days, Holm m=2 MDE (z=3.0830), unadjusted MDE (z=2.8016),
and TOST +/-5.0% equivalence power at alpha=0.05.
Zero post-cutoff data touched.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from src.scoring.metrics import pinball_loss

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
FC = ROOT / "results" / "forecasts"
STATS = ROOT / "results" / "stats"
CFG = ROOT / "configs"

D_POST = 404
NW_LAG = 14
Z_HOLM_M2 = float(stats.norm.ppf(1.0 - 0.05 / 4.0) + stats.norm.ppf(0.80))  # 3.0830
Z_UNADJ = float(stats.norm.ppf(1.0 - 0.05 / 2.0) + stats.norm.ppf(0.80))    # 2.8016
Z_TOST = float(stats.norm.ppf(0.95))                                         # 1.6449
DELTA_EQ = 0.05


def nw_se_mean(d: np.ndarray, lag: int = NW_LAG) -> float:
    """Bartlett Newey-West HAC standard error of sample mean of d."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    dc = d - d.mean()
    gamma0 = float(np.dot(dc, dc) / n)
    lrv = gamma0
    for l in range(1, min(lag, n - 1) + 1):
        w = 1.0 - l / (lag + 1.0)
        gl = float(np.dot(dc[l:], dc[:-l]) / n)
        lrv += 2.0 * w * gl
    lrv = max(lrv, 1e-18)
    return math.sqrt(lrv / n)


def tost_power_at_zero(se: float, delta: float = DELTA_EQ) -> float:
    """Power of TOST +/-delta at alpha=0.05 when true mean difference is 0."""
    if se <= 0:
        return 1.0
    # Reject iff |d_bar| < delta - z_{0.95} * se
    crit = delta / se - Z_TOST
    if crit <= 0:
        return 0.0
    return float(max(0.0, 2.0 * stats.norm.cdf(crit) - 1.0))


def main() -> None:
    df = pd.read_parquet(FC / "baselines_v2.parquet")
    df = df[df["window"] == "dev"].copy()
    targets = pd.read_parquet(PROC / "targets_full.parquet").reset_index()
    targets["forecast_date"] = pd.to_datetime(targets["date"]).dt.strftime("%Y-%m-%d")

    m = df.merge(targets[["forecast_date", "portfolio", "loss_1d"]], on=["forecast_date", "portfolio"], how="inner")
    m["ql95"] = pinball_loss(m["loss_1d"].values, m["var_1d_95"].values, level=0.95)

    # Full-dev and Ex-COVID B6 denominators per portfolio
    b6_full = m[m["model"] == "B6"].groupby("portfolio")["ql95"].mean().to_dict()
    b6_ex = m[(m["model"] == "B6") & (m["forecast_date"] >= "2020-06-01")].groupby("portfolio")["ql95"].mean().to_dict()

    pairs = [("B8", "B6"), ("B9", "B6"), ("B5", "B6"), ("B9", "B8")]
    rows = []
    for a, b in pairs:
        pa = m[m["model"] == a].pivot(index="forecast_date", columns="portfolio", values="ql95").sort_index()
        pb = m[m["model"] == b].pivot(index="forecast_date", columns="portfolio", values="ql95").sort_index()
        ports = sorted(pa.columns.tolist())

        # Full dev panel daily d_t
        denom_full = np.array([b6_full[p] for p in ports])
        d_full = np.mean((pa[ports].values - pb[ports].values) / denom_full, axis=1)
        n_full = len(d_full)
        se_full_dev = nw_se_mean(d_full, NW_LAG)
        se_full_404 = se_full_dev * math.sqrt(n_full / D_POST)

        # Ex-COVID panel daily d_t (own ex-COVID B6 denom)
        ex_mask = pa.index >= "2020-06-01"
        denom_ex = np.array([b6_ex[p] for p in ports])
        d_ex = np.mean((pa.loc[ex_mask, ports].values - pb.loc[ex_mask, ports].values) / denom_ex, axis=1)
        n_ex = len(d_ex)
        se_ex_dev = nw_se_mean(d_ex, NW_LAG)
        se_ex_404 = se_ex_dev * math.sqrt(n_ex / D_POST)

        rows.append({
            "comparison": f"{a} vs {b}",
            "n_dev_full": n_full,
            "full_dev_gap_pct": round(float(d_full.mean() * 100.0), 3),
            "full_dev_se_404_pct": round(se_full_404 * 100.0, 3),
            "full_dev_mde_holm_m2_pct": round(Z_HOLM_M2 * se_full_404 * 100.0, 3),
            "n_dev_excovid": n_ex,
            "excovid_gap_pct": round(float(d_ex.mean() * 100.0), 3),
            "excovid_se_404_pct": round(se_ex_404 * 100.0, 3),
            "excovid_mde_holm_m2_pct": round(Z_HOLM_M2 * se_ex_404 * 100.0, 3),
            "excovid_mde_unadj_pct": round(Z_UNADJ * se_ex_404 * 100.0, 3),
            "excovid_tost_5pct_power": round(tost_power_at_zero(se_ex_404), 4),
        })

    out_df = pd.DataFrame(rows)
    out_path = STATS / "power_protocol_v2.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved {out_path} (D={D_POST}, NW lag={NW_LAG}, z_holm_m2={Z_HOLM_M2:.4f}):")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
