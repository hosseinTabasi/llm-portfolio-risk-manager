"""Weekly non-LLM comparators (B6 9-model equal-weight, B8 trailing-best, B9 normalized Hedge)
and merged baselines_v2.parquet builder (Spec v2 Sections 4.1-4.4 & 12.1, Addendum #3).

Convention (uniform everywhere):
- forecast_date is the ORIGIN date t (forecast made at close of t, predicting t+1 for 1d and t+1..t+10 for 10d).
- At close of weekly decision date t_w, only returns/macro <= t_w and 1-day forecast losses for
  origin dates s <= t_w - 1 (whose targets realized by close of t_w) are observable.
- Weights w_{p,w} decided at close of t_w apply to origin dates t_w through t_{w+1} - 1.
- First partial post-cutoff week: decision at close of 2025-05-07 covering 2025-05-07 and 2025-05-08;
  regular ISO-week-end closes run 2025-05-09 through 2026-12-11 (1 + 84 = 85 post-cutoff decisions).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.scoring.metrics import pinball_loss

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
FC = ROOT / "results" / "forecasts"
STATS = ROOT / "results" / "stats"
CFG = ROOT / "configs"

CANDIDATES = ["B1", "B2a", "B2b", "B3", "B4a", "B4b", "B5", "B_HAR", "B7_QR"]
LINEAR_COLS = [
    "var_1d_95", "var_1d_975", "var_1d_99", "es_1d_975",
    "var_10d_95", "var_10d_975", "var_10d_99", "es_10d_975",
    "p_drawdown_10d",
]
ALL_TARGET_COLS = LINEAR_COLS + ["vol_10d"]

DEV_START = "2020-01-02"
DEV_END = "2022-05-31"
PRE_START = "2022-07-01"
PRE_END = "2023-06-30"
POST_START = "2025-05-07"
POST_END = "2026-12-14"


def update_b9_hedge_weights(
    w_prev: np.ndarray,
    week_model_ql95: np.ndarray,
    dev_b6_mean_ql95: float,
    eta: float,
    gamma: float,
) -> np.ndarray:
    """Cesa-Bianchi & Lugosi (2006) Exponentially Weighted Average with fixed-share mixing."""
    k = len(w_prev)
    ell = week_model_ql95 / max(dev_b6_mean_ql95, 1e-12)
    log_w = np.log(np.maximum(w_prev, 1e-15)) - eta * ell
    log_w -= np.max(log_w)
    w_raw = np.exp(log_w)
    w_norm = w_raw / np.sum(w_raw)
    w_new = (1.0 - gamma) * w_norm + gamma / float(k)
    return w_new / np.sum(w_new)


def build_weekly_decision_dates(all_dates: list[str]) -> list[str]:
    """Return sorted weekly decision dates t_w across all_dates:
    - Every last NYSE trading day of each ISO week, PLUS
    - Explicit first partial post-cutoff week decision date 2025-05-07 (Addendum #3),
      and the first available date all_dates[0] so every date has an active decision.
    """
    s = pd.Series(pd.to_datetime(all_dates))
    iso = s.dt.isocalendar()
    week_ends = s.groupby([iso["year"], iso["week"]]).max().dt.strftime("%Y-%m-%d").tolist()
    dec = set(week_ends)
    dec.add(all_dates[0])
    if POST_START in all_dates:
        dec.add(POST_START)
    # Remove any week_end that is strictly after 2026-12-11 (2026-12-14 is Monday of partial final week,
    # covered by Friday 2026-12-11 per Spec Section 4.1!)
    if "2026-12-14" in dec and "2026-12-11" in dec:
        dec.discard("2026-12-14")
    return sorted(dec)


def combine_row_from_weights(cand_vals: dict[str, np.ndarray], w: np.ndarray) -> dict[str, float]:
    """Apply Section 4.4 exact convex combination formulas."""
    out: dict[str, float] = {}
    for col in LINEAR_COLS:
        out[col] = float(np.dot(w, cand_vals[col]))
    out["vol_10d"] = float(np.sqrt(np.dot(w, cand_vals["vol_10d"] ** 2)))
    return out


def build_b6_9model(cand_df: pd.DataFrame) -> pd.DataFrame:
    """Exact 9-model equal-weight ensemble B6 (Section 4.4: variance pooling for vol_10d)."""
    w = np.full(len(CANDIDATES), 1.0 / len(CANDIDATES), dtype=float)
    piv_lin = {
        col: cand_df.pivot(index=["forecast_date", "portfolio"], columns="model", values=col)[CANDIDATES]
        for col in LINEAR_COLS
    }
    piv_vol = cand_df.pivot(index=["forecast_date", "portfolio"], columns="model", values="vol_10d")[CANDIDATES]
    win_s = cand_df.drop_duplicates(["forecast_date", "portfolio"]).set_index(["forecast_date", "portfolio"])["window"]

    idx = piv_vol.index
    out = pd.DataFrame(index=idx)
    for col in LINEAR_COLS:
        out[col] = piv_lin[col].values @ w
    out["vol_10d"] = np.sqrt((piv_vol.values ** 2) @ w)
    out["window"] = win_s.reindex(idx).values
    out["model"] = "B6"
    out["fallback_flag"] = False
    out = out.reset_index()
    cols = ["forecast_date", "portfolio", "model", "window"] + ALL_TARGET_COLS + ["fallback_flag"]
    return out[cols]


def compute_candidate_ql95_panel(
    cand_df: pd.DataFrame,
    targets: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Return {portfolio: DataFrame(index=forecast_date, columns=CANDIDATES)} of daily 1d 95% pinball losses."""
    t_map = targets.copy()
    t_map["forecast_date"] = pd.to_datetime(t_map["date"]).dt.strftime("%Y-%m-%d")
    m = cand_df[["forecast_date", "portfolio", "model", "var_1d_95"]].merge(
        t_map[["forecast_date", "portfolio", "loss_1d"]],
        on=["forecast_date", "portfolio"],
        how="left",
    )
    m["ql95"] = pinball_loss(m["loss_1d"].values, m["var_1d_95"].values, level=0.95)
    out: dict[str, pd.DataFrame] = {}
    for pid, grp in m.groupby("portfolio"):
        piv = grp.pivot(index="forecast_date", columns="model", values="ql95")[CANDIDATES].sort_index()
        out[pid] = piv
    return out


def compute_weekly_b8_weights(
    ql_by_port: dict[str, pd.DataFrame],
    all_dates: list[str],
    decision_dates: list[str],
) -> dict[tuple[str, str], np.ndarray]:
    """At each decision date t_w, choose k* = argmin mean QL95 over trailing 130 completed days <= t_w - 1."""
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    weights: dict[tuple[str, str], np.ndarray] = {}
    K = len(CANDIDATES)
    for pid, ql_df in ql_by_port.items():
        vals = ql_df.reindex(all_dates).values  # (T, K)
        for tw in decision_dates:
            idx = date_to_idx[tw]
            if idx == 0:
                w = np.full(K, 1.0 / K)
            else:
                start = max(0, idx - 130)
                hist = vals[start:idx]  # strictly <= t_w - 1
                means = np.nanmean(hist, axis=0)
                k_star = int(np.argmin(means))
                w = np.zeros(K, dtype=float)
                w[k_star] = 1.0
            weights[(pid, tw)] = w
    return weights


def compute_weekly_b9_weights(
    ql_by_port: dict[str, pd.DataFrame],
    dev_b6_means: dict[str, float],
    all_dates: list[str],
    decision_dates: list[str],
    eta: float,
    gamma: float,
) -> dict[tuple[str, str], np.ndarray]:
    """Run B9 weekly normalized Hedge continuously across decision_dates, with w=1/9 at start
    (and clean 130-day warmup before Dev, Pre, and Post since all_dates starts 2019-06-03).
    At each decision date t_w, updates using strictly completed days [t_{w-1} .. t_w - 1].
    """
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    K = len(CANDIDATES)
    weights: dict[tuple[str, str], np.ndarray] = {}
    for pid, ql_df in ql_by_port.items():
        vals = ql_df.reindex(all_dates).values
        mu = float(dev_b6_means[pid])
        w = np.full(K, 1.0 / K, dtype=float)
        prev_idx = 0
        for i, tw in enumerate(decision_dates):
            cur_idx = date_to_idx[tw]
            if i > 0 and cur_idx > prev_idx:
                week_slice = vals[prev_idx:cur_idx]  # strictly completed origin dates <= t_w - 1
                week_mean = np.nanmean(week_slice, axis=0)
                w = update_b9_hedge_weights(w, week_mean, mu, eta, gamma)
            weights[(pid, tw)] = w.copy()
            prev_idx = cur_idx
    return weights


def apply_weekly_weights_to_daily(
    cand_df: pd.DataFrame,
    all_dates: list[str],
    decision_dates: list[str],
    weekly_weights: dict[tuple[str, str], np.ndarray],
    model_name: str,
) -> pd.DataFrame:
    """Map weekly weights w_{p, t_w} to every daily origin date t in [t_w, t_{w+1} - 1]."""
    # Map each daily date to its active decision date t_w <= t
    dec_arr = np.array(decision_dates)
    active_dec = {}
    for d in all_dates:
        pos = int(np.searchsorted(dec_arr, d, side="right")) - 1
        active_dec[d] = decision_dates[max(0, pos)]

    piv_all = {
        col: cand_df.pivot(index=["forecast_date", "portfolio"], columns="model", values=col)[CANDIDATES]
        for col in ALL_TARGET_COLS
    }
    win_s = cand_df.drop_duplicates(["forecast_date", "portfolio"]).set_index(["forecast_date", "portfolio"])["window"]
    idx = piv_all["var_1d_95"].index

    # Build weight matrix aligned with idx
    W = np.vstack([weekly_weights[(pid, active_dec[d])] for d, pid in idx])
    out = pd.DataFrame(index=idx)
    for col in LINEAR_COLS:
        out[col] = np.sum(piv_all[col].values * W, axis=1)
    out["vol_10d"] = np.sqrt(np.sum((piv_all["vol_10d"].values ** 2) * W, axis=1))
    out["window"] = win_s.reindex(idx).values
    out["model"] = model_name
    out["fallback_flag"] = False
    out = out.reset_index()
    cols = ["forecast_date", "portfolio", "model", "window"] + ALL_TARGET_COLS + ["fallback_flag"]
    return out[cols]


def tune_b9_on_dev(
    cand_df: pd.DataFrame,
    ql_by_port: dict[str, pd.DataFrame],
    dev_b6_means: dict[str, float],
    all_dates: list[str],
    decision_dates: list[str],
    targets: pd.DataFrame,
) -> tuple[float, float, pd.DataFrame]:
    """Grid-search eta x gamma STRICTLY on the development window (2020-01-02..2022-05-31)."""
    dev_dates = [d for d in all_dates if DEV_START <= d <= DEV_END]
    t_dev = targets.copy()
    t_dev["forecast_date"] = pd.to_datetime(t_dev["date"]).dt.strftime("%Y-%m-%d")
    t_dev = t_dev[t_dev["forecast_date"].isin(dev_dates)][["forecast_date", "portfolio", "loss_1d"]]
    cand_dev = cand_df[cand_df["forecast_date"].isin(dev_dates)]

    # Restrict decision_dates for dev evaluation only (still warmed up from 2019-06-03)
    dev_dec = [d for d in decision_dates if d <= DEV_END]
    dev_all = [d for d in all_dates if d <= DEV_END]

    grid_rows = []
    best_loss = float("inf")
    best_pair = (1.0, 0.02)

    for eta in (0.25, 0.5, 1.0, 2.0, 5.0):
        for gamma in (0.0, 0.02, 0.05):
            w_map = compute_weekly_b9_weights(ql_by_port, dev_b6_means, dev_all, dev_dec, eta, gamma)
            b9_dev = apply_weekly_weights_to_daily(cand_dev, dev_dates, dev_dec, w_map, "B9")
            m = b9_dev[["forecast_date", "portfolio", "var_1d_95"]].merge(
                t_dev, on=["forecast_date", "portfolio"], how="inner"
            )
            ql = pinball_loss(m["loss_1d"].values, m["var_1d_95"].values, level=0.95)
            panel_mean = float(np.mean(ql))
            # Also compute scale-normalized mean relative to B6
            m["ql"] = ql
            m["norm_ql"] = m.apply(lambda r: r["ql"] / dev_b6_means[r["portfolio"]], axis=1)
            norm_mean = float(m["norm_ql"].mean())
            grid_rows.append({
                "eta": eta,
                "gamma": gamma,
                "dev_panel_mean_ql95": panel_mean,
                "dev_norm_mean_vs_b6": norm_mean,
            })
            if panel_mean < best_loss:
                best_loss = panel_mean
                best_pair = (eta, gamma)

    grid_df = pd.DataFrame(grid_rows).sort_values("dev_panel_mean_ql95").reset_index(drop=True)
    return best_pair[0], best_pair[1], grid_df


def main() -> None:
    base7 = pd.read_parquet(FC / "baselines_full.parquet").copy()
    b7 = pd.read_parquet(FC / "b7_qr_full.parquet").copy()
    targets = pd.read_parquet(PROC / "targets_full.parquet").reset_index()

    # Normalize schema from baselines_full.parquet (uses method/flags)
    if "model" not in base7.columns:
        base7["model"] = base7["method"]
    if "fallback_flag" not in base7.columns:
        base7["fallback_flag"] = base7["flags"].astype(str).str.contains("fallback", na=False)

    # Retain dc01b0c 7-model B6 as B6_7
    b6_7 = base7[base7["model"] == "B6"].copy()
    b6_7["model"] = "B6_7"

    cand8 = base7[base7["model"] != "B6"].copy()
    cand_df = pd.concat([cand8, b7], ignore_index=True)
    assert set(cand_df["model"].unique()) == set(CANDIDATES)

    all_dates = sorted(cand_df["forecast_date"].unique().tolist())
    decision_dates = build_weekly_decision_dates(all_dates)
    post_decs = [d for d in decision_dates if POST_START <= d <= POST_END]
    print(f"Total continuous dates: {len(all_dates)} ({all_dates[0]}..{all_dates[-1]})")
    print(f"Total weekly decision dates: {len(decision_dates)} | Post-cutoff decisions: {len(post_decs)} ({post_decs[0]}..{post_decs[-1]})")
    assert len(post_decs) == 85, f"Expected 85 post-cutoff decisions, got {len(post_decs)}"

    # 1) 9-model B6
    b6_df = build_b6_9model(cand_df)

    # 2) Dev-window B6 mean 1d 95% pinball loss per portfolio (STRICTLY DEV ONLY)
    t_map = targets.copy()
    t_map["forecast_date"] = pd.to_datetime(t_map["date"]).dt.strftime("%Y-%m-%d")
    b6_dev = b6_df[b6_df["window"] == "dev"].merge(
        t_map[["forecast_date", "portfolio", "loss_1d"]], on=["forecast_date", "portfolio"], how="inner"
    )
    b6_dev["ql95"] = pinball_loss(b6_dev["loss_1d"].values, b6_dev["var_1d_95"].values, level=0.95)
    dev_b6_means = {pid: float(g["ql95"].mean()) for pid, g in b6_dev.groupby("portfolio")}
    CFG.mkdir(parents=True, exist_ok=True)
    (CFG / "dev_b6_means_v2.json").write_text(json.dumps(dev_b6_means, indent=2) + "\n")

    # 3) Candidate QL95 panel
    ql_by_port = compute_candidate_ql95_panel(cand_df, targets)

    # 4) B8 trailing-best single model
    b8_w = compute_weekly_b8_weights(ql_by_port, all_dates, decision_dates)
    b8_df = apply_weekly_weights_to_daily(cand_df, all_dates, decision_dates, b8_w, "B8")

    # 5) B9 dev tuning & full series
    eta_star, gamma_star, grid_df = tune_b9_on_dev(cand_df, ql_by_port, dev_b6_means, all_dates, decision_dates, targets)
    STATS.mkdir(parents=True, exist_ok=True)
    grid_df.to_csv(STATS / "b9_dev_tuning.csv", index=False)
    (CFG / "b9_params_v2.json").write_text(
        json.dumps({"eta_star": eta_star, "gamma_star": gamma_star, "tuned_on": "dev_2020-01-02_2022-05-31"}, indent=2) + "\n"
    )
    b9_w = compute_weekly_b9_weights(ql_by_port, dev_b6_means, all_dates, decision_dates, eta_star, gamma_star)
    b9_df = apply_weekly_weights_to_daily(cand_df, all_dates, decision_dates, b9_w, "B9")

    # 6) Save merged baselines_v2.parquet
    cols = ["forecast_date", "portfolio", "model", "window"] + ALL_TARGET_COLS + ["fallback_flag"]
    full_v2 = pd.concat([cand_df[cols], b6_df[cols], b6_7[cols], b8_df[cols], b9_df[cols]], ignore_index=True)
    full_v2 = full_v2.sort_values(["forecast_date", "portfolio", "model"]).reset_index(drop=True)
    out_path = FC / "baselines_v2.parquet"
    full_v2.to_parquet(out_path, index=False)

    print(f"Saved {out_path}: rows={len(full_v2)}, models={sorted(full_v2['model'].unique().tolist())}")
    print(f"B9 frozen dev-tuned params: eta*={eta_star}, gamma*={gamma_star}")
    print("Top 5 B9 dev grid rows:")
    print(grid_df.head(5).to_string(index=False))

    # Print DEV-ONLY calibration summary (NEVER touch pre/post scores!)
    dev_all = full_v2[full_v2["window"] == "dev"].merge(
        t_map[["forecast_date", "portfolio", "loss_1d", "drawdown_event_10d"]],
        on=["forecast_date", "portfolio"],
        how="inner",
    )
    dev_rows = []
    for mname, g in dev_all.groupby("model"):
        ql95 = pinball_loss(g["loss_1d"].values, g["var_1d_95"].values, level=0.95)
        hit95 = float((g["loss_1d"] > g["var_1d_95"]).mean() * 100.0)
        hit99 = float((g["loss_1d"] > g["var_1d_99"]).mean() * 100.0)
        brier = float(((g["p_drawdown_10d"] - g["drawdown_event_10d"]) ** 2).mean())
        pdd_std = float(g["p_drawdown_10d"].std())
        dev_rows.append({
            "model": mname,
            "dev_ql95_bps": round(float(ql95.mean() * 10000), 3),
            "dev_hit95_pct": round(hit95, 2),
            "dev_hit99_pct": round(hit99, 2),
            "dev_brier": round(brier, 4),
            "dev_pdd_std": round(pdd_std, 4),
        })
    dev_tbl = pd.DataFrame(dev_rows).sort_values("dev_ql95_bps")
    dev_tbl.to_csv(STATS / "baselines_v2_dev_calibration.csv", index=False)
    print("\nDEV-WINDOW CALIBRATION SUMMARY (2020-01-02..2022-05-31 ONLY):")
    print(dev_tbl.to_string(index=False))


if __name__ == "__main__":
    main()
