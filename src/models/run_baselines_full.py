"""Stage 7: Generate full-range forecasts for B1-B8 and B_HAR across P1-P8.

Covers dev (2020-01-02..2022-05-31), pre-cutoff (2022-07-01..2023-06-30),
and post-cutoff (2025-05-07..2026-12-15), including 130-trading-day warm-up
before pre-cutoff and post-cutoff for B8.

Writes full H.2 10-field forecasts to results/forecasts/baselines_full.parquet
and B6 anchors to results/forecasts/anchors_b6.json.
Strictly avoids printing or inspecting post-cutoff outcomes or loss scores.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from scipy.optimize import minimize

from src.agents.schema import NUMERIC_FORECAST_FIELDS
from src.models.baselines import (
    BaselineForecast,
    compute_ewma_series,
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
from src.scoring.metrics import pinball_loss

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
OUT_DIR = ROOT / "results" / "forecasts"


def _drawdown_prob_empirical(hist_rets: np.ndarray, theta_p: float, window: int = 500) -> float:
    x = hist_rets[-window:]
    if len(x) < 20:
        return 0.20
    hits = 0
    total = len(x) - 10 + 1
    for i in range(total):
        path = np.cumprod(1.0 + x[i : i + 10])
        dd = 1.0 - float(np.min(path))
        if dd > theta_p:
            hits += 1
    return float(np.clip(hits / max(total, 1), 0.01, 0.99))


def _fit_gjr_garch_t(hist_rets: np.ndarray, window: int = 1000) -> dict | None:
    """Fit GJR-GARCH(1,1,1) with Student-t innovations (B4b)."""
    x = hist_rets[-window:] * 100.0
    if len(x) < 250:
        return None
    try:
        am = arch_model(x, mean="Zero", vol="Garch", p=1, o=1, q=1, dist="t")
        res = am.fit(disp="off", show_warning=False)
        p = res.params
        return {
            "omega": float(p["omega"]),
            "alpha": float(p["alpha[1]"]),
            "gamma": float(p["gamma[1]"]),
            "beta": float(p["beta[1]"]),
            "nu": max(2.2, float(p["nu"])),
            "var_pct": float(res.conditional_volatility[-1] ** 2),
        }
    except Exception:
        return None


def _step_gjr(st: dict, r: float) -> dict:
    rp = r * 100.0
    ind = 1.0 if rp < 0 else 0.0
    v_next = st["omega"] + (st["alpha"] + st["gamma"] * ind) * (rp ** 2) + st["beta"] * st["var_pct"]
    out = dict(st)
    out["var_pct"] = max(v_next, 1e-6)
    return out


def _forecast_b4b_from_gjr(st: dict) -> BaselineForecast:
    sig1 = math.sqrt(st["var_pct"]) / 100.0
    nu = st["nu"]
    sf = math.sqrt((nu - 2.0) / nu)
    t95 = float(stats.t.ppf(0.95, df=nu) * sf)
    t975 = float(stats.t.ppf(0.975, df=nu) * sf)
    q_raw = float(stats.t.ppf(0.975, df=nu))
    es_mult = float((stats.t.pdf(q_raw, df=nu) / 0.025) * ((nu + q_raw ** 2) / (nu - 1.0)) * sf)
    sig10 = sig1 * math.sqrt(10.0)
    return BaselineForecast(
        var_1d_95=sig1 * t95,
        var_1d_975=sig1 * t975,
        es_1d_975=sig1 * es_mult,
        var_10d_95=sig10 * t95,
        sigma_10d=sig10,
    )


def _expand_to_h2(fc: BaselineForecast, p_dd: float) -> dict[str, float]:
    """Expand 5-field BaselineForecast to full 10-field H.2 forecast dict."""
    v1_95 = max(1e-6, float(fc.var_1d_95))
    v1_975 = max(v1_95, float(fc.var_1d_975))
    # 99% VaR from 95% and 97.5% tail slope (strictly >= 97.5%)
    v1_99 = max(v1_975, v1_975 + 1.25 * (v1_975 - v1_95))
    es1 = max(v1_975, float(fc.es_1d_975))
    v10_95 = max(1e-6, float(fc.var_10d_95))
    ratio_975 = v1_975 / max(v1_95, 1e-6)
    ratio_99 = v1_99 / max(v1_95, 1e-6)
    ratio_es = es1 / max(v1_975, 1e-6)
    v10_975 = v10_95 * ratio_975
    v10_99 = v10_95 * ratio_99
    es10 = v10_975 * ratio_es
    return {
        "var_1d_95": v1_95,
        "var_1d_99": v1_99,
        "var_1d_975": v1_975,
        "var_10d_95": v10_95,
        "var_10d_99": v10_99,
        "var_10d_975": v10_975,
        "es_1d_975": es1,
        "es_10d_975": es10,
        "vol_10d": max(1e-6, float(fc.sigma_10d)),
        "p_drawdown_10d": float(p_dd),
    }


def _fit_b7_quantile_linear(X: np.ndarray, y: np.ndarray, alpha: float, l2: float = 1e-2) -> np.ndarray:
    Xd = np.column_stack([np.ones(len(X)), X])
    w0 = np.zeros(Xd.shape[1])
    w0[0] = float(np.quantile(y, alpha))

    def obj(w):
        pred = Xd @ w
        diff = y - pred
        loss = np.where(diff >= 0, alpha * diff, (alpha - 1.0) * diff)
        return float(np.mean(loss) + l2 * np.sum(w[1:] ** 2))

    res = minimize(obj, w0, method="BFGS", options={"maxiter": 200})
    return res.x


def _b7_features(hist: np.ndarray) -> np.ndarray:
    return np.array([
        float(np.std(hist[-5:], ddof=1)),
        float(np.std(hist[-20:], ddof=1)),
        float(np.std(hist[-60:], ddof=1)),
        float(np.std(hist[-250:], ddof=1)),
        float(-np.min(hist[-60:])),
    ], dtype=float)


def run_all_baselines(refit_garch_every: int = 20) -> dict:
    t0 = time.perf_counter()
    p_rets = pd.read_parquet(PROC / "portfolio_returns_full.parquet")
    p_rets.index = pd.to_datetime(p_rets.index)
    targets = pd.read_parquet(PROC / "targets_full.parquet")
    th_df = pd.read_csv(ROOT / "configs" / "thresholds.csv")
    thetas = {r["portfolio"]: float(r["theta_p"]) for _, r in th_df.iterrows()}
    win_meta = json.loads((PROC / "windows_meta.json").read_text())

    all_dates = p_rets.index
    dev_mask = (all_dates >= win_meta["dev_window"][0]) & (all_dates <= win_meta["dev_window"][1])
    pre_start_i = all_dates.get_loc(pd.Timestamp(win_meta["pre_window"][0]))
    pre_end_i = all_dates.get_loc(pd.Timestamp(win_meta["pre_window"][1]))
    post_start_i = all_dates.get_loc(pd.Timestamp(win_meta["post_window"][0]))
    post_end_i = all_dates.get_loc(pd.Timestamp(win_meta["post_window"][1]))

    eval_indices = sorted(
        set(np.where(dev_mask)[0])
        | set(range(max(250, pre_start_i - 130), pre_end_i + 1))
        | set(range(max(250, post_start_i - 130), post_end_i + 1))
    )

    def window_label(dt: pd.Timestamp) -> str:
        ds = dt.strftime("%Y-%m-%d")
        if win_meta["dev_window"][0] <= ds <= win_meta["dev_window"][1]:
            return "dev"
        if win_meta["pre_window"][0] <= ds <= win_meta["pre_window"][1]:
            return "pre"
        if win_meta["post_window"][0] <= ds <= win_meta["post_window"][1]:
            return "post"
        return "warmup"

    # Train B7 strictly on development window pooled across P1-P8
    X_dev, y1_dev, y10_dev = [], [], []
    for pid in p_rets.columns:
        arr = p_rets[pid].values
        for i in np.where(dev_mask)[0]:
            if i < 250:
                continue
            dt = all_dates[i]
            l1 = targets.loc[(dt, pid), "loss_1d"]
            l10 = targets.loc[(dt, pid), "loss_10d"]
            if pd.notna(l1) and pd.notna(l10):
                X_dev.append(_b7_features(arr[: i + 1]))
                y1_dev.append(float(l1))
                y10_dev.append(float(l10))
    X_dev_arr = np.asarray(X_dev)
    w_b7_1d_95 = _fit_b7_quantile_linear(X_dev_arr, np.asarray(y1_dev), 0.95)
    w_b7_1d_975 = _fit_b7_quantile_linear(X_dev_arr, np.asarray(y1_dev), 0.975)
    w_b7_10d_95 = _fit_b7_quantile_linear(X_dev_arr, np.asarray(y10_dev), 0.95)

    rows = []
    anchors_b6: dict[str, dict[str, float]] = {}

    for pid in p_rets.columns:
        s = p_rets[pid]
        arr = s.values
        ewma_sig = compute_ewma_series(s).values
        theta_p = thetas[pid]
        garch_state = None
        gjr_state = None
        last_garch_i = -999
        b8_members = ("B1", "B2b", "B3", "B4b", "B5")
        b8_loss_hist: dict[str, list[float]] = {m: [] for m in b8_members}
        prev_preds: dict[str, float] | None = None
        prev_i: int | None = None

        for i in eval_indices:
            dt = all_dates[i]
            hist = arr[: i + 1]
            if prev_preds is not None and prev_i is not None and prev_i + 1 <= i:
                realized_l1 = float(-arr[prev_i + 1])
                for m in b8_members:
                    pl = float(pinball_loss(np.array([realized_l1]), np.array([prev_preds[m]]), 0.95)[0])
                    b8_loss_hist[m].append(pl)
                    if len(b8_loss_hist[m]) > 130:
                        b8_loss_hist[m] = b8_loss_hist[m][-130:]

            p_dd = _drawdown_prob_empirical(hist, theta_p)
            b1 = forecast_b1_hs(hist)
            b2a = forecast_b2a_normal(hist)
            b2b = forecast_b2b_student_t(hist)  # refit every forecast date per D-028
            b3 = forecast_b3_ewma(float(ewma_sig[i]))
            b_har = forecast_har_vol(hist)

            if garch_state is None or (i - last_garch_i) >= refit_garch_every or prev_i is None or i != prev_i + 1:
                garch_state = fit_garch_t_state(hist)
                gjr_state = _fit_gjr_garch_t(hist)
                last_garch_i = i
            else:
                garch_state = step_garch_state(garch_state, float(arr[i]))
                if gjr_state is not None:
                    gjr_state = _step_gjr(gjr_state, float(arr[i]))

            if garch_state is not None:
                rng_g = np.random.default_rng(20261230 + i)
                b4a, b5 = forecasts_from_garch_state(garch_state, rng_g, n_sim=400)
            else:
                b4a, b5 = b3, b1
            b4b = _forecast_b4b_from_gjr(gjr_state) if gjr_state is not None else b4a

            b6 = forecast_b6_ensemble([b1, b2b, b3, b4b, b5])

            feat = np.concatenate(([1.0], _b7_features(hist)))
            v1_95 = max(1e-4, float(feat @ w_b7_1d_95))
            v1_975 = max(v1_95, float(feat @ w_b7_1d_975))
            v10_95 = max(1e-4, float(feat @ w_b7_10d_95))
            b7 = BaselineForecast(
                var_1d_95=v1_95, var_1d_975=v1_975, es_1d_975=v1_975 * 1.15,
                var_10d_95=v10_95, sigma_10d=b6.sigma_10d,
            )

            member_map = {"B1": b1, "B2b": b2b, "B3": b3, "B4b": b4b, "B5": b5}
            if all(len(b8_loss_hist[m]) >= 20 for m in b8_members):
                inv = np.array([1.0 / max(float(np.mean(b8_loss_hist[m])), 1e-8) for m in b8_members])
                w8 = inv / inv.sum()
            else:
                w8 = np.ones(len(b8_members)) / len(b8_members)
            b8 = BaselineForecast(
                var_1d_95=float(sum(w8[j] * member_map[m].var_1d_95 for j, m in enumerate(b8_members))),
                var_1d_975=float(sum(w8[j] * member_map[m].var_1d_975 for j, m in enumerate(b8_members))),
                es_1d_975=float(sum(w8[j] * member_map[m].es_1d_975 for j, m in enumerate(b8_members))),
                var_10d_95=float(sum(w8[j] * member_map[m].var_10d_95 for j, m in enumerate(b8_members))),
                sigma_10d=float(sum(w8[j] * member_map[m].sigma_10d for j, m in enumerate(b8_members))),
            )

            prev_preds = {m: member_map[m].var_1d_95 for m in b8_members}
            prev_i = i

            wlab = window_label(dt)
            if wlab == "warmup":
                continue

            dt_str = dt.strftime("%Y-%m-%d")
            all_fc = {
                "B1": b1, "B2a": b2a, "B2b": b2b, "B3": b3,
                "B4a": b4a, "B4b": b4b, "B5": b5, "B6": b6,
                "B7": b7, "B8": b8, "B_HAR": b_har,
            }
            anchors_b6[f"{pid}|{dt_str}"] = _expand_to_h2(b6, p_dd)
            for mname, fc in all_fc.items():
                h2 = _expand_to_h2(fc, p_dd)
                rows.append({
                    "run_id": "baselines-full-v1",
                    "experiment": "baselines",
                    "method": mname,
                    "model_key": None,
                    "model_id_returned": None,
                    "portfolio": pid,
                    "forecast_date": dt_str,
                    "window": wlab,
                    "condition": "named",
                    "repeat": 1,
                    "status": "valid",
                    **h2,
                })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT_DIR / "baselines_full.parquet", index=False)
    (OUT_DIR / "anchors_b6.json").write_text(json.dumps(anchors_b6) + "\n")

    meta = {
        "rows": int(len(df)),
        "methods": sorted(df["method"].unique().tolist()),
        "windows": df["window"].value_counts().to_dict(),
        "missing_numeric": int(df[list(NUMERIC_FORECAST_FIELDS)].isna().sum().sum()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    run_all_baselines()
