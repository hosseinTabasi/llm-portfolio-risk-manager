"""Model 9: B7_QR — Volatility-Scaled LightGBM Quantile Regression (Spec v2 Section 4.2 + D-035).

Strictly point-in-time expanding-window LightGBM models refit on the first NYSE
trading day of each calendar month:
- 9 strictly lagged features per portfolio p at origin date t:
  [rv_5d, rv_20d, rv_60d, ret_5d, ret_20d, abs_ret_1d, VIXCLS_lag1, T10Y2Y_lag1, BAA10Y_lag1]
- Targets are scaled by strictly point-in-time trailing 20d volatility (rv_20d for 1d,
  rv_20d * sqrt(10) for 10d) so piecewise-constant decision trees generalize across
  volatility regimes (D-035; raw unscaled trees failed the dev hit99 <= 3.5% gate at 3.95%).
- 1-day targets realized strictly <= t -> feature dates s <= t - 1.
- 10-day targets realized strictly <= t -> feature dates s <= t - 10.
- All 10 C.11 outputs computed natively:
  var_1d_{95,975,99}, var_10d_{95,975,99} (isotonic rearrangement + floor 1e-5),
  es_1d_975, es_10d_975 (VaR_975 + empirical mean excess tail over trailing 500 completed days, fallback 1.15*VaR_975),
  vol_10d (LGBMRegressor predicting sqrt(rv10_sum) / (rv_20d * sqrt(10)), rescaled, floor 1e-5),
  p_drawdown_10d (LGBMClassifier predicting 1{dd_10d > theta_p}, clipped [0.01, 0.99]).
"""
from __future__ import annotations

import math
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

from src.models.baselines import derived_seed

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
OUT_B7 = ROOT / "results" / "forecasts" / "b7_qr_full.parquet"
START_FORECAST = "2019-06-03"
END_FORECAST = "2026-12-14"
MIN_TRAIN_ROWS = 300
SQRT10 = math.sqrt(10.0)


def build_features_for_portfolio(
    port_rets: pd.Series,
    macro: pd.DataFrame,
) -> pd.DataFrame:
    """Compute the 9 strictly lagged features at each origin date t (using only <= t)."""
    r = port_rets.astype(float)
    feats = pd.DataFrame(index=r.index)
    feats["rv_5d"] = r.rolling(5, min_periods=5).std(ddof=1)
    feats["rv_20d"] = r.rolling(20, min_periods=20).std(ddof=1)
    feats["rv_60d"] = r.rolling(60, min_periods=60).std(ddof=1)
    feats["ret_5d"] = (1.0 + r).rolling(5, min_periods=5).apply(np.prod, raw=True) - 1.0
    feats["ret_20d"] = (1.0 + r).rolling(20, min_periods=20).apply(np.prod, raw=True) - 1.0
    feats["abs_ret_1d"] = r.abs()
    m = macro.reindex(r.index)
    feats["VIXCLS_lag1"] = m["VIXCLS_lag1"]
    feats["T10Y2Y_lag1"] = m["T10Y2Y_lag1"]
    feats["BAA10Y_lag1"] = m["BAA10Y_lag1"]
    return feats


def _fit_quantile_bundle(X: np.ndarray, y: np.ndarray, seed: int) -> dict[float, lgb.LGBMRegressor]:
    models: dict[float, lgb.LGBMRegressor] = {}
    for q in (0.95, 0.975, 0.99):
        m = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=100,
            max_depth=3,
            num_leaves=7,
            min_child_samples=30,
            learning_rate=0.05,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
        m.fit(X, y)
        models[q] = m
    return models


def _empirical_es_from_var(var_975: float, hist_z: np.ndarray, scale: float) -> float:
    """Compute ES_975 in standardized coordinates so tail excess scales with current regime."""
    z_var = var_975 / scale
    exc = hist_z[hist_z > z_var]
    if len(exc) >= 5:
        return float(var_975 + scale * max(0.0, float(np.mean(exc - z_var))))
    return float(1.15 * var_975)


def run_b7_for_portfolio(
    pid: str,
    port_rets: pd.Series,
    macro: pd.DataFrame,
    targets_p: pd.DataFrame,
    theta_p: float,
    window_map: dict[str, str],
) -> list[dict]:
    feats = build_features_for_portfolio(port_rets, macro)
    all_dates = feats.index
    t_df = targets_p.reindex(all_dates)

    X_all = feats.values.astype(float)
    valid_X = np.all(np.isfinite(X_all), axis=1)
    scale_1d = np.maximum(feats["rv_20d"].values.astype(float), 1e-4)
    scale_10d = scale_1d * SQRT10

    y_l1 = t_df["loss_1d"].values.astype(float)
    y_l10 = t_df["loss_10d"].values.astype(float)
    y_vol10 = np.sqrt(np.maximum(t_df["rv10_sum"].values.astype(float), 0.0))
    y_dd_evt = (t_df["dd_10d"].values.astype(float) > theta_p).astype(int)

    z_l1 = y_l1 / scale_1d
    z_l10 = y_l10 / scale_10d
    z_vol10 = y_vol10 / scale_10d
    valid_10d = np.isfinite(z_l10) & np.isfinite(z_vol10) & np.isfinite(t_df["dd_10d"].values.astype(float))

    start_ts = pd.Timestamp(START_FORECAST)
    end_ts = pd.Timestamp(END_FORECAST)
    eval_idxs = [i for i, d in enumerate(all_dates) if start_ts <= d <= end_ts]

    cur_month: tuple[int, int] | None = None
    q1_models = None
    q10_models = None
    vol_model = None
    dd_model = None

    rows: list[dict] = []
    for idx in eval_idxs:
        dt = all_dates[idx]
        ym = (dt.year, dt.month)
        if ym != cur_month:
            seed = derived_seed(f"B7_QR|{pid}|{dt.strftime('%Y-%m-%d')}")
            m1 = np.zeros(len(all_dates), dtype=bool)
            m1[:idx] = True
            m1 &= valid_X & np.isfinite(z_l1)

            m10 = np.zeros(len(all_dates), dtype=bool)
            if idx >= 10:
                m10[: idx - 9] = True
            m10 &= valid_X & valid_10d

            if int(m1.sum()) < MIN_TRAIN_ROWS or int(m10.sum()) < MIN_TRAIN_ROWS:
                raise RuntimeError(
                    f"B7_QR insufficient training rows for {pid} on {dt.date()}: "
                    f"n1={int(m1.sum())}, n10={int(m10.sum())}, min={MIN_TRAIN_ROWS}"
                )

            q1_models = _fit_quantile_bundle(X_all[m1], z_l1[m1], seed)
            q10_models = _fit_quantile_bundle(X_all[m10], z_l10[m10], seed + 1)

            vol_model = lgb.LGBMRegressor(
                objective="regression",
                max_depth=3,
                num_leaves=7,
                n_estimators=100,
                learning_rate=0.05,
                min_child_samples=30,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                random_state=seed + 2,
                n_jobs=1,
                verbose=-1,
            )
            vol_model.fit(X_all[m10], z_vol10[m10])

            dd_model = lgb.LGBMClassifier(
                objective="binary",
                max_depth=3,
                num_leaves=7,
                n_estimators=80,
                learning_rate=0.05,
                min_child_samples=30,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                random_state=seed + 3,
                n_jobs=1,
                verbose=-1,
            )
            dd_model.fit(X_all[m10], y_dd_evt[m10])
            cur_month = ym

        x_cur = X_all[idx : idx + 1]
        s1 = float(scale_1d[idx])
        s10 = float(scale_10d[idx])

        v1 = np.sort([max(1e-5, float(q1_models[q].predict(x_cur)[0]) * s1) for q in (0.95, 0.975, 0.99)])
        v10 = np.sort([max(1e-5, float(q10_models[q].predict(x_cur)[0]) * s10) for q in (0.95, 0.975, 0.99)])

        h1_start = max(0, idx - 500)
        hist_z1 = z_l1[h1_start:idx]
        hist_z1 = hist_z1[np.isfinite(hist_z1)]
        es1 = _empirical_es_from_var(v1[1], hist_z1, s1)

        h10_end = max(0, idx - 9)
        h10_start = max(0, h10_end - 500)
        hist_z10 = z_l10[h10_start:h10_end]
        hist_z10 = hist_z10[np.isfinite(hist_z10)]
        es10 = _empirical_es_from_var(v10[1], hist_z10, s10)

        vol10 = max(1e-5, float(vol_model.predict(x_cur)[0]) * s10)
        p_dd = float(np.clip(dd_model.predict_proba(x_cur)[0, 1], 0.01, 0.99))

        ds = dt.strftime("%Y-%m-%d")
        rows.append({
            "forecast_date": ds,
            "portfolio": pid,
            "model": "B7_QR",
            "window": window_map.get(ds, "continuous_history"),
            "var_1d_95": float(v1[0]),
            "var_1d_975": float(v1[1]),
            "var_1d_99": float(v1[2]),
            "es_1d_975": float(es1),
            "var_10d_95": float(v10[0]),
            "var_10d_975": float(v10[1]),
            "var_10d_99": float(v10[2]),
            "es_10d_975": float(es10),
            "vol_10d": float(vol10),
            "p_drawdown_10d": float(p_dd),
            "fallback_flag": False,
        })
    return rows


def main() -> None:
    t0 = time.time()
    port_rets = pd.read_parquet(PROC / "portfolio_returns_full.parquet")
    port_rets.index = pd.to_datetime(port_rets.index)
    macro = pd.read_parquet(PROC / "macro_pit_v2.parquet")
    macro.index = pd.to_datetime(macro.index)
    targets = pd.read_parquet(PROC / "targets_full.parquet").reset_index()
    targets["date"] = pd.to_datetime(targets["date"])
    thresh = pd.read_csv(ROOT / "configs" / "thresholds.csv").set_index("portfolio")["theta_p"].to_dict()
    base = pd.read_parquet(ROOT / "results" / "forecasts" / "baselines_full.parquet")
    window_map = dict(zip(base["forecast_date"].astype(str), base["window"].astype(str)))

    pids = sorted(port_rets.columns.tolist())
    all_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = {
            ex.submit(
                run_b7_for_portfolio,
                pid,
                port_rets[pid],
                macro,
                targets[targets["portfolio"] == pid].set_index("date"),
                float(thresh[pid]),
                window_map,
            ): pid
            for pid in pids
        }
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    df = pd.DataFrame(all_rows).sort_values(["forecast_date", "portfolio"]).reset_index(drop=True)
    OUT_B7.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_B7, index=False)
    print(f"Saved {OUT_B7}: rows={len(df)}, elapsed={time.time()-t0:.2f}s, range={df['forecast_date'].min()}..{df['forecast_date'].max()}")


if __name__ == "__main__":
    main()
