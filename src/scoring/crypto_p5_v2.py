"""P5 Coinbase-aligned crypto sensitivity check (Spec v2 Sections 4.1 & 5.6, E6).

Rebuilds Portfolio P5 (40% BTC-USD, 20% ETH-USD, 25% SPY, 15% IEF; weekly Friday rebalancing
with drifting weights) using Coinbase daily UTC closes for BTC-USD and ETH-USD aligned to NYSE
trading dates, and computes origin-date 1-day losses loss_1d(t) = -r_{P5, t+1}.

Never modifies data/processed/; optional cache is stored under the analysis output directory.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.models.baselines import build_portfolios
from src.models.combiners_b8_b9 import DEV_END, DEV_START


def fetch_coinbase_daily_closes(product: str, start: str, end: str, timeout: int = 20) -> pd.Series:
    """Fetch daily (86400s) Coinbase Exchange close prices for [start - 15d, end + 15d]."""
    url = f"https://api.exchange.coinbase.com/products/{product}/candles"
    cur = pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=15)
    end_ts = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=15)
    data: dict[pd.Timestamp, float] = {}
    while cur < end_ts:
        nxt = min(cur + pd.Timedelta(days=250), end_ts)
        r = requests.get(
            url,
            params={"granularity": 86400, "start": cur.isoformat(), "end": nxt.isoformat()},
            timeout=timeout,
        )
        r.raise_for_status()
        for row in r.json():
            data[pd.Timestamp(row[0], unit="s").normalize()] = float(row[4])
        cur = nxt + pd.Timedelta(days=1)
        time.sleep(0.15)
    return pd.Series(data, name=product).sort_index()


def build_coinbase_p5_targets(
    prices_path: Path,
    eval_start: str,
    eval_end: str,
    cache_path: Path | None = None,
    coinbase_closes: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build Coinbase-aligned P5 1-day origin-date loss targets covering DEV and [eval_start, eval_end].

    Returns (targets_df, alignment_stats) where targets_df has columns:
        ['forecast_date', 'portfolio', 'loss_1d', 'ret_yahoo', 'ret_coinbase'].
    """
    if cache_path is not None and Path(cache_path).exists():
        cached = pd.read_parquet(cache_path)
        ev = cached[(cached["forecast_date"] >= eval_start) & (cached["forecast_date"] <= eval_end)]
        if len(ev) > 0:
            return cached, _alignment_stats(ev)

    prices = pd.read_parquet(prices_path).copy()
    prices.index = pd.to_datetime(prices.index).tz_localize(None).normalize()
    prices = prices.sort_index()
    min_start = min(DEV_START, eval_start)
    max_end = max(DEV_END, eval_end)
    # Include a small buffer before min_start and after max_end so pct_change() and shift(-1) are exact
    buf_start = (pd.Timestamp(min_start) - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
    buf_end = (pd.Timestamp(max_end) + pd.Timedelta(days=20)).strftime("%Y-%m-%d")
    prices_sub = prices.loc[buf_start:buf_end].copy()

    # Weekly Friday NYSE rebalance dates (identical to src/models/baselines.py)
    rebal_dates = prices_sub.resample("W-FRI").last().index

    # Yahoo P5 returns on exact same slice for direct comparison
    yf_ports, _ = build_portfolios(prices_sub, rebal_dates, portfolio_ids=("P5",))
    r_yf = yf_ports["P5"]

    cb_prices = prices_sub.copy()
    if coinbase_closes is not None:
        cb_df = coinbase_closes.copy()
        cb_df.index = pd.to_datetime(cb_df.index).tz_localize(None).normalize()
        for prod in ("BTC-USD", "ETH-USD"):
            if prod in cb_df.columns:
                cb_prices[prod] = cb_df[prod].reindex(prices_sub.index).ffill(limit=3)
    else:
        for prod in ("BTC-USD", "ETH-USD"):
            s = fetch_coinbase_daily_closes(prod, min_start, max_end)
            cb_prices[prod] = s.reindex(prices_sub.index).ffill(limit=3)

    # Drop any leading/trailing rows where Coinbase had no price
    valid_idx = cb_prices[["BTC-USD", "ETH-USD", "SPY", "IEF"]].dropna().index
    cb_prices = cb_prices.loc[valid_idx]
    rebal_cb = cb_prices.resample("W-FRI").last().index
    cb_ports, _ = build_portfolios(cb_prices, rebal_cb, portfolio_ids=("P5",))
    r_cb = cb_ports["P5"]

    # Uniform origin-date convention: loss_1d(t) = -r_{t+1}
    loss_1d_cb = -r_cb.shift(-1)
    df = pd.DataFrame({
        "forecast_date": r_cb.index.strftime("%Y-%m-%d"),
        "portfolio": "P5",
        "loss_1d": loss_1d_cb.to_numpy(dtype=float),
        "ret_coinbase": r_cb.to_numpy(dtype=float),
        "ret_yahoo": r_yf.reindex(r_cb.index).to_numpy(dtype=float),
    }).dropna(subset=["loss_1d"])

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)

    ev = df[(df["forecast_date"] >= eval_start) & (df["forecast_date"] <= eval_end)]
    return df, _alignment_stats(ev)


def _alignment_stats(ev: pd.DataFrame) -> dict[str, Any]:
    sub = ev.dropna(subset=["ret_yahoo", "ret_coinbase"])
    if len(sub) < 2:
        return {"n_eval_days": int(len(sub)), "corr_p5_yahoo_vs_coinbase": None}
    diff = (sub["ret_yahoo"] - sub["ret_coinbase"]).abs()
    return {
        "n_eval_days": int(len(sub)),
        "corr_p5_yahoo_vs_coinbase": round(float(sub["ret_yahoo"].corr(sub["ret_coinbase"])), 6),
        "mean_abs_diff_bps": round(float(diff.mean() * 10000.0), 2),
        "max_abs_diff_pct": round(float(diff.max() * 100.0), 2),
        "n_days_gt_3pct": int((diff > 0.03).sum()),
    }
