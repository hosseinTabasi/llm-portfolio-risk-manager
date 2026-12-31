"""Mandatory BTC/ETH alignment diagnostic (Spec v2 Section 4.1) on dev window (2020-01-02..2022-05-31)."""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
OUT_CSV = ROOT / "results" / "stats" / "crypto_alignment_audit.csv"
OUT_SUMMARY = ROOT / "results" / "stats" / "crypto_alignment_summary.json"
DEV_START = "2020-01-02"
DEV_END = "2022-05-31"


def fetch_coinbase_range(product: str, start: str, end: str) -> pd.Series:
    url = f"https://api.exchange.coinbase.com/products/{product}/candles"
    cur = pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=10)
    end_ts = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=5)
    data: dict[pd.Timestamp, float] = {}
    while cur < end_ts:
        nxt = min(cur + pd.Timedelta(days=250), end_ts)
        r = requests.get(
            url,
            params={"granularity": 86400, "start": cur.isoformat(), "end": nxt.isoformat()},
            timeout=25,
        )
        r.raise_for_status()
        for row in r.json():
            data[pd.Timestamp(row[0], unit="s").normalize()] = float(row[4])
        cur = nxt + pd.Timedelta(days=1)
        time.sleep(0.2)
    return pd.Series(data, name=product).sort_index()


def main() -> None:
    prices = pd.read_parquet(PROC / "prices_full.parquet")
    prices.index = pd.to_datetime(prices.index)
    summary: dict[str, dict] = {}
    audit_rows: list[dict] = []

    for prod in ("BTC-USD", "ETH-USD"):
        cb = fetch_coinbase_range(prod, DEV_START, DEV_END)
        yf_p = prices.loc[prices.index <= DEV_END, prod]
        cb_nyse = cb.reindex(yf_p.index)

        yf_r1 = yf_p.pct_change().loc[DEV_START:DEV_END]
        cb_r1 = cb_nyse.pct_change().loc[DEV_START:DEV_END]
        cb_minus1 = cb.shift(-1).reindex(yf_p.index).pct_change().loc[DEV_START:DEV_END]
        cb_plus1 = cb.shift(1).reindex(yf_p.index).pct_change().loc[DEV_START:DEV_END]

        yf_r5 = yf_p.pct_change(5).loc[DEV_START:DEV_END]
        cb_r5 = cb_nyse.pct_change(5).loc[DEV_START:DEV_END]

        df = pd.DataFrame({
            "yf_r1": yf_r1, "cb_r1": cb_r1,
            "cb_m1": cb_minus1, "cb_p1": cb_plus1,
            "yf_r5": yf_r5, "cb_r5": cb_r5,
        }).dropna()

        corr_0 = float(df["yf_r1"].corr(df["cb_r1"]))
        corr_m1 = float(df["yf_r1"].corr(df["cb_m1"]))
        corr_p1 = float(df["yf_r1"].corr(df["cb_p1"]))
        corr_5d = float(df["yf_r5"].corr(df["cb_r5"]))
        diff = (df["yf_r1"] - df["cb_r1"]).abs()
        over_3pct = df[diff > 0.03]

        for dt, row in over_3pct.iterrows():
            audit_rows.append({
                "asset": prod,
                "date": dt.strftime("%Y-%m-%d"),
                "r_yahoo": round(float(row["yf_r1"]), 6),
                "r_coinbase": round(float(row["cb_r1"]), 6),
                "abs_diff": round(float(abs(row["yf_r1"] - row["cb_r1"])), 6),
                "r_yahoo_5d": round(float(row["yf_r5"]), 6),
                "r_coinbase_5d": round(float(row["cb_r5"]), 6),
            })

        summary[prod] = {
            "n_dev_days": int(len(df)),
            "corr_same_day": round(corr_0, 6),
            "corr_cb_shift_minus1d": round(corr_m1, 6),
            "corr_cb_shift_plus1d": round(corr_p1, 6),
            "corr_5d": round(corr_5d, 6),
            "mean_abs_diff_bps": round(float(diff.mean() * 10000), 2),
            "max_abs_diff_pct": round(float(diff.max() * 100), 2),
            "n_days_gt_3pct": int(len(over_3pct)),
            "nyse_return_window_aligned": bool(corr_0 > 0.99 and corr_5d > 0.98),
        }

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit_rows).to_csv(OUT_CSV, index=False)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Logged {len(audit_rows)} dates with |r_yahoo - r_coinbase| > 3% to {OUT_CSV}")


if __name__ == "__main__":
    main()
