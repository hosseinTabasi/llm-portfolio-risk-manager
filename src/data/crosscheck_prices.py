"""Second-source price cross-check strictly on the development window (2020-01-02..2022-05-31).

Direct check: BTC-USD, ETH-USD vs Coinbase Exchange public candles.
Indirect benchmark checks: SPY vs FRED SP500, QQQ vs FRED NASDAQCOM,
IEF & TLT vs FRED DGS10 (inverse yield), XLE vs FRED DCOILWTICO, UUP vs FRED DTWEXBGS.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
OUT_CSV = ROOT / "results" / "stats" / "price_crosscheck.csv"
DEV_START = "2020-01-02"
DEV_END = "2022-05-31"


def fetch_coinbase_daily(product: str, start: str, end: str) -> pd.Series:
    url = f"https://api.exchange.coinbase.com/products/{product}/candles"
    r = requests.get(url, params={"granularity": 86400, "start": start, "end": end}, timeout=20)
    r.raise_for_status()
    rows = r.json()
    # [time, low, high, open, close, volume]
    data = {pd.Timestamp(row[0], unit="s").normalize(): float(row[4]) for row in rows}
    return pd.Series(data).sort_index()


def fetch_fred(sid: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    lines = r.text.splitlines()
    data = {}
    for l in lines[1:]:
        parts = l.split(",")
        if len(parts) >= 2 and parts[1] not in ("", "."):
            try:
                data[pd.Timestamp(parts[0])] = float(parts[1])
            except ValueError:
                continue
    return pd.Series(data).sort_index()


def main() -> None:
    prices = pd.read_parquet(PROC / "prices_full.parquet")
    prices.index = pd.to_datetime(prices.index)
    rets = prices.pct_change().loc[DEV_START:DEV_END]

    results = []
    # Direct Coinbase check on a 6-month dev slice (Coinbase returns max 300 daily candles per call)
    for prod in ("BTC-USD", "ETH-USD"):
        cb = fetch_coinbase_daily(prod, "2021-07-01T00:00:00Z", "2022-04-01T00:00:00Z")
        cb_r = cb.pct_change().dropna()
        common = rets.index.intersection(cb_r.index)
        a, b = rets.loc[common, prod], cb_r.loc[common]
        corr = float(a.corr(b))
        dir_agree = float((np.sign(a) == np.sign(b)).mean())
        mad_bps = float(np.mean(np.abs(a - b)) * 10000.0)
        results.append({
            "asset": prod, "check_type": "direct_price", "source": "Coinbase Exchange API",
            "n_days": len(common), "return_corr": round(corr, 4),
            "direction_agree": round(dir_agree, 4), "mean_abs_diff_bps": round(mad_bps, 1),
            "note": "Coinbase UTC daily candles vs Yahoo Finance NYSE-aligned close",
        })

    # Indirect FRED benchmarks across full dev window
    fred_pairs = [
        ("SPY", "SP500", "pct_change", 1),
        ("QQQ", "NASDAQCOM", "pct_change", 1),
        ("IEF", "DGS10", "diff", -1),
        ("TLT", "DGS10", "diff", -1),
        ("XLE", "DCOILWTICO", "pct_change", 1),
        ("UUP", "DTWEXBGS", "pct_change", 1),
    ]
    fred_cache = {}
    for asset, sid, mode, expected_sign in fred_pairs:
        if sid not in fred_cache:
            fred_cache[sid] = fetch_fred(sid)
        fs = fred_cache[sid]
        fr = (fs.pct_change() if mode == "pct_change" else fs.diff()).dropna()
        common = rets.index.intersection(fr.index)
        a, b = rets.loc[common, asset], expected_sign * fr.loc[common]
        corr = float(a.corr(b))
        dir_agree = float((np.sign(a) == np.sign(b)).mean())
        results.append({
            "asset": asset, "check_type": "indirect_benchmark", "source": f"FRED {sid}",
            "n_days": len(common), "return_corr": round(corr, 4),
            "direction_agree": round(dir_agree, 4), "mean_abs_diff_bps": "",
            "note": f"Indirect proxy ({'inverse ' if expected_sign < 0 else ''}{mode}); ETF prices not directly verified",
        })

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
