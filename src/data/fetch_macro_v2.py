"""Fetch point-in-time FRED + ALFRED macro series for Research Spec v2 (Section 4.1).

Per-series mandatory NYSE-trading-day lags:
- VIXCLS, DGS10, DGS2, T10Y2Y, BAA10Y: +1 NYSE trading day (shift(1))
- DTWEXBGS (weekly H.10 release): +5 NYSE trading days (shift(5))
- ALFRED CPIAUCSL (YoY %), UNRATE (%), PAYEMS (level & MoM change k): strictly latest vintage with vintage_date < date.
Forward-fill missing daily FRED values for at most 5 NYSE trading days; never back-fill.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
RAW_FRED = ROOT / "data" / "raw" / "fred_v2"
OUT_PARQUET = PROC / "macro_pit_v2.parquet"

FRED_SERIES = {
    "VIXCLS": 1,
    "DGS10": 1,
    "DGS2": 1,
    "T10Y2Y": 1,
    "BAA10Y": 1,
    "DTWEXBGS": 5,
}


def fetch_fred_csv(sid: str) -> pd.Series:
    RAW_FRED.mkdir(parents=True, exist_ok=True)
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2017-01-01"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    (RAW_FRED / f"{sid}.csv").write_text(r.text)
    data: dict[pd.Timestamp, float] = {}
    for line in r.text.splitlines()[1:]:
        parts = line.split(",")
        if len(parts) >= 2 and parts[1] not in ("", "."):
            try:
                data[pd.Timestamp(parts[0])] = float(parts[1])
            except ValueError:
                continue
    return pd.Series(data, name=sid).sort_index()


def build_macro_pit_v2() -> pd.DataFrame:
    prices = pd.read_parquet(PROC / "prices_full.parquet")
    nyse_days = pd.DatetimeIndex(pd.to_datetime(prices.index)).sort_values()

    cols: dict[str, pd.Series] = {}
    for sid, lag in FRED_SERIES.items():
        raw = fetch_fred_csv(sid)
        pre_dates = raw.index[raw.index < nyse_days[0]]
        full_idx = pre_dates.union(nyse_days)
        aligned = raw.reindex(full_idx).ffill(limit=5)
        lagged = aligned.shift(lag).reindex(nyse_days)
        cols[f"{sid}_lag{lag}"] = lagged

    df = pd.DataFrame(cols, index=nyse_days)
    df.index.name = "date"

    alf = pd.read_parquet(PROC / "macro_alfred_vintages.parquet").copy()
    alf["vintage_date"] = pd.to_datetime(alf["vintage_date"])
    alf = alf.sort_values(["series_id", "vintage_date"])

    pay = alf[alf["series_id"] == "PAYEMS"].sort_values("vintage_date").copy()
    pay["mom_k"] = pay["value"].diff()
    cpi = alf[alf["series_id"] == "CPIAUCSL"].sort_values("vintage_date").copy()
    unr = alf[alf["series_id"] == "UNRATE"].sort_values("vintage_date").copy()

    def lookup_alfred(sub: pd.DataFrame, val_col: str) -> np.ndarray:
        vdates = sub["vintage_date"].values
        vals = sub[val_col].values
        out = np.full(len(nyse_days), np.nan, dtype=float)
        idxs = np.searchsorted(vdates, nyse_days.values, side="left") - 1
        valid = idxs >= 0
        out[valid] = vals[idxs[valid]]
        return out

    df["ALFRED_CPI_yoy"] = lookup_alfred(cpi, "yoy_pct")
    df["ALFRED_UNRATE"] = lookup_alfred(unr, "value")
    df["ALFRED_PAYEMS"] = lookup_alfred(pay, "value")
    df["ALFRED_PAYEMS_mom_k"] = lookup_alfred(pay, "mom_k")

    df.to_parquet(OUT_PARQUET)
    return df


if __name__ == "__main__":
    df = build_macro_pit_v2()
    print(f"Saved {OUT_PARQUET}: shape={df.shape}, range={df.index.min().date()}..{df.index.max().date()}")
    for c in df.columns:
        n_na_all = int(df[c].isna().sum())
        n_na_2019 = int(df.loc["2019-06-03":, c].isna().sum())
        n_na_dev = int(df.loc["2020-01-02":, c].isna().sum())
        print(f"  {c:22s}: na_all={n_na_all:4d}, na_from_2019-06={n_na_2019:4d}, na_from_dev={n_na_dev:4d}")
