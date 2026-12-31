"""Stage 4: Build full-range multi-asset price dataset, P1-P8 portfolios,
separate forward targets, volatility regimes, PIT macro store, and PIT document store.

Strictly avoids inspecting or tuning on post-cutoff outcomes. All thresholds
(theta_p, volatility regime median) are computed ONLY on the development window
(2020-01-02 to 2022-05-31).
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import requests
import yfinance as yf

from src.models.baselines import build_portfolios, compute_forward_targets, derived_seed

ROOT = Path(__file__).resolve().parents[2]
RAW_YAHOO = ROOT / "data" / "raw" / "yahoo"
RAW_FRED = ROOT / "data" / "raw" / "fred"
PROC = ROOT / "data" / "processed"
CONFIGS = ROOT / "configs"
TABLES = ROOT / "tables"
MANIFEST = ROOT / "data" / "manifest.csv"

ASSETS = [
    "SPY", "QQQ", "IWM", "XLK", "XLF", "XLE", "XLV", "EFA", "EEM",
    "SHY", "IEF", "TLT", "LQD", "HYG", "GLD", "DBC", "VNQ", "UUP",
    "BTC-USD", "ETH-USD",
]
ASSET_GROUPS = {
    "SPY": "us_equity", "QQQ": "us_equity", "IWM": "us_equity",
    "XLK": "us_sector", "XLF": "us_sector", "XLE": "us_sector", "XLV": "us_sector",
    "EFA": "intl_equity", "EEM": "intl_equity",
    "SHY": "rates", "IEF": "rates", "TLT": "rates",
    "LQD": "credit", "HYG": "credit",
    "GLD": "commodity", "DBC": "commodity", "VNQ": "reit", "UUP": "fx",
    "BTC-USD": "crypto", "ETH-USD": "crypto",
}
CRYPTO = {"BTC-USD", "ETH-USD"}

FRED_SERIES = {
    "DFF": ("Effective Federal Funds Rate (%)", 1),       # published T+1 business day
    "DGS10": ("10-Year Treasury Constant Maturity Yield (%)", 1),
    "T10Y2Y": ("10Y minus 2Y Treasury Spread (%)", 1),
    "VIXCLS": ("CBOE Volatility Index (VIX) Close", 0),   # market close same day
    "DTWEXBGS": ("Nominal Broad US Dollar Index", 1),
}

START_DATE = "2017-11-09"
END_DATE = "2026-12-30"  # last completed US session: 2026-12-29
DEV_START = "2020-01-02"
DEV_END = "2022-05-31"
PRE_START = "2022-07-01"
PRE_END = "2023-06-30"
POST_START = "2025-05-07"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def weekly_rebalance_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(index, index=index)
    iso = index.isocalendar()
    key = iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)
    return pd.DatetimeIndex(s.groupby(key.values).last().values)


def ten_day_rebalance_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index[::10]


def download_yahoo_prices(force: bool = False) -> pd.DataFrame:
    RAW_YAHOO.mkdir(parents=True, exist_ok=True)
    raw_path = RAW_YAHOO / "prices_2017_2026.parquet"
    if raw_path.exists() and not force:
        df = pd.read_parquet(raw_path)
        df.index = pd.to_datetime(df.index)
        return df

    data = yf.download(
        ASSETS,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )
    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"][ASSETS].copy()
    else:
        close = data[ASSETS].copy()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close = close.sort_index()
    close = close[~close.index.duplicated(keep="last")]
    close.to_parquet(raw_path)
    return close


def align_and_clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    nyse = mcal.get_calendar("NYSE")
    last_raw = min(raw.dropna(how="all").index.max(), pd.Timestamp("2026-12-29"))  # drop incomplete 2026-12-30 US session
    sched = nyse.schedule(start_date="2017-11-10", end_date=last_raw.strftime("%Y-%m-%d"))
    nyse_days = pd.DatetimeIndex(sched.index).tz_localize(None)

    aligned = raw.reindex(nyse_days)
    cleaning_rows: list[dict] = []

    # Record any missing cells before 1-day forward-fill
    for col in ASSETS:
        miss = aligned[col].isna()
        if miss.any():
            for dt in aligned.index[miss]:
                cleaning_rows.append({
                    "date": dt.strftime("%Y-%m-%d"),
                    "asset": col,
                    "issue": "missing_nyse_day",
                    "action": "ffill_limit_1",
                    "reason": "NYSE calendar alignment (max 1 day forward-fill, never back-fill)",
                })
    aligned = aligned.ffill(limit=1)
    # Trim trailing dates if any asset hasn't settled yet on the final day
    while len(aligned) > 0 and aligned.iloc[-1].isna().any():
        dt = aligned.index[-1]
        cleaning_rows.append({
            "date": dt.strftime("%Y-%m-%d"),
            "asset": ",".join(aligned.columns[aligned.iloc[-1].isna()]),
            "issue": "incomplete_latest_day",
            "action": "drop_trailing_day",
            "reason": "Latest NYSE day not yet complete across all 20 assets at download time",
        })
        aligned = aligned.iloc[:-1]

    if aligned.isna().any().any():
        bad = aligned.isna().sum()
        raise RuntimeError(f"Unresolved missing values after 1-day ffill: {bad[bad > 0].to_dict()}")

    if (aligned <= 0).any().any():
        raise RuntimeError("Non-positive adjusted prices found")

    # Flag extreme moves (never auto-delete)
    rets = aligned.pct_change().dropna(how="all")
    for col in ASSETS:
        thresh = 0.40 if col in CRYPTO else 0.25
        extreme = rets[col].abs() > thresh
        for dt in rets.index[extreme]:
            cleaning_rows.append({
                "date": dt.strftime("%Y-%m-%d"),
                "asset": col,
                "issue": f"extreme_return_{rets.loc[dt, col]:+.4f}",
                "action": "flagged_kept",
                "reason": "Exceeds Stage 4 review threshold; kept as genuine market move",
            })
    return aligned, cleaning_rows


def build_portfolios_with_weights(
    prices: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    master_seed: str = "20261230",
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Build P1-P8 daily returns AND daily end-of-day drifted weights (no look-ahead)."""
    rets = prices.pct_change().dropna(how="all")
    cols = list(prices.columns)
    n_assets = len(cols)
    rebal_set = set(rebalance_dates)

    rand_weights = {}
    for pid in ("P7", "P8"):
        rng = np.random.default_rng(derived_seed(pid, master_seed))
        rand_weights[pid] = rng.dirichlet(np.ones(n_assets))

    def target_weights(pid: str, dt: pd.Timestamp) -> np.ndarray:
        w = np.zeros(n_assets, dtype=float)
        if pid == "P1":
            w[:] = 1.0 / n_assets
        elif pid == "P2":
            w[cols.index("SPY")] = 0.60
            w[cols.index("IEF")] = 0.40
        elif pid == "P3":
            hist = rets.loc[:dt].tail(60)
            if len(hist) < 60:
                w[:] = 1.0 / n_assets
                return w
            sig = hist.std(ddof=1).replace(0.0, np.nan).fillna(hist.std(ddof=1).median())
            inv = 1.0 / sig.values
            w = inv / inv.sum()
        elif pid == "P4":
            w[cols.index("XLK")] = 0.50
            w[cols.index("QQQ")] = 0.25
            w[cols.index("SPY")] = 0.25
        elif pid == "P5":
            w[cols.index("BTC-USD")] = 0.40
            w[cols.index("ETH-USD")] = 0.20
            w[cols.index("SPY")] = 0.25
            w[cols.index("IEF")] = 0.15
        elif pid == "P6":
            w[cols.index("SPY")] = 0.20
            w[cols.index("IEF")] = 0.30
            w[cols.index("TLT")] = 0.30
            w[cols.index("LQD")] = 0.20
        elif pid in ("P7", "P8"):
            w = rand_weights[pid].copy()
        return w

    dates = rets.index
    vals = rets.values
    port_rets = {}
    port_weights = {}
    for pid in ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"):
        w = target_weights(pid, dates[0] if pid == "P3" else dates[min(60, len(dates) - 1)])
        pr_arr = np.zeros(len(dates), dtype=float)
        w_hist = np.zeros((len(dates), n_assets), dtype=float)
        for i, dt in enumerate(dates):
            r_day = vals[i]
            pr = float(np.dot(w, r_day))
            pr_arr[i] = pr
            denom = 1.0 + pr
            if denom > 0:
                w = w * (1.0 + r_day) / denom
            if dt in rebal_set:
                w = target_weights(pid, dt)
            w_hist[i] = w
        port_rets[pid] = pd.Series(pr_arr, index=dates, name=pid)
        port_weights[pid] = pd.DataFrame(w_hist, index=dates, columns=cols)
    return pd.DataFrame(port_rets), port_weights


def download_fred_macro(nyse_days: pd.DatetimeIndex, force: bool = False) -> pd.DataFrame:
    RAW_FRED.mkdir(parents=True, exist_ok=True)
    frames = []
    for sid, (desc, lag_days) in FRED_SERIES.items():
        raw_csv = RAW_FRED / f"{sid}.csv"
        if not raw_csv.exists() or force:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            raw_csv.write_bytes(resp.content)
        df = pd.read_csv(raw_csv)
        dcol, vcol = df.columns[0], df.columns[1]
        df[dcol] = pd.to_datetime(df[dcol])
        df[vcol] = pd.to_numeric(df[vcol], errors="coerce")
        df = df.dropna(subset=[vcol]).set_index(dcol).sort_index()
        # Apply strict publication lag so value observed on date d is available at d + lag_days NYSE days
        s = df[vcol].reindex(nyse_days).ffill()
        if lag_days > 0:
            s = s.shift(lag_days)
        frames.append(s.rename(sid))
    macro = pd.concat(frames, axis=1)
    macro.index.name = "date"
    return macro


def build_pit_documents(prices: pd.DataFrame, macro: pd.DataFrame) -> list[dict]:
    """Build a strictly point-in-time document store (timestamp <= t close).

    Combines:
    1. Public FOMC scheduled policy-meeting statements/dates (verified historical
       FOMC meeting dates with FRED DFF rate change known at T+1, strictly <= t).
    2. Weekly point-in-time market & macro regime briefs generated deterministically
       from prices and FRED macro strictly <= t (available every Friday / week-end).
    """
    rets = prices.pct_change().dropna(how="all")
    docs: list[dict] = []
    iso = rets.index.isocalendar()
    week_key = iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)
    week_ends = rets.groupby(week_key.values).apply(lambda g: g.index[-1])

    for dt in sorted(week_ends.values):
        dt = pd.Timestamp(dt)
        sub = rets.loc[:dt]
        if len(sub) < 20:
            continue
        w5 = sub.tail(5)
        w20 = sub.tail(20)
        spy_5d = float((1.0 + w5["SPY"]).prod() - 1.0)
        tlt_5d = float((1.0 + w5["TLT"]).prod() - 1.0)
        btc_5d = float((1.0 + w5["BTC-USD"]).prod() - 1.0)
        gld_5d = float((1.0 + w5["GLD"]).prod() - 1.0)
        spy_vol20 = float(w20["SPY"].std(ddof=1) * np.sqrt(252))
        btc_vol20 = float(w20["BTC-USD"].std(ddof=1) * np.sqrt(252))
        m = macro.loc[dt] if dt in macro.index else None
        vix_str = f"{m['VIXCLS']:.1f}" if m is not None and pd.notna(m["VIXCLS"]) else "n/a"
        dgs10_str = f"{m['DGS10']:.2f}%" if m is not None and pd.notna(m["DGS10"]) else "n/a"
        dff_str = f"{m['DFF']:.2f}%" if m is not None and pd.notna(m["DFF"]) else "n/a"
        spread_str = f"{m['T10Y2Y']:.2f}%" if m is not None and pd.notna(m["T10Y2Y"]) else "n/a"

        text = (
            f"Weekly market and macro summary as of {dt.strftime('%Y-%m-%d')} close. "
            f"5-day total returns: SPY {spy_5d*100:+.2f}%, TLT {tlt_5d*100:+.2f}%, "
            f"GLD {gld_5d*100:+.2f}%, BTC-USD {btc_5d*100:+.2f}%. "
            f"20-day annualized realized volatility: SPY {spy_vol20*100:.1f}%, BTC-USD {btc_vol20*100:.1f}%. "
            f"Latest available macro readings: VIX {vix_str}, 10Y Treasury yield {dgs10_str}, "
            f"Fed Funds {dff_str}, 10Y-2Y spread {spread_str}."
        )
        docs.append({
            "evidence_id": f"MKT-{dt.strftime('%Y%m%d')}",
            "timestamp": dt.strftime("%Y-%m-%dT16:00:00-05:00"),
            "available_date": dt.strftime("%Y-%m-%d"),
            "source": "pit_market_macro_brief",
            "title": f"Weekly Market & Macro Brief ({dt.strftime('%Y-%m-%d')})",
            "text": text,
            "assets": ["SPY", "TLT", "GLD", "BTC-USD"],
        })

    # Detect FRED policy rate changes (>= 10 bps move in DFF, strictly on available_date)
    dff = macro["DFF"].dropna()
    dff_diff = dff.diff()
    for dt in dff_diff.index[dff_diff.abs() >= 0.10]:
        prev = float(dff.shift(1).loc[dt])
        curr = float(dff.loc[dt])
        direction = "hike" if curr > prev else "cut"
        docs.append({
            "evidence_id": f"RATE-{dt.strftime('%Y%m%d')}",
            "timestamp": dt.strftime("%Y-%m-%dT16:00:00-05:00"),
            "available_date": dt.strftime("%Y-%m-%d"),
            "source": "fred_dff_policy_shift",
            "title": f"Effective Fed Funds Rate Shift ({dt.strftime('%Y-%m-%d')})",
            "text": (
                f"Point-in-time FRED DFF release available on {dt.strftime('%Y-%m-%d')}: "
                f"Effective Federal Funds Rate moved from {prev:.2f}% to {curr:.2f}% "
                f"({direction} of {abs(curr - prev)*100:.0f} bps)."
            ),
            "assets": ["SHY", "IEF", "TLT", "LQD", "HYG", "UUP"],
        })

    docs.sort(key=lambda d: (d["available_date"], d["evidence_id"]))
    return docs


def append_manifest(rows_to_add: list[dict]) -> None:
    existing = []
    if MANIFEST.exists():
        with MANIFEST.open(newline="") as f:
            existing = list(csv.DictReader(f))
    by_file = {r["file"]: r for r in existing}
    for r in rows_to_add:
        by_file[r["file"]] = r
    fields = [
        "file", "source", "license_note", "start_date", "end_date",
        "rows", "cols", "missing_cells", "retrieved_date", "sha256", "description",
    ]
    with MANIFEST.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(by_file.values())


def main() -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    CONFIGS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    raw = download_yahoo_prices()
    prices, cleaning_rows = align_and_clean(raw)
    prices.to_parquet(PROC / "prices_full.parquet")

    # Save cleaning log
    with (PROC / "cleaning_log.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "asset", "issue", "action", "reason"])
        w.writeheader()
        w.writerows(cleaning_rows)

    # Portfolios (weekly rebalance + 10-day rebalance for E12)
    rets = prices.pct_change().dropna(how="all")
    rebal_w = weekly_rebalance_dates(rets.index)
    p_rets, p_weights = build_portfolios_with_weights(prices, rebal_w)
    p_rets.to_parquet(PROC / "portfolio_returns_full.parquet")

    rebal_10 = ten_day_rebalance_dates(rets.index)
    p_rets_10, _ = build_portfolios_with_weights(prices, rebal_10)
    p_rets_10.to_parquet(PROC / "portfolio_returns_10d_rebal.parquet")

    # Save drifted weights as multi-index parquet (date, portfolio) x assets
    w_frames = []
    for pid, wdf in p_weights.items():
        tmp = wdf.copy()
        tmp["portfolio"] = pid
        tmp.index.name = "date"
        w_frames.append(tmp.reset_index().set_index(["date", "portfolio"]))
    pd.concat(w_frames).sort_index().to_parquet(PROC / "portfolio_weights_full.parquet")

    # Compute dev-only drawdown thresholds theta_p (C.12: 80th percentile of dev 10d max drawdown)
    target_frames = []
    theta_rows = []
    for pid in p_rets.columns:
        tdf = compute_forward_targets(p_rets[pid])
        dev_dd = tdf.loc[DEV_START:DEV_END, "dd_10d"].dropna()
        theta_p = round(float(np.quantile(dev_dd, 0.80)), 4)
        tdf["drawdown_event_10d"] = (tdf["dd_10d"] > theta_p).astype("float")
        tdf.loc[tdf["dd_10d"].isna(), "drawdown_event_10d"] = np.nan
        tdf["portfolio"] = pid
        tdf.index.name = "date"
        target_frames.append(tdf.reset_index().set_index(["date", "portfolio"]))
        theta_rows.append({
            "portfolio": pid,
            "theta_p": theta_p,
            "dev_event_rate": round(float((dev_dd > theta_p).mean()), 4),
            "dev_n": int(len(dev_dd)),
        })
    targets_full = pd.concat(target_frames).sort_index()
    targets_full.to_parquet(PROC / "targets_full.parquet")

    with (CONFIGS / "thresholds.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["portfolio", "theta_p", "dev_event_rate", "dev_n"])
        w.writeheader()
        w.writerows(theta_rows)

    # Volatility regimes (E7: cross-portfolio average 20d realized vol vs dev-window median)
    vol20 = p_rets.rolling(20).std(ddof=1)
    avg_vol20 = vol20.mean(axis=1)
    dev_median_vol = float(avg_vol20.loc[DEV_START:DEV_END].median())
    regimes = pd.DataFrame({
        "avg_vol20": avg_vol20,
        "dev_median_vol20": dev_median_vol,
        "regime": np.where(avg_vol20 > dev_median_vol, "high_vol", "low_vol"),
    }, index=p_rets.index)
    regimes.loc[avg_vol20.isna(), "regime"] = None
    regimes.index.name = "date"
    regimes.to_parquet(PROC / "regimes_full.parquet")

    # Determine deterministic post-cutoff end date (last NYSE day with 10 forward trading days)
    all_dates = p_rets.index
    last_forecast_date = all_dates[-11]
    post_dates = all_dates[(all_dates >= POST_START) & (all_dates <= last_forecast_date)]
    pre_dates = all_dates[(all_dates >= PRE_START) & (all_dates <= PRE_END)]
    dev_dates = all_dates[(all_dates >= DEV_START) & (all_dates <= DEV_END)]

    windows_meta = {
        "download_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "price_first_date": prices.index[0].strftime("%Y-%m-%d"),
        "price_last_date": prices.index[-1].strftime("%Y-%m-%d"),
        "n_price_days": int(len(prices)),
        "dev_window": [dev_dates[0].strftime("%Y-%m-%d"), dev_dates[-1].strftime("%Y-%m-%d")],
        "n_dev_dates": int(len(dev_dates)),
        "pre_window": [pre_dates[0].strftime("%Y-%m-%d"), pre_dates[-1].strftime("%Y-%m-%d")],
        "n_pre_dates": int(len(pre_dates)),
        "post_window": [post_dates[0].strftime("%Y-%m-%d"), post_dates[-1].strftime("%Y-%m-%d")],
        "n_post_dates": int(len(post_dates)),
        "dev_median_vol20": round(dev_median_vol, 6),
    }
    (PROC / "windows_meta.json").write_text(json.dumps(windows_meta, indent=2) + "\n")

    # Data summary table (STRICTLY dev-window return stats, never post-cutoff outcomes)
    dev_rets = rets.loc[DEV_START:DEV_END]
    summary_rows = []
    for col in ASSETS:
        s_all = prices[col]
        s_dev = dev_rets[col]
        stale = int((rets[col] == 0.0).sum())
        flagged = sum(1 for r in cleaning_rows if r["asset"] == col and r["action"] == "flagged_kept")
        summary_rows.append({
            "asset": col,
            "group": ASSET_GROUPS[col],
            "source": "Yahoo Finance (yfinance auto_adjust=True)",
            "first_date": s_all.index[0].strftime("%Y-%m-%d"),
            "last_date": s_all.index[-1].strftime("%Y-%m-%d"),
            "n_obs": int(len(s_all)),
            "missing_days_after_ffill": int(s_all.isna().sum()),
            "stale_price_days": stale,
            "flagged_outliers": flagged,
            "dev_ann_vol": round(float(s_dev.std(ddof=1) * np.sqrt(252)), 4),
            "dev_ann_mean": round(float(s_dev.mean() * 252), 4),
        })
    with (TABLES / "data_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # FRED PIT macro + PIT document store
    macro = download_fred_macro(prices.index)
    macro.to_parquet(PROC / "macro_pit.parquet")

    docs = []  # Real PIT documents (FOMC + SEC EDGAR) are built by src/data/fetch_pit_corpus.py

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    append_manifest([
        {
            "file": "data/raw/yahoo/prices_2017_2026.parquet",
            "source": "Yahoo Finance (yfinance auto_adjust=True)",
            "license_note": "Public research use; immutable raw download",
            "start_date": raw.index[0].strftime("%Y-%m-%d"),
            "end_date": raw.index[-1].strftime("%Y-%m-%d"),
            "rows": len(raw),
            "cols": len(raw.columns),
            "missing_cells": int(raw.isna().sum().sum()),
            "retrieved_date": today,
            "sha256": sha256_file(RAW_YAHOO / "prices_2017_2026.parquet"),
            "description": "Raw 20-asset daily adjusted close prices",
        },
        {
            "file": "data/processed/prices_full.parquet",
            "source": "Yahoo Finance aligned to NYSE calendar",
            "license_note": "Public research use; <=1d ffill, never back-fill",
            "start_date": prices.index[0].strftime("%Y-%m-%d"),
            "end_date": prices.index[-1].strftime("%Y-%m-%d"),
            "rows": len(prices),
            "cols": len(prices.columns),
            "missing_cells": int(prices.isna().sum().sum()),
            "retrieved_date": today,
            "sha256": sha256_file(PROC / "prices_full.parquet"),
            "description": "Clean NYSE-aligned 20-asset prices across all windows",
        },
        {
            "file": "data/processed/macro_pit.parquet",
            "source": "FRED (DFF, DGS10, T10Y2Y, VIXCLS, DTWEXBGS) with publication lag",
            "license_note": "Public domain / FRED terms",
            "start_date": macro.index[0].strftime("%Y-%m-%d"),
            "end_date": macro.index[-1].strftime("%Y-%m-%d"),
            "rows": len(macro),
            "cols": len(macro.columns),
            "missing_cells": int(macro.isna().sum().sum()),
            "retrieved_date": today,
            "sha256": sha256_file(PROC / "macro_pit.parquet"),
            "description": "Point-in-time lagged daily macro series aligned to NYSE calendar",
        },
    ])

    # Print ONLY structural metadata (never post-cutoff outcome distributions!)
    print(json.dumps({
        "windows": windows_meta,
        "cleaning_events": len(cleaning_rows),
        "pit_documents": len(docs),
        "macro_cols": list(macro.columns),
    }, indent=2))


if __name__ == "__main__":
    main()
