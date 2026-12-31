#!/usr/bin/env python3
"""Restore the Yahoo Finance price files that are not redistributed with this repository.

Steps:
1. Download (or reuse) data/raw/yahoo/prices_2017_2026.parquet and build the processed dataset
   with src.data.build_dataset.
2. Write the development-window price slices used by the development power analysis:
   data/processed/dev_prices_2017_2022.parquet and data/processed/dev_prices_noncrypto_2013_2022.parquet.
3. Compare SHA-256 checksums with data/PRICE_CHECKSUMS.sha256 (the files used in the study).

Yahoo Finance may revise adjusted prices, so a fresh download can differ from the study files.
Use --use-cached to rebuild from an existing data/raw/yahoo/prices_2017_2026.parquet.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

NONCRYPTO_START = "2013-01-02"
DEV_END = "2022-06-30"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--use-cached", action="store_true", help="do not download; use the cached raw Yahoo file")
    ap.add_argument("--skip-noncrypto", action="store_true", help="skip the 2013-2022 non-crypto slice")
    args = ap.parse_args()

    raw_path = ROOT / "data/raw/yahoo/prices_2017_2026.parquet"
    if args.use_cached and not raw_path.exists():
        ap.error(f"{raw_path.relative_to(ROOT)} not found")

    from src.data import build_dataset
    build_dataset.main()

    proc = ROOT / "data/processed"
    prices = pd.read_parquet(proc / "prices_full.parquet")
    prices.loc[:DEV_END].to_parquet(proc / "dev_prices_2017_2022.parquet")

    if not args.skip_noncrypto:
        import yfinance as yf
        from src.data.build_dataset import ASSETS
        cols = [a for a in ASSETS if a not in ("BTC-USD", "ETH-USD")]
        data = yf.download(cols, start=NONCRYPTO_START, end="2022-07-01", auto_adjust=True,
                           progress=False, group_by="column", threads=True)
        close = data["Close"][cols].copy() if hasattr(data.columns, "levels") else data[cols].copy()
        close.index = pd.to_datetime(close.index).tz_localize(None)
        close = close.sort_index()
        close = close[~close.index.duplicated(keep="last")]
        close = close.loc[:DEV_END]
        close.columns.name = "Ticker"
        close.to_parquet(proc / "dev_prices_noncrypto_2013_2022.parquet")

    expected = {}
    for line in (ROOT / "data/PRICE_CHECKSUMS.sha256").read_text().splitlines():
        if line.strip():
            h, f = line.split(None, 1)
            expected[f.strip()] = h
    ok = True
    for f, h in expected.items():
        p = ROOT / f
        if not p.exists():
            print(f"MISSING  {f}")
            ok = False
            continue
        got = sha256(p)
        status = "OK" if got == h else "DIFFERS"
        ok &= got == h
        print(f"{status:8s} {f}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
