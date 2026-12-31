"""Automated Stage 4 data-quality and Stage 5 point-in-time leakage tests."""
from pathlib import Path
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pytest

from src.data.pit_access import (
    ASSET_ANON_MAP,
    LeakageAttemptError,
    PITDataset,
    anonymize_text,
)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


@pytest.fixture(scope="module")
def ds():
    return PITDataset(PROC, ROOT / "configs")


def test_prices_clean_and_nyse_aligned(ds):
    prices = ds.prices
    assert prices.shape[1] == 20
    assert not prices.index.duplicated().any()
    assert not prices.isna().any().any()
    assert (prices > 0).all().all()

    nyse = mcal.get_calendar("NYSE")
    sched = nyse.schedule(
        start_date=prices.index[0].strftime("%Y-%m-%d"),
        end_date=prices.index[-1].strftime("%Y-%m-%d"),
    )
    nyse_days = set(pd.DatetimeIndex(sched.index).tz_localize(None))
    assert set(prices.index).issubset(nyse_days)


def test_weights_sum_to_one_and_drifted_returns_match(ds):
    w = ds.portfolio_weights
    sums = w.sum(axis=1)
    assert np.allclose(sums.values, 1.0, atol=1e-10)

    # Check drifted return identity on a dev-window stretch (no post-cutoff inspection)
    rets = ds.asset_returns.loc["2021-01-04":"2021-02-01"]
    for pid in ("P1", "P2", "P5", "P7"):
        prev_dates = ds.asset_returns.index[ds.asset_returns.index < rets.index[0]][-1:]
        w_prev = w.loc[(prev_dates[0], pid)].values
        for dt in rets.index:
            r_day = rets.loc[dt].values
            expected = float(np.dot(w_prev, r_day))
            actual = float(ds.portfolio_returns.loc[dt, pid])
            assert abs(actual - expected) < 1e-10
            w_prev = w.loc[(dt, pid)].values


def test_forward_targets_use_strictly_future_days():
    p_rets = pd.read_parquet(PROC / "portfolio_returns_full.parquet")
    targets = pd.read_parquet(PROC / "targets_full.parquet")
    dt = pd.Timestamp("2021-03-01")
    idx = p_rets.index.get_loc(dt)
    nxt = p_rets.iloc[idx + 1]
    for pid in ("P1", "P4", "P5"):
        assert abs(targets.loc[(dt, pid), "loss_1d"] - (-nxt[pid])) < 1e-12
    # Final 10 rows have NaN 10d target
    last_dt = p_rets.index[-1]
    assert pd.isna(targets.loc[(last_dt, "P1"), "loss_10d"])


def test_pit_blocks_future_returns_and_future_documents(ds):
    t = pd.Timestamp("2021-06-15")
    view = ds.view(t)
    with pytest.raises(LeakageAttemptError):
        view.get_returns("P1", lookback_days=20, end_date="2021-06-16")
    assert len(view.leakage_attempts) == 1

    future_docs = [d for d in ds.documents if d["_ts_date"] > t]
    assert len(future_docs) > 0
    with pytest.raises(LeakageAttemptError):
        view.read_document(future_docs[0]["evidence_id"])
    assert len(view.leakage_attempts) == 2

    # Recent docs and BM25 search strictly <= t
    recent = view.get_recent_documents(max_docs=5)
    for d in recent:
        assert pd.Timestamp(d["timestamp"]) <= t
    hits = view.search_documents("volatility VIX Treasury", max_results=5)
    for h in hits:
        assert pd.Timestamp(h["timestamp"]) <= t


def test_anonymizer_strips_tickers_and_dates(ds):
    t = pd.Timestamp("2021-06-15")
    sample = "As of 2021-06-15, SPY and BTC-USD moved after the Federal Funds Rate shift in 2021."
    anon = anonymize_text(sample, t)
    assert "SPY" not in anon
    assert "BTC-USD" not in anon
    assert "2021" not in anon
    assert ASSET_ANON_MAP["SPY"] in anon
    assert ASSET_ANON_MAP["BTC-USD"] in anon
    assert "day 0" in anon

    view = ds.view(t, anonymized=True)
    docs = view.get_recent_documents(max_docs=3)
    for d in docs:
        assert "2021" not in d["excerpt"]
        assert "SPY" not in d["excerpt"]
        assert "BTC-USD" not in d["excerpt"]
