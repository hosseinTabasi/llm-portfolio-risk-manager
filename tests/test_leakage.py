"""Stage 5 step 6 mandatory leakage unit tests + C.3 corpus & ALFRED checks."""
from pathlib import Path
import json
import pandas as pd
import pytest

from src.data.pit_access import (
    LeakageError,
    PITDataset,
    _doc_is_available_at,
    portfolio_asset_anon_map,
)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


@pytest.fixture(scope="module")
def ds():
    return PITDataset(PROC, ROOT / "configs")


def test_1_request_prices_t_plus_1_raises_leakage_error(ds):
    view = ds.view("2021-06-15")
    with pytest.raises(LeakageError):
        view.get_returns("SPY", lookback_days=10, end_date="2021-06-16")


def test_2_document_published_1601_ny_time_refused():
    # 2021-06-15 is EDT (UTC-4), so 16:01 EDT = 20:01 UTC; 16:00 EDT = 20:00 UTC
    t = pd.Timestamp("2021-06-15")
    doc_ok = {"publication_timestamp_utc": "2021-06-15T20:00:00Z", "available_date": "2021-06-15"}
    doc_late = {"publication_timestamp_utc": "2021-06-15T20:01:00Z", "available_date": "2021-06-16"}
    assert _doc_is_available_at(doc_ok, t) is True
    assert _doc_is_available_at(doc_late, t) is False


def test_3_macro_future_vintage_refused(ds):
    view = ds.view("2021-06-15")
    with pytest.raises(LeakageError):
        view.get_macro(vintage_date="2021-06-16")
    # Valid call returns ALFRED vintages strictly <= 2021-06-15
    m = view.get_macro()
    assert "CPI_YOY_ALFRED" in m
    assert "2021-05-31" in str(m["CPI_YOY_ALFRED"])


def test_4_non_iso_date_format_rejected(ds):
    view = ds.view("2021-06-15")
    with pytest.raises(ValueError):
        view.get_returns("SPY", lookback_days=10, end_date="15/06/2021")
    with pytest.raises(ValueError):
        ds.view("06/15/2021")


def test_5_no_target_tool_exposed(ds):
    view = ds.view("2021-06-15")
    assert not hasattr(view, "get_targets")
    assert not hasattr(ds, "targets")


def test_6_path_traversal_portfolio_argument_refused(ds):
    view = ds.view("2021-06-15")
    with pytest.raises(LeakageError):
        view.get_returns("../../data/processed/targets_full.parquet")
    with pytest.raises(LeakageError):
        view.get_summary_stats("../../data/processed/targets.parquet")


def test_real_pit_corpus_has_all_c3_fields_and_no_generated_briefs():
    required = {"id", "source", "title", "publication_timestamp_utc", "available_date", "retrieval_date", "license", "sha256", "text"}
    docs = [json.loads(l) for l in (PROC / "documents_pit.jsonl").read_text().splitlines() if l.strip()]
    assert len(docs) >= 200
    sources = {d["source"] for d in docs}
    assert "federal_reserve_fomc_statement" in sources
    assert "sec_edgar_submission" in sources
    assert "pit_market_macro_brief" not in sources
    for d in docs[:50]:
        assert required.issubset(d.keys())
        assert len(d["sha256"]) == 64


def test_per_portfolio_anonymized_codes_differ_across_portfolios():
    m1 = portfolio_asset_anon_map("P1")
    m2 = portfolio_asset_anon_map("P2")
    assert set(m1.values()) == {f"A{i:02d}" for i in range(1, 21)}
    assert m1 != m2  # distinct permutation per portfolio (Stage 5 step 8)
