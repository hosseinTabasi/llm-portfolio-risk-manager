"""Tests for S1-S4 harness, tool caching, leakage blocking, repair, sharding, resume, and GPU lock."""
import pytest

from src.agents.backends import MockBackend
from src.agents.harness import CellSpec, run_batch_cells
from src.agents.runner import order_dates_nested, run_experiment
from src.agents.schema import ForecastWriter
from src.agents.tools import ToolCache
from src.data.pit_access import PITDataset


@pytest.fixture(scope="module")
def ds():
    return PITDataset()


def test_harness_runs_s1_to_s4_with_repair_and_tool_cache(ds):
    backend = MockBackend(model_key="qwen3-8b", inject_first_invalid=True)
    cache = ToolCache()
    cells = [
        CellSpec("r1", "pilot", m, pid, "2021-06-15", "dev")
        for m in ("S1", "S2", "S3", "S4")
        for pid in ("P1", "P5")
    ]
    anchors = {
        (pid, "2021-06-15"): {
            "var_1d_95": 0.015, "var_1d_99": 0.025, "var_1d_975": 0.020,
            "var_10d_95": 0.048, "var_10d_99": 0.075, "var_10d_975": 0.062,
            "es_1d_975": 0.027, "es_10d_975": 0.085, "vol_10d": 0.032, "p_drawdown_10d": 0.20,
        }
        for pid in ("P1", "P5")
    }
    recs = run_batch_cells(cells, ds, backend, anchors_b6=anchors, tool_cache=cache)
    assert len(recs) == 8
    assert all(r.status in ("valid", "repaired") for r in recs)
    assert any(r.status == "repaired" for r in recs)  # repair path exercised
    assert all(r.gpu_type == "MOCK_GPU" and r.attention_backend == "MOCK_ATTN" for r in recs)
    # S2 and S4 called get_summary_stats for same (date, portfolio) -> cache hit!
    assert cache.hits >= 2


def test_harness_logs_leakage_attempt_from_tool(ds):
    backend = MockBackend(model_key="qwen3-8b", inject_leakage_tool=True)
    cells = [CellSpec("r1", "pilot", "S2", "P2", "2021-06-15", "dev")]
    recs = run_batch_cells(cells, ds, backend)
    assert len(recs) == 1
    assert recs[0].leakage_attempt is True
    assert recs[0].status == "valid"


def test_nested_date_ordering_and_resumable_sharded_runner(ds, tmp_path):
    dates = [d.strftime("%Y-%m-%d") for d in ds.portfolio_returns.loc["2021-05-03":"2021-05-28"].index]
    nested = order_dates_nested(dates)
    assert len(nested) == len(dates)
    assert set(nested) == set(dates)
    # First 4 entries are the 4 weekly Fridays/week-ends
    assert len(nested[:4]) == 4

    cfg = {
        "run_id": "test-run",
        "experiment": "pilot",
        "window": "dev",
        "date_range": ["2021-05-03", "2021-05-28"],
        "n_dates": 4,
        "methods": ["S1", "S2"],
        "portfolios": ["P2", "P5"],
        "conditions": ["named", "anon"],
        "encoding": "bps",
    }
    out_path = tmp_path / "out.jsonl"
    b0 = MockBackend(model_key="qwen3-8b", gpu_type="T4", attention_backend="TRITON_ATTN")
    s0 = run_experiment(cfg, ds, b0, out_path, shard_index=0, num_shards=2, batch_size=4)
    s1 = run_experiment(cfg, ds, b0, out_path, shard_index=1, num_shards=2, batch_size=4)
    assert s0["written"] == 16
    assert s1["written"] == 16

    # Re-running is idempotent (0 new records)
    s0_again = run_experiment(cfg, ds, b0, out_path, shard_index=0, num_shards=2)
    assert s0_again["written"] == 0
    assert s0_again["skipped_existing"] == 16

    # Mixing GPU type for the same model is blocked
    b_diff = MockBackend(model_key="qwen3-8b", gpu_type="RTX_4090", attention_backend="FLASH_ATTN")
    with pytest.raises(RuntimeError, match="Mixed GPU type"):
        run_experiment(cfg, ds, b_diff, out_path, shard_index=0, num_shards=2)

    rows = ForecastWriter(out_path).read_all()
    assert len(rows) == 32
