"""End-to-end tests for baselines, shared grounding pre-check, and scoring/statistics on mock outputs."""
from pathlib import Path
import numpy as np
import pandas as pd

from src.agents.backends import MockBackend
from src.agents.runner import run_experiment
from src.agents.schema import ForecastWriter
from src.audit.precheck import precheck_rationale
from src.data.pit_access import PITDataset
from src.scoring.evaluate import (
    benjamini_hochberg,
    e2_leakage_did,
    e4_repeat_cv,
    e9_economic_value,
    e10_herding_hit_corr,
    holm_bonferroni,
    paired_block_bootstrap,
    score_forecasts,
    summarize_method,
)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


def test_shared_grounding_precheck():
    res = precheck_rationale(
        "Volatility was 0.0205 and drawdown 0.5000.",
        {"vol": 0.02, "dd": 0.05},
        evidence_ids=["DOC-1", "DOC-BAD"],
        evidence_available_at_t=["DOC-1"],
        evidence_known=["DOC-1", "DOC-FUTURE"],
    )
    assert res["n_numeric"] == 2
    assert res["n_numeric_within_5pct"] == 1
    assert res["n_numeric_outside_5pct"] == 1
    assert res["n_evidence_valid"] == 1
    assert res["n_evidence_invalid"] == 1
    assert res["has_deterministic_failure"] is True


def test_scoring_and_stats_pipeline_on_mock_dev_outputs(tmp_path):
    ds = PITDataset()
    targets = pd.read_parquet(PROC / "targets_full.parquet")
    regimes = pd.read_parquet(PROC / "regimes_full.parquet")

    cfg = {
        "run_id": "mock-eval",
        "experiment": "pilot",
        "window": "dev",
        "date_range": ["2021-01-04", "2021-03-31"],
        "n_dates": 20,
        "methods": ["S1", "S2"],
        "portfolios": ["P2", "P5"],
        "conditions": ["named"],
        "repeats": 2,
        "encoding": "bps",
    }
    out_path = tmp_path / "mock.jsonl"
    for mk in ("qwen3-8b", "granite-3.3-8b"):
        run_experiment(cfg, ds, MockBackend(model_key=mk), out_path, batch_size=16)

    df = pd.DataFrame(ForecastWriter(out_path).read_all())
    scored = score_forecasts(df, targets, regimes)
    assert len(scored) == len(df)
    assert "regime" in scored.columns

    s1_summary = summarize_method(scored[scored["method"] == "S1"])
    assert s1_summary["n"] > 0
    assert np.isfinite(s1_summary["pinball_1d_95"])
    assert 0.0 <= s1_summary["kupiec_p"] <= 1.0

    # Block bootstrap (mean and 20% trimmed mean)
    diff = scored[scored["method"] == "S1"]["pinball_1d_95"].values - scored[scored["method"] == "S2"]["pinball_1d_95"].values
    boot_m = paired_block_bootstrap(diff, block_len=5, n_boot=200, trim=0.0)
    boot_t = paired_block_bootstrap(diff, block_len=5, n_boot=200, trim=0.20)
    assert boot_m["ci_lo"] <= boot_m["est"] <= boot_m["ci_hi"]
    assert boot_t["ci_lo"] <= boot_t["est"] <= boot_t["ci_hi"]

    # Multiple testing
    pvals = {"a": 0.01, "b": 0.04, "c": 0.20}
    hb = holm_bonferroni(pvals)
    bh = benjamini_hochberg(pvals)
    assert hb["a"] == 0.03 and bh["a"] == 0.03

    # E4 repeat CV, E9 economic value, E10 herding
    assert e4_repeat_cv(df) == 0.0  # deterministic mock repeats
    ev = e9_economic_value(scored[(scored["method"] == "S1") & (scored["portfolio"] == "P2") & (scored["model_key"] == "qwen3-8b") & (scored["repeat"] == 1)])
    assert set(ev.keys()) == {"tc_0bps", "tc_10bps", "tc_25bps"}
    herd = e10_herding_hit_corr(scored[(scored["method"] == "S1") & (scored["repeat"] == 1)])
    assert np.isfinite(herd) or np.isnan(herd)  # runs cleanly

    # E2 DiD on synthetic fake rows
    fake_e2 = pd.DataFrame([
        {"window": "pre", "condition": "named", "pinball_1d_95": 0.010},
        {"window": "pre", "condition": "anon", "pinball_1d_95": 0.014},
        {"window": "post", "condition": "named", "pinball_1d_95": 0.015},
        {"window": "post", "condition": "anon", "pinball_1d_95": 0.015},
    ])
    did = e2_leakage_did(fake_e2)
    assert abs(did["did"] - (-0.004)) < 1e-12
