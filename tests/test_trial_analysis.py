"""Unit tests for src/stats/trial_analysis.py (separate prefill & decode rates on mock trial_raw.jsonl)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.stats.trial_analysis import (
    ModelRates,
    extract_rates_from_trial_jsonl,
    full_study_experiment_table,
)


def test_extract_rates_and_project_hours(tmp_path: Path):
    # Construct a realistic mock trial_raw.jsonl matching colab/trial_worker.py schema
    rows = []
    # Prefill short: 12 prompts x 2400 in tokens, batch_wall_s = 12.0s -> 2400 tok/s batched prefill
    for i in range(12):
        rows.append({
            "model": "qwen3-8b", "mode": "prefill_short", "batch": 0,
            "n_in": 2400, "n_out": 1, "batch_wall_s": 12.0,
        })
    # Free batched: 12 prompts x (2400 in, 300 out), batch_wall_s = 32.0s -> 12s prefill, 20s decode -> 180 tok/s decode
    for i in range(12):
        rows.append({
            "model": "qwen3-8b", "mode": "free", "batch": 0,
            "n_in": 2400, "n_out": 300, "batch_wall_s": 32.0,
        })
    # Single prompt: 3 batches of 1 prompt (2400 in, 300 out), batch_wall_s = 10.0s each
    for b in range(3):
        rows.append({
            "model": "qwen3-8b", "mode": "single", "batch": b,
            "n_in": 2400, "n_out": 300, "batch_wall_s": 10.0,
        })

    jsonl = tmp_path / "trial_raw.jsonl"
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    rates = extract_rates_from_trial_jsonl(jsonl, load_s_by_model={"qwen3-8b": 90.0})
    assert "qwen3-8b" in rates
    r = rates["qwen3-8b"]
    assert abs(r.prefill_tps_batched - 2400.0) < 1.0
    assert abs(r.decode_tps_batched - 180.0) < 1.0
    assert r.decode_tps_single < r.decode_tps_batched

    proj = full_study_experiment_table(rates=r, D_e1=400, P_e1=8, D_e2=120, P_e2=4)
    assert proj["total_expected_calls"] > 100000
    assert proj["batched_gpu_hours_incl_loads"] > 0
    assert proj["single_gpu_hours_incl_loads"] > proj["batched_gpu_hours_incl_loads"]
