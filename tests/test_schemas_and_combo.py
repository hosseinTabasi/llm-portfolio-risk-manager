"""Unit tests for schemas, validator, renormalization, repair/imputation, convex combo, and mock runner (Section 10.2)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from src.audit.auto_grounding import check_rationale_grounding
from src.llm.runner_v2 import run_briefings
from src.llm.schemas import CANDIDATES
from src.llm.validator import EQUAL_WEIGHTS, validate_response
from src.models.combiners_b8_b9 import combine_row_from_weights


def test_1_validator_valid_renorm_and_invalid():
    w_exact = {k: (0.2 if k == "B4b" else 0.1) for k in CANDIDATES}
    raw_ok = json.dumps({"weights": w_exact, "regime": "normal", "rationale": "VIX is 17.75 and B4b has QL130 7.18."})
    r1 = validate_response("M1", "```json\n" + raw_ok + "\n```")
    assert r1.ok and r1.status == "valid"
    assert abs(sum(r1.weights_final.values()) - 1.0) < 1e-12

    # Within +/-0.02 tolerance -> valid_renormalized
    w_off = dict(w_exact)
    w_off["B4b"] = 0.215  # sum = 1.015
    r2 = validate_response("M1", json.dumps({"weights": w_off, "regime": "elevated", "rationale": "ok"}))
    assert r2.ok and r2.status == "valid"
    assert abs(sum(r2.weights_final.values()) - 1.0) < 1e-12

    # Outside +/-0.02 but inside [0.25, 4.0] -> valid_normalized
    w_norm = dict(w_exact)
    w_norm["B4b"] = 0.30  # sum = 1.10
    r3 = validate_response("M1", json.dumps({"weights": w_norm, "regime": "stress", "rationale": "norm"}))
    assert r3.ok and r3.status == "valid_normalized" and abs(r3.raw_sum - 1.10) < 1e-6
    # Outside [0.25, 4.0] -> invalid
    w_low = {k: 0.01 for k in CANDIDATES}  # sum = 0.09 < 0.25
    r3_low = validate_response("M1", json.dumps({"weights": w_low, "regime": "stress", "rationale": "low"}))
    assert not r3_low.ok and r3_low.status == "invalid"
    w_hi = {k: 0.50 for k in CANDIDATES}  # sum = 4.50 > 4.0
    r3_hi = validate_response("M1", json.dumps({"weights": w_hi, "regime": "stress", "rationale": "hi"}))
    assert not r3_hi.ok and r3_hi.status == "invalid"


def test_2_convex_combination_preserves_coherence():
    rng = np.random.default_rng(7)
    v95 = rng.uniform(0.01, 0.03, size=9)
    v975 = v95 + rng.uniform(0.002, 0.01, size=9)
    v99 = v975 + rng.uniform(0.002, 0.01, size=9)
    es975 = v975 + rng.uniform(0.001, 0.015, size=9)
    cand = {
        "var_1d_95": v95, "var_1d_975": v975, "var_1d_99": v99, "es_1d_975": es975,
        "var_10d_95": v95 * 3, "var_10d_975": v975 * 3, "var_10d_99": v99 * 3, "es_10d_975": es975 * 3,
        "vol_10d": rng.uniform(0.02, 0.08, size=9),
        "p_drawdown_10d": rng.uniform(0.05, 0.40, size=9),
    }
    w = rng.dirichlet(np.ones(9))
    comb = combine_row_from_weights(cand, w)
    assert 0 < comb["var_1d_95"] <= comb["var_1d_975"] <= comb["var_1d_99"]
    assert comb["es_1d_975"] >= comb["var_1d_975"]
    assert comb["vol_10d"] > 0 and 0 <= comb["p_drawdown_10d"] <= 1


def test_3_auto_grounding_and_mock_runner_resume(tmp_path: Path):
    g = check_rationale_grounding("VIX is 17.75 and B4b QL130 is 7.18 bps.", "VIX(t-1)=17.75 | B4b QL130=7.18")
    assert g["zero_contradictions"] and g["cites_ge2_figures"] and g["n_models_cited"] == 1

    pilot_path = Path(__file__).resolve().parents[1] / "data" / "processed" / "briefings_pilot.jsonl"
    out_jsonl = tmp_path / "pilot_mock.jsonl"
    s1 = run_briefings(pilot_path, out_jsonl, "qwen3-8b", backend_name="mock", batch_size=16)
    assert s1["total_calls"] == 80 and s1["valid_calls"] == 80
    # Idempotent resume: rerunning must produce exact same 80 lines (0 duplicates)
    s2 = run_briefings(pilot_path, out_jsonl, "qwen3-8b", backend_name="mock", batch_size=16)
    assert s2["total_calls"] == 80
    assert len(out_jsonl.read_text().splitlines()) == 80
