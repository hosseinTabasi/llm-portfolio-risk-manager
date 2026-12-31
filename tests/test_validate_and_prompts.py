"""Tests for output schema, validator (including bps/percent unit confusion), and S1-S4 prompt builders."""
import json
import pytest

from src.agents.prompts import (
    build_s1_prompt,
    build_s2_prompt,
    build_s3_role_prompt,
    build_s4_prompt,
)
from src.agents.schema import ForecastRecord, ForecastWriter
from src.agents.validate_output import validate_forecast
from src.data.pit_access import PITDataset

VALID_OBJ = {
    "var_1d_95": 0.015,
    "var_1d_99": 0.025,
    "var_1d_975": 0.020,
    "var_10d_95": 0.048,
    "var_10d_99": 0.075,
    "var_10d_975": 0.062,
    "es_1d_975": 0.027,
    "es_10d_975": 0.085,
    "vol_10d": 0.032,
    "p_drawdown_10d": 0.22,
    "top_risk_contributors": ["SPY", "BTC-USD"],
    "rationale": "20d volatility rose to 0.19 with VIX elevated.",
    "evidence_ids": ["MKT-20210611"],
}


def test_validator_accepts_valid_and_flags_coherence():
    res = validate_forecast(json.dumps(VALID_OBJ), anchor={"var_1d_95": 0.016})
    assert res.valid
    assert res.flags == []

    # Coherence violation is FLAGGED, not rejected (H.5)
    bad_coh = dict(VALID_OBJ, var_1d_99=0.010)
    res2 = validate_forecast(json.dumps(bad_coh), anchor={"var_1d_95": 0.016})
    assert res2.valid
    assert "coherence_violation" in res2.flags
    assert "coherence_var_1d_99_lt_95" in res2.flags


def test_validator_catches_bps_and_percent_unit_confusion():
    bps_obj = dict(VALID_OBJ, var_1d_95=150.0, es_1d_975=270.0, vol_10d=320.0)
    res = validate_forecast(json.dumps(bps_obj), anchor={"var_1d_95": 0.015})
    assert not res.valid
    assert any("unit_confusion_bps" in r for r in res.reasons)

    pct_obj = dict(VALID_OBJ, var_1d_95=0.80)  # 53x anchor -> percent-like
    res2 = validate_forecast(json.dumps(pct_obj), anchor={"var_1d_95": 0.015})
    assert not res2.valid
    assert "unit_confusion_percent_vs_anchor" in res2.reasons


def test_validator_rejects_bad_bounds_and_imputes_var975():
    neg_es = dict(VALID_OBJ, es_1d_975=-0.01)
    assert not validate_forecast(json.dumps(neg_es)).valid

    bad_var = dict(VALID_OBJ, var_1d_95=-0.05)
    assert not validate_forecast(json.dumps(bad_var)).valid

    bad_prob = dict(VALID_OBJ, p_drawdown_10d=1.2)
    assert not validate_forecast(json.dumps(bad_prob)).valid

    no_975 = {k: v for k, v in VALID_OBJ.items() if k not in ("var_1d_975", "var_10d_975")}
    res = validate_forecast(json.dumps(no_975))
    assert res.valid
    assert "imputed_var975" in res.flags
    assert abs(res.parsed["var_1d_975"] - 0.020) < 1e-12


def test_validator_s4_multiplier_conversion_and_clipping():
    s4_raw = {
        "m_var_1d_95": 1.1, "m_var_1d_99": 2.5, "m_var_1d_975": 1.0,
        "m_var_10d_95": 1.0, "m_var_10d_99": 1.0, "m_var_10d_975": 1.0,
        "m_es_1d_975": 1.2, "m_es_10d_975": 1.2, "m_vol_10d": 1.0,
        "shift_logodds_drawdown": 0.5,
        "top_risk_contributors": ["SPY"], "rationale": "Slightly elevated tail.", "evidence_ids": [],
    }
    res = validate_forecast(json.dumps({"final_answer": s4_raw}), is_s4=True, anchor=VALID_OBJ)
    assert res.valid
    assert "clipped" in res.flags
    assert abs(res.parsed["var_1d_99"] - 2.0 * VALID_OBJ["var_1d_99"]) < 1e-12
    assert res.s4_raw_multipliers["m_var_1d_99"] == 2.5


def test_prompts_prefix_sharing_and_anonymization(tmp_path):
    ds = PITDataset()
    view = ds.view("2021-06-15", anonymized=False)
    p_p1 = build_s1_prompt(view, "P1", encoding="bps")
    p_p2 = build_s1_prompt(view, "P2", encoding="bps")
    # Shared date context comes first so prefix matches across same-date portfolios
    shared_prefix = p_p1.user.split("\n\nPortfolio:")[0]
    assert p_p2.user.startswith(shared_prefix)

    # Anonymized E2 prompt has no real tickers or year
    anon_view = ds.view("2021-06-15", anonymized=True)
    p_anon = build_s1_prompt(anon_view, "P5", encoding="bps")
    assert "BTC-USD" not in p_anon.user
    assert "2021" not in p_anon.user
    assert "A19" in p_anon.user

    # Writer round-trip and key deduplication
    writer = ForecastWriter(tmp_path / "forecasts.jsonl")
    rec = ForecastRecord(
        run_id="r1", experiment="E1", method="S1", model_key="qwen3-8b",
        model_id_returned="Qwen/Qwen3-8B-AWQ", portfolio="P1",
        forecast_date="2021-06-15", window="dev", var_1d_95=0.015,
    )
    writer.write(rec)
    assert rec.cell_key() in writer.load_completed_keys()
