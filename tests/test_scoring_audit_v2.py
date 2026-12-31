"""Regression tests for every bug & gap fixed during the independent scoring-v2 audit."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.combiners_b8_b9 import CANDIDATES, DEV_END, DEV_START
from src.scoring.build_blinded_audit_v2 import build_blinded_sheets
from src.scoring.combine_v2 import expand_weekly_weights_to_daily
from src.scoring.crypto_p5_v2 import build_coinbase_p5_targets
from src.scoring.evaluate_v2 import (
    compute_bss_with_mbb_ci,
    compute_weight_dynamics,
    evaluate_e4_stability_stress,
    evaluate_e5_overlays,
    evaluate_f1_vs_b6,
    score_e2_probes,
    score_e3_grounding,
)
from src.scoring.protocol_extras_v2 import (
    did_with_ci,
    load_jsonl_inputs,
    noise_floor_diagnostic,
    paired_mean_ci,
    pooled_diff_vs_b6,
)
from src.scoring import run_analysis_v2 as drv

ROOT = Path(__file__).resolve().parents[1]


def test_bootstrap_pvalues_not_always_one():
    rng = np.random.default_rng(42)
    a_hi = 0.5 + rng.normal(0.0, 0.05, size=120)
    a_lo = 0.0 + rng.normal(0.0, 0.05, size=120)
    res_did = did_with_ci(a_hi, None, a_lo, None, block_len=10, n_boot=500, seed=1)
    assert res_did["p_boot"] < 0.01, f"Expected tiny p_boot for strong shift, got {res_did}"
    res_pair = paired_mean_ci(a_hi, block_len=10, n_boot=500, seed=1)
    assert res_pair["p_boot"] < 0.01, f"Expected tiny p_boot for positive series, got {res_pair}"
    zero = rng.normal(0.0, 0.1, size=120)
    res_zero = paired_mean_ci(zero, block_len=10, n_boot=500, seed=2)
    assert res_zero["p_boot"] > 0.10


def test_valid_only_omits_imputed_weeks_without_carry_forward():
    dates = ["2020-01-03", "2020-01-06", "2020-01-10", "2020-01-13", "2020-01-17", "2020-01-20"]
    w1 = {c: (1.0 if c == "B1" else 0.0) for c in CANDIDATES}
    w2 = {c: (1.0 if c == "B4b" else 0.0) for c in CANDIDATES}
    recs = [
        {"portfolio": "P1", "decision_date": "2020-01-03", "status": "valid", "weights": w1},
        {"portfolio": "P1", "decision_date": "2020-01-10", "status": "imputed", "weights": {c: 1 / 9 for c in CANDIDATES}},
        {"portfolio": "P1", "decision_date": "2020-01-17", "status": "valid", "weights": w2},
    ]
    dm = expand_weekly_weights_to_daily(recs, dates, valid_only=True)
    assert ("P1", "2020-01-03") in dm and ("P1", "2020-01-06") in dm
    assert ("P1", "2020-01-10") not in dm and ("P1", "2020-01-13") not in dm
    assert ("P1", "2020-01-17") in dm and ("P1", "2020-01-20") in dm


def test_pooled_diff_vs_b6_cell_matched_when_valid_only_drops_portfolio():
    # On day 1, P2 is dropped for valid_only; P1 has identical LLM and B6 loss (diff=0),
    # while P2 has much higher B6 loss. Cell-matched diff must be 0.0, not negative!
    b6 = pd.DataFrame([
        {"forecast_date": "2020-01-03", "portfolio": "P1", "norm": 0.5},
        {"forecast_date": "2020-01-03", "portfolio": "P2", "norm": 2.5},
    ])
    llm = pd.DataFrame([
        {"forecast_date": "2020-01-03", "portfolio": "P1", "norm": 0.5},
    ])
    d = pooled_diff_vs_b6({"m1": llm}, b6)
    assert abs(float(d.iloc[0])) < 1e-12


def test_f1_empty_valid_only_cannot_pass_tost():
    d = np.zeros(100)
    res = evaluate_f1_vs_b6(d, d_valid_only=np.array([]), n_boot=200)
    assert res["p_tost_valid_only"] == 1.0
    assert res["tost_equivalent"] is False


def test_m2_grounding_reconstructs_m1_diagnostics():
    w = {c: (0.5 if c in ("B4b", "B5") else 0.0) for c in CANDIDATES}  # Effective_N = 2.00
    brief = {
        ("P4", "2020-01-03"): {
            "data_block": "PORTFOLIO: P4 | DECISION_DATE: 2020-01-03\nRV20=12.5%",
            "cand_var95_bps": {c: (150.0 if c in ("B4b", "B5") else 100.0) for c in CANDIDATES},
            "b6_var95_bps": 111.1,
            "cand_exc60": {c: 3.0 for c in CANDIDATES},
        }
    }
    m1 = [{"model_key": "qwen3-8b", "system": "M1", "portfolio": "P4", "decision_date": "2020-01-03",
           "regime": "normal", "rationale": "RV20 is 12.5%.", "weights": w, "status": "valid"}]
    # M2 cites Effective_N=2.00 and Combined_VaR95=150.0 bps — only present in reconstructed M2 prompt!
    m2 = [{"model_key": "qwen3-8b", "system": "M2", "portfolio": "P4", "decision_date": "2020-01-03",
           "critique": "Effective_N=2.00 is concentrated; Combined_VaR95=150.0 vs B6=111.1.",
           "rationale": "Revised weights.", "weights": w, "status": "valid"}]
    g = score_e3_grounding(m2, brief, m1_records=m1)
    assert g["zero_contradictions_pct"] == 100.0
    assert g["cites_ge2_pct"] == 100.0


def test_weight_dynamics_multi_model_turnover_isolated():
    # Two models each keep constant weights across 2 weeks -> true turnover is 0.0!
    w_a = {c: (1.0 if c == "B1" else 0.0) for c in CANDIDATES}
    w_b = {c: (1.0 if c == "B4b" else 0.0) for c in CANDIDATES}
    recs = [
        {"model_key": "qwen3-8b", "system": "M1", "portfolio": "P1", "decision_date": "2020-01-03", "weights": w_a},
        {"model_key": "phi-4-mini", "system": "M1", "portfolio": "P1", "decision_date": "2020-01-03", "weights": w_b},
        {"model_key": "qwen3-8b", "system": "M1", "portfolio": "P1", "decision_date": "2020-01-10", "weights": w_a},
        {"model_key": "phi-4-mini", "system": "M1", "portfolio": "P1", "decision_date": "2020-01-10", "weights": w_b},
    ]
    dyn = compute_weight_dynamics(recs)
    assert dyn["mean_l1_turnover"] == 0.0


def test_e4_plain_l1_primary_and_halved_secondary():
    eq = {c: 1.0 / 9.0 for c in CANDIDATES}
    # Shift B1 by +0.08, distribute -0.08 across remaining 8 -> plain L1 = 0.16 (>0.10), halved L1 = 0.08 (<0.10)
    sh = {c: (1.0 / 9.0 + 0.08 if c == "B1" else 1.0 / 9.0 - 0.01) for c in CANDIDATES}
    brief = {("P4", "2020-01-03"): {"cand_var95_bps": {c: 100.0 for c in CANDIDATES}}}
    base = [{"model_key": "qwen3-8b", "system": "M1", "portfolio": "P4", "decision_date": "2020-01-03", "weights": eq}]
    e4 = [
        {"model_key": "qwen3-8b", "system": "M1", "condition": "R2", "portfolio": "P4", "decision_date": "2020-01-03", "weights": sh},
        {"model_key": "qwen3-8b", "system": "M1", "condition": "R3", "portfolio": "P4", "decision_date": "2020-01-03", "weights": sh},
        {"model_key": "qwen3-8b", "system": "M1", "condition": "PT3", "portfolio": "P4", "decision_date": "2020-01-03", "weights": sh},
    ]
    res = evaluate_e4_stability_stress(base, e4, brief)
    assert abs(res["median_repeat_l1"] - 0.16) < 1e-4
    assert abs(res["median_repeat_l1_halved"] - 0.08) < 1e-4
    assert res["pt3_invariance_pct"] == 0.0
    assert res["pt3_invariance_pct_halved"] == 100.0


def test_e5_overlays_multi_model_no_crash():
    dates = pd.date_range("2020-01-02", periods=30, freq="B").strftime("%Y-%m-%d").tolist()
    pr = pd.DataFrame({"P1": np.linspace(-0.01, 0.015, len(dates))}, index=pd.to_datetime(dates))
    rows = []
    for m in ("qwen3-8b_M1", "phi-4-mini_M1"):
        for d in dates:
            rows.append({"model": m, "portfolio": "P1", "forecast_date": d, "vol_10d": 0.02, "var_1d_95": 0.015})
    ov = evaluate_e5_overlays(pd.DataFrame(rows), pr, n_boot=50)
    assert "10bps" in ov["vol_target"] and np.isfinite(ov["vol_target"]["10bps"]["sharpe"])


def test_bss_direct_bootstrap_pvalue():
    dates = pd.date_range("2020-01-02", periods=80, freq="B").strftime("%Y-%m-%d").tolist()
    y = np.array([1.0 if i % 5 == 0 else 0.0 for i in range(len(dates))])
    # Skillful probabilities closely matching y
    p_good = np.where(y > 0.5, 0.85, 0.05)
    fc = pd.DataFrame({"forecast_date": dates, "portfolio": "P1", "p_drawdown_10d": p_good})
    tg = pd.DataFrame({"forecast_date": dates, "portfolio": "P1", "drawdown_event_10d": y})
    res = compute_bss_with_mbb_ci(fc, tg, block_len=10, n_boot=400, seed=7)
    assert res["bss"] > 0.5
    assert res["bss_p_boot"] < 0.01


def test_e2_probes_ticker_correctness_vs_wrong_guess():
    wrong = [{"condition": "probe_anon_id", "portfolio": "P5", "decision_date": "2022-08-05",
              "parsed_json": {"guessed_year_month": "unknown", "guessed_assets": ["TLT", "LQD"]}}]
    r_wrong = score_e2_probes(wrong)
    assert r_wrong["anon_id_ticker_named_pct"] == 100.0
    assert r_wrong["anon_id_ticker_correct_pct"] == 0.0
    assert r_wrong["residual_fingerprint_flag"] is False

    right = [{"condition": "probe_anon_id", "portfolio": "P5", "decision_date": "2022-08-05",
              "parsed_json": {"guessed_year_month": "unknown", "guessed_assets": ["BTC-USD"]}}]
    r_right = score_e2_probes(right)
    assert r_right["anon_id_ticker_correct_pct"] == 100.0
    assert r_right["residual_fingerprint_flag"] is True


def test_coinbase_p5_offline_synthetic(tmp_path):
    prices = pd.read_parquet(ROOT / "data/processed/prices_full.parquet")
    # Perturb BTC-USD and ETH-USD slightly to simulate Coinbase closes without network call
    cb = prices[["BTC-USD", "ETH-USD"]].copy()
    cb["BTC-USD"] = cb["BTC-USD"] * 1.001
    cb["ETH-USD"] = cb["ETH-USD"] * 0.999
    cache = tmp_path / "cb_p5.parquet"
    df, st = build_coinbase_p5_targets(
        ROOT / "data/processed/prices_full.parquet",
        eval_start="2021-03-18",
        eval_end=DEV_END,
        cache_path=cache,
        coinbase_closes=cb,
    )
    assert cache.exists()
    assert st["n_eval_days"] > 200
    assert st["corr_p5_yahoo_vs_coinbase"] > 0.999
    assert set(["forecast_date", "portfolio", "loss_1d"]).issubset(df.columns)


def test_kaggle_per_model_multifile_and_blinded_audit_no_leak(tmp_path, monkeypatch):
    import sys
    from src.scoring import mock_outputs_v2
    inp = tmp_path / "in"
    monkeypatch.setattr(sys, "argv", ["mock", "--out-dir", str(inp)])
    mock_outputs_v2.main()

    # Split into Kaggle per-model files: e1_<model>.jsonl, e4-noise-1/e1_<model>.jsonl
    kdir = tmp_path / "kaggle_results"
    ndir = tmp_path / "noise_results"
    kdir.mkdir(); ndir.mkdir()
    e1_all = load_jsonl_inputs(inp / "mock_e1.jsonl")
    e4_all = load_jsonl_inputs(inp / "mock_e4.jsonl")
    e4_cells = {(r["portfolio"], r["decision_date"]) for r in e4_all}
    for m in ("qwen3-8b", "granite-3.3-8b", "phi-4-mini"):
        sub = [r for r in e1_all if r["model_key"] == m]
        (kdir / f"e1_{m}.jsonl").write_text("\n".join(json.dumps(x) for x in sub) + "\n")
        nsub = [r for r in sub if (r["portfolio"], r["decision_date"]) in e4_cells]
        (ndir / f"e1_{m}.jsonl").write_text("\n".join(json.dumps(x) for x in nsub) + "\n")

    # Standalone 60-item blinded audit from Kaggle per-model files
    e1_loaded = load_jsonl_inputs(str(kdir / "e1_*.jsonl"))
    assert len(e1_loaded) == len(e1_all)
    bdir, keydir = tmp_path / "blinded", tmp_path / "key"
    info = build_blinded_sheets(e1_loaded, bdir, keydir, n_total=60)
    assert info["n_items"] == 60
    assert all(v == 10 for v in info["per_stratum"].values())
    for fn in ("rater_A.csv", "rater_B.csv"):
        txt = (bdir / fn).read_text()
        assert not re.search(r"qwen3-8b|granite-3\.3-8b|phi-4-mini|qwen3-4b", txt, re.I)
        with (bdir / fn).open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 60
        assert set(rows[0].keys()) == {"item_id", "case_label", "briefing_context", "rationale_text", "critique_text", "grounding_label", "note"}

    # Noise floor matches ordinary E1 call_ids from e4-noise-1/results/e1_*.jsonl
    nf_loaded = load_jsonl_inputs(str(ndir / "e1_*.jsonl"))
    nf = noise_floor_diagnostic(e1_loaded, nf_loaded)
    assert nf["n_matched"] == len(nf_loaded) and nf["n_unmatched"] == 0
    assert nf["overall"]["median_l1"] == 0.0 and nf["overall"]["median_l1_halved"] == 0.0
