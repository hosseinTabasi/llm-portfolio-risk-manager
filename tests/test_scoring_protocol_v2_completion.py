"""Post-freeze scoring completion tests (branch scoring-v2). Dev-window / synthetic data only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.baselines import derived_seed
from src.models.combiners_b8_b9 import CANDIDATES, DEV_END, DEV_START, build_weekly_decision_dates
from src.scoring import run_analysis_v2 as drv
from src.scoring.build_blinded_audit_v2 import build_blinded_sheets, cohens_kappa
from src.scoring.combine_v2 import build_zero_cost_benchmarks
from src.scoring.evaluate_v2 import evaluate_f1_vs_b6
from src.scoring.mock_outputs_v2 import main as _mock_main  # noqa: F401
from src.scoring.protocol_extras_v2 import (
    UNLOCK_ENV, UNLOCK_TOKEN, AnalysisLockError, assert_scoring_allowed, m2_revision_stats,
    pooled_llm_panel, probe_threshold_label, sensitivity_verified,
)
from src.scoring.metrics import pinball_loss

ROOT = Path(__file__).resolve().parents[1]


def _dev():
    fc = pd.read_parquet(ROOT / "results/forecasts/baselines_v2.parquet")
    fc["forecast_date"] = fc["forecast_date"].astype(str)
    fc = fc[(fc.forecast_date >= DEV_START) & (fc.forecast_date <= DEV_END)]
    tgt = pd.read_parquet(ROOT / "data/processed/targets_full.parquet").reset_index()
    tgt["forecast_date"] = pd.to_datetime(tgt["date"]).dt.strftime("%Y-%m-%d")
    tgt = tgt[(tgt.forecast_date >= DEV_START) & (tgt.forecast_date <= DEV_END)]
    b6 = fc[fc.model == "B6"].merge(tgt[["forecast_date", "portfolio", "loss_1d"]], on=["forecast_date", "portfolio"])
    b6["ql"] = pinball_loss(b6.loss_1d.values, b6.var_1d_95.values, 0.95)
    return fc, tgt, b6.groupby("portfolio").ql.mean().to_dict()


def test_f1_requires_ci_excluding_zero(monkeypatch):
    rng = np.random.default_rng(3)
    d = rng.normal(-0.05, 0.05, 200)
    # Force a CI that includes 0 while Holm p is tiny -> must NOT reject.
    import src.scoring.evaluate_v2 as ev
    monkeypatch.setattr(ev, "mbb_ci", lambda *a, **k: (-0.05, -0.2, 0.1))
    r = ev.evaluate_f1_vs_b6(d, d_valid_only=d, holm_p_override=0.001, n_boot=200)
    assert r["reject_h0"] is False and r["verdict"] not in ("superior_to_B6", "inferior_to_B6")
    monkeypatch.setattr(ev, "mbb_ci", lambda *a, **k: (-0.05, -0.09, -0.01))
    r2 = ev.evaluate_f1_vs_b6(d, d_valid_only=d, holm_p_override=0.001, n_boot=200)
    assert r2["reject_h0"] is True and r2["verdict"] == "superior_to_B6"
    # Holm p > 0.05 with CI excluding zero -> no rejection
    r3 = ev.evaluate_f1_vs_b6(d, d_valid_only=d, holm_p_override=0.2, n_boot=200)
    assert r3["reject_h0"] is False


def test_sensitivity_verified_rule():
    prim = {"M1": {"verdict": "equivalent_within_5pct", "pct_diff_vs_b6": 0.2},
            "M2": {"verdict": "equivalent_within_5pct", "pct_diff_vs_b6": 0.3}}
    sens = {"M1": {"verdict": "equivalent_within_5pct", "pct_diff_vs_b6": 0.9},
            "M2": {"verdict": "equivalent_within_5pct", "pct_diff_vs_b6": 0.4}}
    out = sensitivity_verified(prim, sens, False, False)
    assert out["F1_M1"]["verified"] and out["F1_M2"]["verified"] and out["F2"]["verified"]
    sens2 = {"M1": dict(sens["M1"], pct_diff_vs_b6=1.3), "M2": sens["M2"]}
    out2 = sensitivity_verified(prim, sens2, False, False)
    assert not out2["F1_M1"]["verified"] and out2["F1_M2"]["verified"] and not out2["F2"]["verified"]
    sens3 = {"M1": sens["M1"], "M2": dict(sens["M2"], verdict="inconclusive")}
    out3 = sensitivity_verified(prim, sens3, False, False)
    assert not out3["F1_M2"]["verified"] and out3["F1_M1"]["verified"]
    assert not sensitivity_verified(prim, sens, False, True)["F2"]["verified"]


def test_placebo_seed_labels_protocol():
    fc, tgt, scales = _dev()
    sub = fc[fc.portfolio.isin(["P2", "P6"]) & (fc.forecast_date <= "2020-06-30")]
    dates = sorted(sub.forecast_date.unique())
    decs = build_weekly_decision_dates(dates)
    rng = np.random.default_rng(0)
    recs = []
    for m in ("qwen3-8b", "phi-4-mini"):
        for s in ("M1", "M2"):
            for p in ("P2", "P6"):
                for d in decs:
                    recs.append({"model_key": m, "system": s, "portfolio": p, "decision_date": d,
                                 "weights": dict(zip(CANDIDATES, rng.dirichlet(np.ones(9))))})
    a = build_zero_cost_benchmarks(sub, tgt, recs, dates, scales, n_perm=8)
    b = build_zero_cost_benchmarks(sub, tgt, recs, dates, scales, n_perm=8)
    assert a["mc_summary"]["P_SHUF_rep_means"] == b["mc_summary"]["P_SHUF_rep_means"]
    lab = a["mc_summary"]["seed_labels"]
    assert lab["P_SHUF"] == "placebo_shuf|model|sys|pid|rep"
    assert lab["P_DIR"].startswith("placebo_dir|pid|week|rep")
    assert lab["P_SHUF_example"] == "placebo_shuf|phi-4-mini|M1|P2|0" or lab["P_SHUF_example"].startswith("placebo_shuf|")
    assert lab["P_DIR_example"] == f"placebo_dir|P2|{decs[0]}|0"
    assert a["mc_summary"]["P_SHUF_groups"] == ["phi-4-mini|M1", "phi-4-mini|M2", "qwen3-8b|M1", "qwen3-8b|M2"]
    # Changing only one group's weights changes P_SHUF (all groups enter the pool)
    recs2 = [dict(r) for r in recs]
    for r in recs2:
        if r["model_key"] == "qwen3-8b" and r["system"] == "M2":
            r["weights"] = {c: (1.0 if c == "B1" else 0.0) for c in CANDIDATES}
    c = build_zero_cost_benchmarks(sub, tgt, recs2, dates, scales, n_perm=8)
    assert c["mc_summary"]["P_SHUF_rep_means"] != a["mc_summary"]["P_SHUF_rep_means"]
    assert derived_seed("x") == derived_seed("x")


def test_lock_refuses_test_windows(tmp_path, monkeypatch):
    monkeypatch.delenv(UNLOCK_ENV, raising=False)
    with pytest.raises(AnalysisLockError):
        assert_scoring_allowed([("2025-05-07", "2026-12-14")], tmp_path / "o")
    with pytest.raises(AnalysisLockError):
        assert_scoring_allowed([("2022-07-01", "2023-06-30")], tmp_path / "o", unlocked=True)  # env missing
    monkeypatch.setenv(UNLOCK_ENV, UNLOCK_TOKEN)
    with pytest.raises(AnalysisLockError):
        assert_scoring_allowed([("2025-05-07", "2026-12-14")], tmp_path / "o", unlocked=False)
    ok = assert_scoring_allowed([("2025-05-07", "2026-12-14")], tmp_path / "o", unlocked=True)
    assert ok["unlocked"] is True
    # dev windows allowed without unlock, but never inside the repo
    assert_scoring_allowed([(DEV_START, DEV_END)], tmp_path / "o")
    with pytest.raises(AnalysisLockError):
        assert_scoring_allowed([(DEV_START, DEV_END)], ROOT / "results" / "x")


def test_cli_default_is_locked(tmp_path, monkeypatch):
    monkeypatch.delenv(UNLOCK_ENV, raising=False)
    monkeypatch.setattr("sys.argv", ["run", "--e1", str(tmp_path / "none.jsonl"), "--out-dir", str(tmp_path / "o")])
    with pytest.raises(AnalysisLockError):
        drv.main()
    assert not (tmp_path / "o").exists()


def test_m2_revisions_and_probe_thresholds():
    m1 = [{"portfolio": "P2", "decision_date": "2020-01-03", "weights": {c: 1 / 9 for c in CANDIDATES}},
          {"portfolio": "P2", "decision_date": "2020-01-10", "weights": {c: 1 / 9 for c in CANDIDATES}}]
    m2 = [{"portfolio": "P2", "decision_date": "2020-01-03", "action": "revise", "weights": {c: 1 / 9 for c in CANDIDATES}},
          {"portfolio": "P2", "decision_date": "2020-01-10", "action": "revise",
           "weights": {c: (0.5 if c == "B1" else 0.5 / 8) for c in CANDIDATES}}]
    s = m2_revision_stats(m1, m2)
    assert s["m2_revise_rate_pct"] == 100.0 and s["m2_revise_nochange_n"] == 1
    assert probe_threshold_label(5) == "near_chance(<10%)"
    assert probe_threshold_label(30).startswith("residual_fingerprinting")


def test_pooled_panel_equal_weight():
    cells = {}
    for i, m in enumerate(["a", "b", "c"]):
        cells[m] = pd.DataFrame({"forecast_date": ["d1", "d1"], "portfolio": ["P1", "P2"], "norm": [1.0 + i, 3.0 + i]})
    p = pooled_llm_panel(cells)
    assert abs(p["d1"] - np.mean([1, 3, 2, 4, 3, 5])) < 1e-12


def _mock_records():
    rng = np.random.default_rng(1)
    recs = []
    for m in ("qwen3-8b", "granite-3.3-8b", "phi-4-mini"):
        for s in ("M1", "M2"):
            for i in range(12):
                recs.append({"model_key": m, "system": s, "portfolio": "P2", "decision_date": f"2020-01-{i+1:02d}",
                             "rationale": f"B4b low QL {i}", "critique": "ok" if s == "M2" else None, "status": "valid"})
    return recs


def test_blinded_audit_standalone_from_e1_only(tmp_path):
    e1 = tmp_path / "e1.jsonl"
    e1.write_text("\n".join(json.dumps(r) for r in _mock_records()))
    info = build_blinded_sheets([json.loads(l) for l in e1.read_text().splitlines()], tmp_path / "b", tmp_path / "k")
    assert info["n_items"] == 60
    assert set(info["per_stratum"].values()) == {10}
    for rater in ("rater_A", "rater_B"):
        df = pd.read_csv(tmp_path / "b" / f"{rater}.csv")
        assert len(df) == 60
        assert not any(c in df.columns for c in ("model_key", "system", "portfolio", "decision_date"))
    key = pd.read_csv(tmp_path / "k" / "unblinding_key.csv")
    assert len(key) == 60
    a = pd.read_csv(tmp_path / "b" / "rater_A.csv")["item_id"].tolist()
    b = pd.read_csv(tmp_path / "b" / "rater_B.csv")["item_id"].tolist()
    assert a != b and sorted(a) == sorted(b)
    assert cohens_kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0


def test_end_to_end_mock_dev_pipeline(tmp_path, monkeypatch):
    import sys
    from src.scoring import mock_outputs_v2
    inp = tmp_path / "in"
    monkeypatch.setattr(sys, "argv", ["mock", "--out-dir", str(inp)])
    mock_outputs_v2.main()
    out = tmp_path / "out"
    s = drv.run_full_analysis(
        e1_path=inp / "mock_e1.jsonl", e2_path=inp / "mock_e2.jsonl", e4_path=inp / "mock_e4.jsonl",
        e6_path=inp / "mock_e6.jsonl", briefings_dir=ROOT / "data/processed",
        baselines_path=ROOT / "results/forecasts/baselines_v2.parquet",
        targets_path=ROOT / "data/processed/targets_full.parquet",
        port_rets_path=ROOT / "data/processed/portfolio_returns_full.parquet",
        out_dir=out, eval_start="2021-03-18", eval_end=DEV_END, pre_start=DEV_START, pre_end="2021-03-17",
        n_perm=5, n_boot=200, mock_dev=True)
    for t in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9"):
        assert list((out / "tables").glob(f"{t}_*.csv")), t
    for f in range(1, 7):
        assert list((out / "figures").glob(f"F{f}_*.pdf")), f
    assert s["blinded_audit"]["n_items"] == 60
    assert set(s["sensitivity_verified"]) == {"F1_M1", "F1_M2", "F2"}


def test_noise_floor_diagnostic_matches_e1_call_ids():
    from src.scoring.protocol_extras_v2 import noise_floor_diagnostic
    eq = {c: 1 / 9 for c in CANDIDATES}
    shifted = {c: (1 / 9 + 0.2 if c == "B1" else 1 / 9 - 0.2 / 8) for c in CANDIDATES}
    e1 = [
        {"call_id": "E1|qwen3-8b|M1|post_named|P4|2020-01-03", "model_key": "qwen3-8b", "system": "M1", "portfolio": "P4", "decision_date": "2020-01-03", "weights": eq},
        {"call_id": "E1|qwen3-8b|M2|post_named|P4|2020-01-03", "model_key": "qwen3-8b", "system": "M2", "portfolio": "P4", "decision_date": "2020-01-03", "weights": eq},
        {"call_id": "E1|phi-4-mini|M1|post_named|P4|2020-01-03", "model_key": "phi-4-mini", "system": "M1", "portfolio": "P4", "decision_date": "2020-01-03", "weights": eq},
    ]
    rep = [
        {"e1_call_id": "E1|qwen3-8b|M2|post_named|P4|2020-01-03", "weights": shifted},
        {"e1_call_id": "E1|qwen3-8b|M1|post_named|P4|2020-01-03", "weights": eq},
        {"e1_call_id": "E1|phi-4-mini|M1|post_named|P4|2020-01-03", "weights": eq},
        {"e1_call_id": "does-not-exist", "weights": eq},
    ]
    res = noise_floor_diagnostic(e1, rep)
    assert res["n_matched"] == 3 and res["n_unmatched"] == 1
    q = res["per_model"]["qwen3-8b"]
    assert q["n"] == 2 and q["share_l1_lt_010_pct"] == 50.0
    assert abs(q["mean_l1"] - 0.2) < 1e-9  # plain L1 = sum|diff| = 0.2+8*0.025 = 0.4 -> mean (0+0.4)/2
    assert abs(q["mean_l1_halved"] - 0.1) < 1e-9  # halved 0.5*sum|diff| co-reported
    assert res["per_model"]["phi-4-mini"]["share_l1_lt_010_pct"] == 100.0
    assert res["per_model"]["granite-3.3-8b"]["n"] == 0


def test_pipeline_noise_floor_separate_input(tmp_path, monkeypatch):
    import sys
    from src.scoring import mock_outputs_v2
    inp = tmp_path / "in"
    monkeypatch.setattr(sys, "argv", ["mock", "--out-dir", str(inp)])
    mock_outputs_v2.main()
    e1 = [json.loads(l) for l in (inp / "mock_e1.jsonl").read_text().splitlines()]
    e4 = [json.loads(l) for l in (inp / "mock_e4.jsonl").read_text().splitlines()]
    cells = {(r["portfolio"], r["decision_date"]) for r in e4}
    nf = [{"e1_call_id": r["call_id"], "decision_date": r["decision_date"], "weights": r["weights"]}
          for r in e1 if (r["portfolio"], r["decision_date"]) in cells]
    nf_path = tmp_path / "nf.jsonl"
    nf_path.write_text("\n".join(json.dumps(x) for x in nf))
    out = tmp_path / "out"
    s = drv.run_full_analysis(
        e1_path=inp / "mock_e1.jsonl", e2_path=inp / "mock_e2.jsonl", e4_path=inp / "mock_e4.jsonl",
        e6_path=inp / "mock_e6.jsonl", briefings_dir=ROOT / "data/processed",
        baselines_path=ROOT / "results/forecasts/baselines_v2.parquet",
        targets_path=ROOT / "data/processed/targets_full.parquet",
        port_rets_path=ROOT / "data/processed/portfolio_returns_full.parquet",
        out_dir=out, eval_start="2021-03-18", eval_end=DEV_END, pre_start=DEV_START, pre_end="2021-03-17",
        n_perm=5, n_boot=200, mock_dev=True, noise_floor_path=nf_path)
    nfres = s["noise_floor_temp0_reorder"]
    assert nfres["n_matched"] == len(nf) and nfres["n_unmatched"] == 0
    assert nfres["overall"]["median_l1"] == 0.0 and nfres["overall"]["share_l1_lt_010_pct"] == 100.0
    assert (out / "tables" / "noise_floor_temp0_reorder.csv").exists()
