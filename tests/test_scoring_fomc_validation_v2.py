"""D-046/D-047 regression tests. Mock runner outputs are checked for structure only."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.llm.runner_v2 import MockBackend, run_briefings
from src.models.combiners_b8_b9 import CANDIDATES, DEV_END, DEV_START
from src.scoring import mock_outputs_v2
from src.scoring import run_analysis_v2 as drv
from src.scoring.combine_v2 import expand_weekly_weights_to_daily
from src.scoring.fomc_v2 import score_fomc
from src.scoring.metrics import pinball_loss
from src.scoring.protocol_extras_v2 import load_jsonl_inputs, pooled_diff_vs_b6
from src.scoring.validate_inputs_v2 import (
    DIAGNOSTIC_LISTS, MAIN_MODELS, InputValidationError, cells_from_briefings,
    record_cell, validate_real_inputs,
)

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("e1", "e2", "e4", "e6", "noise_floor", "fomc")
SOURCES = {e: ROOT / "data" / "processed" / f"briefings_{e}.jsonl" for e in ("e1", "e2", "e4", "e6")}
SOURCES["noise_floor"] = ROOT / "audit" / "noise_floor_v2" / "briefings_e1.jsonl"
SOURCES["fomc"] = ROOT / "audit" / "fomc_v2" / "briefings_e6.jsonl"


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    root = tmp_path_factory.mktemp("fullsize")
    inputs, paths = {}, {}
    for name in NAMES:
        d = root / name
        d.mkdir()
        exp = {"noise_floor": "e1", "fomc": "e6"}.get(name, name)
        rows = []
        for m in MAIN_MODELS + (("qwen3-4b",) if name == "e6" else ()):
            out = d / f"{exp}_{m}.jsonl"
            run_briefings(SOURCES[name], out, m, backend_name="mock", batch_size=16,
                          platform="kaggle_t4x2", gpu_name="Tesla T4", run_id=f"mock-{name}")
            rows.extend(load_jsonl_inputs(out))
        inputs[name] = rows
        paths[name] = str(d / f"{exp}_*.jsonl")
    return inputs, paths


def _modified(inputs, name, fn):
    out = dict(inputs)
    out[name] = list(inputs[name])
    fn(out[name])
    return out


def test_full_size_real_runner_outputs_are_accepted(full):
    inputs, _ = full
    res = validate_real_inputs(inputs)
    assert res["counts"] == {"e1": 4080, "e2": 2106, "e4": 1296, "e6": 624, "noise_floor": 216, "fomc": 192}
    assert set(res["platform_by_model"]) == set(MAIN_MODELS) | {"qwen3-4b"}


@pytest.mark.parametrize("name", ["noise_floor", "fomc"])
def test_diagnostic_lists_match_diagnostic_briefings(name):
    data = json.loads(DIAGNOSTIC_LISTS[name].read_text())
    raw = SOURCES[name].read_bytes()
    assert data["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert data["cells"] == cells_from_briefings(load_jsonl_inputs(SOURCES[name]))


def test_runner_imputed_outputs_are_accepted(full, tmp_path):
    # All-imputed runner output must remain acceptable: imputed decisions are still recorded cells.
    inputs, _ = full
    out = dict(inputs)
    for name in NAMES:
        rows = list(inputs[name])
        for j, r in enumerate(rows):
            if r["system"] in ("M1", "M2", "TOP1"):
                rows[j] = {**r, "status": "imputed", "weights": {c: 1 / 9 for c in CANDIDATES}, "raw_sum": None}
                break
        out[name] = rows

    class Garbage(MockBackend):
        def generate_batch(self, prompts, *args, **kwargs):
            gs = super().generate_batch(prompts, *args, **kwargs)
            return [{**g, "raw_text": "not json"} for g in gs]

    # Exercise the actual runner's imputation path on E6 (including TOP1).
    generated = {}
    for m in MAIN_MODELS + ("qwen3-4b",):
        p = tmp_path / f"e6_{m}.jsonl"
        rows = load_jsonl_inputs(SOURCES["e6"])
        subset = []
        for cond in ("top1", "qwen3_4b"):
            subset += [r for r in rows if r["condition"] == cond][:1]
        src = tmp_path / f"src_{m}.jsonl"
        src.write_text("".join(json.dumps(r) + "\n" for r in subset))
        run_briefings(src, p, m, backend_name="mock", platform="kaggle_t4x2", backend_override=Garbage(m))
        for r in load_jsonl_inputs(p):
            assert r["status"] == "imputed"
            generated[record_cell(r)] = r
    out["e6"] = [generated.get(record_cell(r), r) for r in inputs["e6"]]
    assert len(generated) == 5
    assert validate_real_inputs(out)["validated"]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("problem", ["missing", "duplicate", "unexpected", "absent_input"])
def test_each_input_rejects_bad_cells(full, name, problem):
    inputs, _ = full

    def mutate(rows):
        # Use a cell near the end to include the qwen3-4b / probe portion where applicable.
        i = len(rows) - 1
        if problem == "missing":
            rows.pop(i)
        elif problem == "duplicate":
            rows.append(dict(rows[i]))
        elif problem == "unexpected":
            r = dict(rows[i])
            r["decision_date"] = "2099-01-01"
            r["call_id"] = record_cell(r)
            rows.append(r)
        else:
            rows.clear()

    expected = "missing" if problem == "absent_input" else problem
    with pytest.raises(InputValidationError, match=f"{name}: .*{expected}"):
        validate_real_inputs(_modified(inputs, name, mutate))


def test_missing_whole_model_and_inconsistent_call_id(full):
    inputs, _ = full
    with pytest.raises(InputValidationError, match="e1: 1360 missing"):
        out = dict(inputs)
        out["e1"] = [r for r in inputs["e1"] if r["model_key"] != "phi-4-mini"]
        validate_real_inputs(out)
    with pytest.raises(InputValidationError, match="e2: 1 unexpected"):
        validate_real_inputs(_modified(inputs, "e2", lambda rows: rows.__setitem__(0, {**rows[0], "call_id": "wrong"})))
    with pytest.raises(InputValidationError, match="e6: .*unexpected"):
        validate_real_inputs(dict(inputs, e6=inputs["e6"] + inputs["fomc"][:1]))


@pytest.mark.parametrize("name", NAMES)
def test_mixed_platform_within_model_is_rejected(full, name):
    inputs, _ = full

    def mutate(rows):
        # Change the complete input group for one model, so mixing occurs across experiments.
        m = rows[0]["model_key"]
        for i, r in enumerate(rows):
            if r["model_key"] == m:
                rows[i] = {**r, "platform": "colab_t4"}

    with pytest.raises(InputValidationError, match="mixes platforms"):
        validate_real_inputs(_modified(inputs, name, mutate))


def test_different_models_may_use_different_platforms(full):
    inputs, _ = full
    out = {
        n: [{**r, "platform": "colab_t4"} if r["model_key"] == "phi-4-mini" else r for r in rows]
        for n, rows in inputs.items()
    }
    assert validate_real_inputs(out)["platform_by_model"]["phi-4-mini"] == "colab_t4"
    with pytest.raises(InputValidationError, match="missing platform"):
        validate_real_inputs(_modified(inputs, "e1", lambda rows: rows.__setitem__(0, {**rows[0], "platform": None})))


class _StopBeforeScoring(Exception):
    pass


@pytest.mark.parametrize("name", [None, *NAMES])
def test_real_driver_validates_all_inputs_before_reading_market_data(full, tmp_path, monkeypatch, name):
    inputs, paths = full
    # Bypass only the lock in this test and stop before any market data is read.
    monkeypatch.setattr(drv, "assert_scoring_allowed", lambda *a, **k: {"touches_test_window": True})

    def stop(*a, **k):
        raise _StopBeforeScoring()

    monkeypatch.setattr(drv.pd, "read_parquet", stop)
    ps = dict(paths)
    if name is not None:
        p = tmp_path / "partial.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in inputs[name][1:]))
        ps[name] = str(p)
    kwargs = dict(
        e1_path=ps["e1"], e2_path=ps["e2"], e4_path=ps["e4"], e6_path=ps["e6"],
        noise_floor_path=ps["noise_floor"], fomc_path=ps["fomc"], fomc_decision="run",
        briefings_dir=ROOT / "data/processed", baselines_path=tmp_path / "none",
        targets_path=tmp_path / "none", port_rets_path=tmp_path / "none", out_dir=tmp_path / "out",
    )
    if name is None:
        with pytest.raises(_StopBeforeScoring):
            drv.run_full_analysis(**kwargs)
    else:
        with pytest.raises(InputValidationError, match=f"{name}: 1 missing"):
            drv.run_full_analysis(**kwargs)


def _w(**kw):
    w = {c: 0.0 for c in CANDIDATES}
    w.update(kw)
    return w


def test_sensitivity_valid_only_drops_out_of_band_weeks():
    a = _w(**{CANDIDATES[0]: 1.0})
    recs = []
    for d, rs, st in [
        ("2020-01-06", 1.0, "valid"),
        ("2020-01-13", 0.6, "valid_normalized"),
        ("2020-01-20", 0.8, "valid_normalized"),
        ("2020-01-27", 1.2, "valid_normalized"),
        ("2020-02-03", 1.4, "valid_normalized"),
        ("2020-02-10", None, "valid"),
        ("2020-02-17", 1.0, "imputed"),
    ]:
        recs.append({"portfolio": "P2", "decision_date": d, "weights": a, "raw_sum": rs, "status": st})
    days = ["2020-01-06", "2020-01-13", "2020-01-14", "2020-01-20", "2020-01-27",
            "2020-02-03", "2020-02-10", "2020-02-17"]
    primary = expand_weekly_weights_to_daily(recs, days, valid_only=True)
    assert len(primary) == 7
    sens = expand_weekly_weights_to_daily(recs, days, valid_only=True, sensitivity_band=(0.8, 1.2))
    assert sorted(d for _, d in sens) == ["2020-01-06", "2020-01-20", "2020-01-27"]
    imputed = expand_weekly_weights_to_daily(recs, days, sensitivity_band=(0.8, 1.2))
    assert len(imputed) == 8
    assert imputed[("P2", "2020-01-13")] == _w(**{c: 1 / 9 for c in CANDIDATES})


def _synthetic_fomc():
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2020-01-06", periods=11)]
    weeks = [dates[0], dates[5], dates[10]]
    a, b = _w(**{CANDIDATES[0]: 1.0}), _w(**{CANDIDATES[1]: 0.5, CANDIDATES[0]: 0.5})
    e1, noise, fomc = [], [], []
    for m in MAIN_MODELS:
        for s in ("M1", "M2"):
            for p in ("P2", "P6"):
                for d in weeks:
                    e1.append({"experiment": "e1", "model_key": m, "system": s, "condition": "post_named",
                               "portfolio": p, "decision_date": d, "weights": a, "status": "valid", "seed": 3,
                               "call_id": f"e1|{m}|{s}|post_named|{p}|{d}"})
            for p in ("P2", "P6"):
                for d in (weeks[0], weeks[2]):
                    w = b if (m == MAIN_MODELS[0] and s == "M1") else a
                    fomc.append({"experiment": "e6", "model_key": m, "system": s, "condition": "fomc",
                                 "portfolio": p, "decision_date": d, "weights": w, "status": "valid", "seed": 3})
            base = next(r for r in e1 if r["model_key"] == m and r["system"] == s)
            shift = 0.1 if s == "M1" else 0.2
            noise.append({**base, "weights": _w(**{CANDIDATES[0]: 1 - shift, CANDIDATES[1]: shift})})
    bl, tg = [], []
    for p in ("P2", "P6"):
        for i, d in enumerate(dates):
            for j, c in enumerate(CANDIDATES):
                bl.append({"portfolio": p, "forecast_date": d, "model": c, "var_1d_95": 10.0 + 5.0 * j})
            tg.append({"portfolio": p, "forecast_date": d, "loss_1d": 5.0 + 2.0 * i})
    grouped = {}
    for r in e1:
        grouped.setdefault(f"{r['model_key']}_{r['system']}", []).append(r)
    args = dict(fomc_records=fomc, e1_by_lab=grouped, baselines=pd.DataFrame(bl), targets=pd.DataFrame(tg),
                scales={"P2": 2.0, "P6": 4.0}, noise_e1=e1, noise_records=noise)
    return args, dates


def test_fomc_uses_only_selected_holding_weeks_and_matched_noise():
    args, dates = _synthetic_fomc()
    rows = {r["check"]: r for r in score_fomc(**args)}
    assert len(rows) == 8
    selected = [0, 1, 2, 3, 4, 10]

    def loss(v, i):
        return float(pinball_loss(np.array([5.0 + 2 * i]), np.array([v]), 0.95)[0])

    expected = 100 * np.mean([(loss(12.5, i) - loss(10.0, i)) / sc for sc in (2.0, 4.0) for i in selected])
    q = rows["E6_FOMC_exploratory_qwen3-8b_M1_vs_E1"]
    assert q["fomc_n_cells"] == 4 and q["fomc_n_cell_days"] == 12
    assert q["diff_pct"] == pytest.approx(expected, abs=1e-4)
    assert q["fomc_mean_l1"] == pytest.approx(1.0)
    assert q["fomc_mean_l1_halved"] == pytest.approx(0.5)
    assert q["noise_floor_mean_l1"] == pytest.approx(0.2)
    assert rows["E6_FOMC_exploratory_Pooled_M1_vs_E1"]["diff_pct"] == pytest.approx(expected / 3, abs=1e-4)
    assert rows["E6_FOMC_exploratory_Pooled_M2_vs_E1"]["diff_pct"] == 0
    assert rows["E6_FOMC_exploratory_Pooled_M2_vs_E1"]["noise_floor_median_l1"] == pytest.approx(0.4)
    for r in rows.values():
        assert r["p_value"] is None and r["bh_fdr_q"] is None

    changed = copy.deepcopy(args)
    for d in dates[5:10]:
        changed["targets"].loc[changed["targets"]["forecast_date"] == d, "loss_1d"] = 10000.0
    assert {r["check"]: r for r in score_fomc(**changed)} == rows


@pytest.mark.parametrize("problem", ["wrong_condition", "duplicate", "seed"])
def test_fomc_scorer_rejects_mispaired_records(problem):
    args, _ = _synthetic_fomc()
    if problem == "wrong_condition":
        args["fomc_records"][0]["condition"] = "qwen3_4b"
    elif problem == "duplicate":
        args["fomc_records"].append(dict(args["fomc_records"][0]))
    else:
        args["fomc_records"][0]["seed"] = 99
    with pytest.raises(ValueError):
        score_fomc(**args)


def test_dev_pipeline_fomc_sensitivity_labels_and_isolation(tmp_path, monkeypatch):
    inp = tmp_path / "in"
    monkeypatch.setattr(sys, "argv", ["mock", "--out-dir", str(inp)])
    mock_outputs_v2.main()
    e1 = load_jsonl_inputs(inp / "mock_e1.jsonl")
    e6 = load_jsonl_inputs(inp / "mock_e6.jsonl")
    ds = sorted({r["decision_date"] for r in e1 if r["decision_date"] >= "2021-03-18"})
    chosen = {ds[int(i)] for i in np.linspace(0, len(ds) - 1, 16, dtype=int)}
    fomc = []
    for r in e1:
        if r["portfolio"] in ("P2", "P6") and r["decision_date"] in chosen:
            f = {**r, "experiment": "e6", "condition": "fomc", "weights": {c: 1 / 9 for c in CANDIDATES},
                 "status": "valid",
                 "call_id": f"e6|{r['model_key']}|{r['system']}|fomc|{r['portfolio']}|{r['decision_date']}"}
            fomc.append(f)
    assert len(fomc) == 192

    def save(name, rows):
        p = tmp_path / name
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return p

    fp = save("fomc.jsonl", fomc)
    nf = save("nf.jsonl", [dict(r) for r in e1 if r["decision_date"] in chosen and r["portfolio"] == "P6"])
    # Stray FOMC records, including one disguised as TOP1, must not enter other E6 checks.
    contaminated = save("e6_contaminated.jsonl", e6 + fomc + [{**fomc[0], "system": "TOP1", "selected_model": CANDIDATES[0]}])

    # The default mock generator keeps every M2 raw_sum at 1.0; add out-of-band M2 cells for this test.
    for i, r in enumerate(e1):
        if r["system"] == "M2" and r["status"] == "valid" and i % 23 == 0:
            r["raw_sum"] = 1.4
            r["status"] = "valid_normalized"
    e1_custom = save("e1_custom.jsonl", e1)

    common = dict(
        e1_path=e1_custom, e2_path=inp / "mock_e2.jsonl", e4_path=inp / "mock_e4.jsonl",
        briefings_dir=ROOT / "data/processed", baselines_path=ROOT / "results/forecasts/baselines_v2.parquet",
        targets_path=ROOT / "data/processed/targets_full.parquet",
        port_rets_path=ROOT / "data/processed/portfolio_returns_full.parquet",
        eval_start="2021-03-18", eval_end=DEV_END, pre_start=DEV_START, pre_end="2021-03-17",
        n_perm=3, n_boot=50, mock_dev=True, skip_coinbase_fetch=True, noise_floor_path=nf,
    )
    calls = []
    original = drv.evaluate_f1_vs_b6

    def capture(d, *a, **k):
        calls.append((np.asarray(d).copy(), None if k.get("d_valid_only") is None else np.asarray(k["d_valid_only"]).copy()))
        return original(d, *a, **k)

    monkeypatch.setattr(drv, "evaluate_f1_vs_b6", capture)
    out = tmp_path / "with"
    result = drv.run_full_analysis(**common, e6_path=contaminated, fomc_path=fp, fomc_decision="run", out_dir=out)

    first = calls[:4]
    for primary, sens in ((first[0], first[2]), (first[1], first[3])):
        assert not np.array_equal(primary[1], sens[1])
        assert len(sens[1]) <= len(primary[1])

    # Independent reconstruction of the sensitivity valid-only differential.
    from src.scoring.combine_v2 import combine_candidate_rows
    from src.scoring.protocol_extras_v2 import normalized_cell_losses
    bl = pd.read_parquet(common["baselines_path"])
    bl["forecast_date"] = bl["forecast_date"].astype(str)
    tg = pd.read_parquet(common["targets_path"]).reset_index()
    tg["forecast_date"] = pd.to_datetime(tg["date"]).dt.strftime("%Y-%m-%d")
    dev = bl[(bl.model == "B6") & (bl.forecast_date >= DEV_START) & (bl.forecast_date <= DEV_END)].merge(
        tg[["forecast_date", "portfolio", "loss_1d"]], on=["forecast_date", "portfolio"])
    dev["ql"] = pinball_loss(dev.loss_1d.to_numpy(float), dev.var_1d_95.to_numpy(float), 0.95)
    scales = dev.groupby("portfolio").ql.mean().to_dict()
    bl = bl[(bl.forecast_date >= "2021-03-18") & (bl.forecast_date <= DEV_END)]
    tg = tg[(tg.forecast_date >= "2021-03-18") & (tg.forecast_date <= DEV_END)]
    days = sorted(bl.forecast_date.unique())
    b6 = normalized_cell_losses(bl[bl.model == "B6"], tg, scales)
    for j, s in enumerate(("M1", "M2")):
        cells = {}
        for m in MAIN_MODELS:
            sub = [r if (r.get("raw_sum") is not None and 0.8 <= r["raw_sum"] <= 1.2) else {**r, "status": "imputed"}
                   for r in e1 if r["model_key"] == m and r["system"] == s]
            dm = expand_weekly_weights_to_daily(sub, days, valid_only=True)
            cells[m] = normalized_cell_losses(combine_candidate_rows(bl, dm, model_label=m), tg, scales)
        np.testing.assert_allclose(first[2 + j][1], pooled_diff_vs_b6(cells, b6).to_numpy(float))

    t9 = pd.read_csv(out / "tables/T9_robustness.csv")
    fr = t9[t9["check"].str.startswith("E6_FOMC_exploratory_")]
    assert len(fr) == 8
    assert (fr["fomc_n_cells"].iloc[[0, 1, 2, 4, 5, 6]] == 32).all()
    assert fr[["p_value", "bh_fdr_q", "ci_low", "ci_high"]].isna().all().all()
    assert (fr["fomc_mean_l1"] > 0).all()
    assert (fr["noise_floor_mean_l1"] == 0).all()
    assert len(result["fomc_exploratory"]) == 8
    f3 = pd.read_csv(out / "tables/F3_secondary_family.csv")
    assert not f3["test"].str.lower().str.contains("fomc").any()

    t3 = pd.read_csv(out / "tables/T3_main_accuracy.csv")
    assert {"P_SHUF_single_draw_rep0", "P_DIR_single_draw_rep0", "P_SHUF_MC3_mean", "P_DIR_MC3_mean"} <= set(t3["method"])
    assert not ({"P_SHUF", "P_DIR"} & set(t3["method"]))
    t5 = pd.read_csv(out / "tables/T5_leakage_did.csv")
    assert t5["memorization_probe_definition"].str.startswith("self-reported recall").all()
    pd.testing.assert_series_equal(t5["mem_pre_pct"], t5["self_reported_recall_pre_pct"], check_names=False)

    # Clean E6 without FOMC must give identical other results.
    base = tmp_path / "without"
    drv.run_full_analysis(**common, e6_path=inp / "mock_e6.jsonl", out_dir=base)
    for name in ("F3_secondary_family.csv", "T3_main_accuracy.csv", "T5_leakage_did.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(out / "tables" / name), pd.read_csv(base / "tables" / name))
    t9b = pd.read_csv(base / "tables/T9_robustness.csv")
    assert not t9b["check"].str.startswith("E6_FOMC_exploratory_").any()
    mask_a = ~t9["check"].str.contains("FOMC")
    mask_b = ~t9b["check"].str.contains("FOMC")
    pd.testing.assert_frame_equal(
        t9.loc[mask_a, list(t9b.columns)].reset_index(drop=True),
        t9b.loc[mask_b].reset_index(drop=True), check_dtype=False)
