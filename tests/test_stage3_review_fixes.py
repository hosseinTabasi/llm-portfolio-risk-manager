import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.baselines import build_portfolios, derived_seed
from src.scoring.reasoning_check import check_output, main as check_main
from src.stats import trial_analysis as ta


def write_trial(tmp_path, missing=None):
    rows, loads = [], {}
    for i, m in enumerate(ta.MAIN_MODELS + (ta.EXTRA_MODEL,)):
        if m == missing:
            continue
        speed = i + 1
        for mode, n_in, n_out, wall in [
            ("prefill_short", 1000, 1, 1.0),
            ("free", 1000, 100, 3.0),
            ("single", 1000, 100, 5.0),
        ]:
            rows.append({"model": m, "engine": "vllm", "mode": mode, "batch": 0,
                         "n_in": n_in * speed, "n_out": n_out * speed, "batch_wall_s": wall})
        loads[m] = {"engine": "vllm", "load_s": 30 + i}
    raw = tmp_path / "trial_raw.jsonl"
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "trial_state.json").write_text(json.dumps({"loads": loads}))
    return raw


def test_per_model_trial_and_comparison(tmp_path):
    raw = write_trial(tmp_path)
    md = tmp_path / "out.md"
    out = ta.cli(["--trial", str(raw), "--markdown", str(md)])["trial"]
    assert out["status"].startswith("MEASURED")
    assert out["rates"]["qwen3-8b"]["decode_tps_batched"] == pytest.approx(50)
    assert out["rates"]["granite-3.3-8b"]["prefill_tps_batched"] == pytest.approx(2000)
    assert out["rates"]["phi-4-mini"]["load_s"] == 32
    assert out["draft"]["expected"]["total_calls"] == 257571
    assert out["draft"]["worst_case"]["total_calls"] == 363448
    assert out["large"]["worst_case"]["total_calls"] == 130152 + 200
    assert "Spec Large" in md.read_text()
    # Prefix-caching savings appear only in the separate sensitivity.
    rates = {k: ta.ModelRates(**v) for k, v in out["rates"].items()}
    plain = ta.project_design("draft", rates)
    assert plain["calendar_assumed_gpu_hours_per_day"] == out["draft"]["expected"]["calendar_assumed_gpu_hours_per_day"]
    assert out["prefix_caching_sensitivity"]["0.40"]["draft"]["expected"]["3"] < plain["calendar_assumed_gpu_hours_per_day"]["3"]["batched_gpu_hours"]


def test_large_base_calls_match_spec():
    blocks = ta.design_workload("large", repair_rate=0.0)
    assert round(sum(b[2] for b in blocks if b[0] != "Prompt_dev")) == 79336


def test_missing_measurements_fail_or_are_labeled(tmp_path):
    raw = write_trial(tmp_path, missing="granite-3.3-8b")
    with pytest.raises(SystemExit):
        ta.cli(["--trial", str(raw), "--output", str(tmp_path / "x.json")])
    out = ta.cli(["--trial", str(raw), "--allow-missing", "--output", str(tmp_path / "x.json")])["trial"]
    assert out["status"].startswith("MIXED")
    assert out["sources"]["granite-3.3-8b"] == "ASSUMED"


def test_direct_rates_file(tmp_path):
    data = {m: {"prefill_tps_batched": 1000 + 100 * i, "decode_tps_batched": 100 + 10 * i, "load_s": 60}
            for i, m in enumerate(ta.MAIN_MODELS + (ta.EXTRA_MODEL,))}
    p = tmp_path / "rates.json"
    p.write_text(json.dumps(data))
    out = ta.cli(["--rates", str(p), "--output", str(tmp_path / "out.json")])["rates"]
    assert out["rates"]["qwen3-4b"]["prefill_tps_batched"] == 1300
    models = out["draft"]["expected"]["models"]
    assert models["granite-3.3-8b"]["batched_gpu_hours"] < models["qwen3-8b"]["batched_gpu_hours"]


def test_seeds_match_spec_and_table():
    with open(ROOT / "configs/seeds.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        h = hashlib.sha256(("20261230|" + r["name"]).encode()).hexdigest()[:8]
        assert r["sha256_prefix_8"] == h
        assert int(r["seed_int"]) == derived_seed(r["name"]) == int(h, 16)


def test_p3_equal_weight_until_60_days():
    cols = ["SPY", "QQQ", "IWM", "XLK", "XLF", "XLE", "XLV", "EFA", "EEM", "SHY",
            "IEF", "TLT", "LQD", "HYG", "GLD", "DBC", "VNQ", "UUP", "BTC-USD", "ETH-USD"]
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=90)
    prices = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, .01, (90, 20)), axis=0), index=idx, columns=cols)
    p, _ = build_portfolios(prices, pd.DatetimeIndex([]), ("P1", "P3"))
    assert np.allclose(p["P1"].values[:60], p["P3"].values[:60])
    changed = prices.copy()
    changed.iloc[61:] *= 1.5
    q, _ = build_portfolios(changed, pd.DatetimeIndex([]), ("P3",))
    assert np.allclose(p["P3"].values[:60], q["P3"].values[:60])


def test_reasoning_check(tmp_path):
    assert check_output('{"var_1d_95": 0.01, "rationale": "Volatility rose."}')["ok"]
    assert check_output('{"tool": "search_documents", "query": "rates"}')["ok"]
    for bad in ["<think>abc</think>{}", "<think>unfinished", 'Let me think. {"a": 1}',
                '{"reasoning": "x"}', "plain text"]:
        assert not check_output(bad)["ok"]
    p = tmp_path / "calls.jsonl"
    p.write_text(json.dumps({"text": '{"a": 1}'}) + "\n")
    assert check_main([str(p)]) == 0
    p.write_text(json.dumps({"text": "</think>{}"}) + "\n")
    assert check_main([str(p)]) == 1


def test_thinking_config():
    yaml = pytest.importorskip("yaml")
    c = yaml.safe_load((ROOT / "configs/tier.yaml").read_text())
    got = {m["key"]: m["chat_template_kwargs"] for m in c["models"]}
    assert got == {
        "qwen3-8b": {"enable_thinking": False},
        "granite-3.3-8b": {"thinking": False},
        "phi-4-mini": {},
        "qwen3-4b": {"enable_thinking": False},
    }
