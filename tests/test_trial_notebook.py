"""Local checks for colab/trial_throughput.ipynb (no GPU, no model downloads)."""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "colab" / "trial_throughput.ipynb"
LIB = ROOT / "colab" / "trial_lib.py"

sys.path.insert(0, str(ROOT / "colab"))
import trial_lib  # noqa: E402


def notebook():
    return json.loads(NB.read_text())


def cell_sources():
    nb = notebook()
    return ["".join(c["source"]) for c in nb["cells"]]


def test_notebook_json_structure():
    nb = notebook()
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 10
    for c in nb["cells"]:
        assert c["cell_type"] in {"code", "markdown"}
        assert isinstance(c["source"], list)
        if c["cell_type"] == "code":
            assert c["outputs"] == []
            assert c["execution_count"] is None


def test_every_code_cell_compiles():
    for i, src in enumerate(cell_sources()):
        if notebook()["cells"][i]["cell_type"] == "code":
            compile(src, f"cell_{i}", "exec")


def test_embedded_library_matches_file():
    lib = LIB.read_text()
    embedded = [s for s in cell_sources() if "# BEGIN trial_lib" in s]
    assert len(embedded) == 1
    body = embedded[0].split("\n", 1)[1]
    body = body.rsplit("# END trial_lib", 1)[0]
    assert body.strip() == lib.strip()


def test_no_remote_control_or_secrets():
    text = NB.read_text().lower()
    for bad in ["ngrok", "cloudflared", "ssh ", "localtunnel", "api_key", "hf_token", "openrouter"]:
        assert bad not in text, bad


def test_models_are_pinned_and_ungated_ids():
    src = "\n".join(cell_sources())
    for repo, rev in [
        ("Qwen/Qwen3-8B-AWQ", "4da05a8edb55c6046cce958586c33b61da07bb79"),
        ("drawais/Granite-3.3-8B-Instruct-AWQ-INT4", "b8e10f889dc1ae7bf649da03342484ae548a4e43"),
        ("solidrust/Mistral-7B-Instruct-v0.3-AWQ", "95b1295ddd1a8673117cdc7bd2a4da2a457bb3f7"),
        ("Qwen/Qwen3-4B-AWQ", "74d4bd2bd4bff9cafc9345221320bffb08b406a3"),
    ]:
        assert repo in src and rev in src
    assert 'dtype="float16"' in src
    assert "vllm==" in src
    assert "2026-12-30.2" in src
    assert "olmo" not in src.lower() or "OLMo 2 was removed" in src
    assert "bitsandbytes-nf4-inflight" not in src


GOOD = {
    "var_1d_95": 0.012, "var_1d_99": 0.021, "var_1d_975": 0.016,
    "var_10d_95": 0.035, "var_10d_99": 0.060, "var_10d_975": 0.048,
    "es_1d_975": 0.020, "es_10d_975": 0.058, "vol_10d": 0.025, "p_drawdown_10d": 0.30,
    "top_risk_contributors": ["SPY"], "rationale": "Recent volatility is moderate.", "evidence_ids": [],
}


def test_extract_plain_and_fenced_and_last_object():
    assert trial_lib.extract_last_json_object(json.dumps(GOOD)) == GOOD
    fenced = "Here is the answer:\n```json\n" + json.dumps(GOOD) + "\n```"
    assert trial_lib.extract_last_json_object(fenced) == GOOD
    two = '{"a": 1} then {"b": {"c": 2}}'
    assert trial_lib.extract_last_json_object(two) == {"b": {"c": 2}}
    assert trial_lib.extract_last_json_object("no json here") is None
    assert trial_lib.extract_last_json_object('{"broken": ') is None


def test_valid_forecast_passes():
    res = trial_lib.score_output(json.dumps(GOOD))
    assert res["valid"], res["reasons"]


def test_missing_field_and_extra_field():
    bad = dict(GOOD)
    del bad["es_1d_975"]
    res = trial_lib.validate_forecast(bad)
    assert not res["valid"] and "missing:es_1d_975" in res["reasons"]
    extra = dict(GOOD, comment="x")
    res = trial_lib.validate_forecast(extra)
    assert not res["valid"] and any(r.startswith("additional_properties") for r in res["reasons"])


def test_sign_and_bounds():
    neg_es = dict(GOOD, es_1d_975=-0.01)
    res = trial_lib.validate_forecast(neg_es)
    assert not res["valid"] and "sign_error:es_1d_975" in res["reasons"]
    small_neg = dict(GOOD, var_1d_95=-0.01)
    res = trial_lib.validate_forecast(small_neg)
    assert res["valid"] and "negative_var:var_1d_95" in res["flags"]
    big_neg = dict(GOOD, var_1d_95=-0.06)
    res = trial_lib.validate_forecast(big_neg)
    assert not res["valid"]
    prob = dict(GOOD, p_drawdown_10d=1.4)
    assert not trial_lib.validate_forecast(prob)["valid"]
    boolean = dict(GOOD, vol_10d=True)
    assert not trial_lib.validate_forecast(boolean)["valid"]


def test_percent_units_flagged_not_silently_fixed():
    pct = dict(GOOD)
    for k in trial_lib.LOSS_FIELDS:
        pct[k] = GOOD[k] * 100
    anchor = {k: GOOD[k] for k in GOOD if isinstance(GOOD[k], float)}
    res = trial_lib.validate_forecast(pct, b6=anchor)
    assert not res["valid"]
    assert "percent_units" in res["reasons"]
    assert pct["var_1d_95"] == GOOD["var_1d_95"] * 100


def test_coherence_is_flag_not_rejection():
    swapped = dict(GOOD, var_1d_99=0.005)
    res = trial_lib.validate_forecast(swapped)
    assert res["valid"]
    assert any(f.startswith("coherence_violation") for f in res["flags"])


def test_optional_var975_may_be_missing():
    obj = dict(GOOD)
    del obj["var_1d_975"]
    del obj["var_10d_975"]
    assert trial_lib.validate_forecast(obj)["valid"]


def test_pinball_loss():
    # VaR 0.02, realized -0.03: exceedance, alpha 0.05 -> (0.05-1)*(-0.03+0.02) = 0.0095
    assert trial_lib.pinball_loss(-0.03, 0.02, 0.05) == pytest.approx(0.0095)
    # no exceedance: 0.05*(0.01+0.02) = 0.0015
    assert trial_lib.pinball_loss(0.01, 0.02, 0.05) == pytest.approx(0.0015)


def test_projection():
    h = trial_lib.project_gpu_hours({"a": 3600}, {"a": 1.0}, 0, 0, overhead=1.0)
    assert h == pytest.approx(1.0)


def _exec_prompt_cells():
    ns = {}
    srcs = cell_sources()
    for src in srcs:
        if src.startswith("import os, sys, json"):
            exec(src, ns)
        if src.startswith("PRICE_CSV"):
            exec(src, ns)
        if "def build_prompt" in src:
            exec(src, ns)
    return ns


def test_prompts_built_from_embedded_real_data():
    ns = _exec_prompt_cells()
    prompts = ns["PROMPTS"]
    assert len(prompts) == 28
    assert len([p for p in prompts if p["length_class"] == "short"]) == 24
    assert len([p for p in prompts if p["length_class"] == "long"]) == 4
    assert ns["DATES"][0] == "2024-01-02"
    assert ns["DATES"][-1] == "2025-01-31"
    assert len(ns["DATES"]) == 272
    for p in prompts:
        assert p["date"] < "2025-01-01"
        assert ("Last 60 daily portfolio returns" in p["user"]) or ("Last 180 daily portfolio returns" in p["user"])
        assert "var_1d_95" in p["user"]
        assert p["anchor"]["var_1d_95"] > 0
        assert p["anchor"]["es_1d_975"] >= p["anchor"]["var_1d_975"] - 1e-12
        assert p["realized"]["r_1d"] is not None
        assert p["realized"]["r_10d"] is not None
        assert math.isfinite(p["anchor"]["vol_10d"])
    # weights sum to 1
    for pid in ["P1", "P2", "P3", "P5"]:
        w = ns["weights_at"](pid, prompts[0]["t_idx"])
        assert sum(w.values()) == pytest.approx(1.0)


def test_worker_is_embedded_and_isolated():
    src = "\n".join(cell_sources())
    worker = (ROOT / "colab" / "trial_worker.py").read_text()
    assert worker.rstrip() in src
    assert "subprocess.Popen" in src
    assert "start_new_session=True" in src
    assert "delete_weights" in src
    assert "enable_thinking" in worker
    assert "add_special_tokens=False" in worker
    assert "double BOS" in worker


def test_crypto_portfolio_and_no_silent_template_fallback():
    ns = _exec_prompt_cells()
    w = ns["weights_at"]("P5", ns["PROMPTS"][0]["t_idx"])
    assert w["BTC-USD"] == 0.40
    assert w["ETH-USD"] == 0.20
    worker = (ROOT / "colab" / "trial_worker.py").read_text()
    assert "except TypeError" not in worker
    assert "chat_template_override" in worker
