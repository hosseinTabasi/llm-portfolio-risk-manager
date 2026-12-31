"""Unit tests for Spec 10.3 log schema, normalization/repair/M2-handoff rules,
E2/E4/E6 runner support (probes, temp=0.7 repeats, PT1-PT4, top1, qwen3-4b), and Colab launcher logic.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from src.llm.runner_v2 import MockBackend, run_briefings
from src.llm.schemas import CANDIDATES, get_json_schema

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

SPEC_10_3_KEYS = {
    "run_id", "experiment", "model_key", "model_repo", "model_revision",
    "platform", "gpu_name", "system", "condition", "portfolio", "decision_date",
    "repeat", "temperature", "seed", "prompt_sha256", "input_tokens",
    "output_tokens", "latency_s", "raw_text", "repair_used", "status",
    "weights", "regime", "action", "rationale", "critique", "error",
}


class FailingThenRepairBackend(MockBackend):
    """Returns out-of-range sum (0.09 < 0.25) on first attempt, then valid or still-invalid on repair."""
    def __init__(self, model_key: str, repair_succeeds: bool = True) -> None:
        super().__init__(model_key)
        self.repair_succeeds = repair_succeeds
        self.calls = 0

    def generate_batch(self, prompts, system, temperatures, seeds, max_tokens=512):
        self.calls += 1
        out = []
        for (sys_p, usr_p), temp, seed in zip(prompts, temperatures, seeds):
            is_repair = "failed validation" in usr_p
            if not is_repair and system == "M1":
                w_bad = {k: 0.01 for k in CANDIDATES}  # sum=0.09 < 0.25
                raw = json.dumps({"regime": "normal", "rationale": "low sum", "weights": w_bad})
            elif is_repair and system == "M1" and not self.repair_succeeds:
                w_bad = {k: 0.01 for k in CANDIDATES}
                raw = json.dumps({"regime": "normal", "rationale": "still low", "weights": w_bad})
            else:
                return super().generate_batch(prompts, system, temperatures, seeds, max_tokens=max_tokens)
            out.append({"raw_text": raw, "input_tokens": 100, "output_tokens": 40, "latency_s": 0.01})
        return out


def test_1_schema_has_no_rationale_max_length():
    for sys_name in ("M1", "M2", "TOP1"):
        sc = get_json_schema(sys_name)
        assert "maxLength" not in sc["properties"]["rationale"]
        if sys_name == "M2":
            assert "maxLength" not in sc["properties"]["critique"]


def test_2_spec_10_3_schema_and_normalization_no_repair(tmp_path: Path):
    # Inject +0.15 sum offset -> raw_sum=1.15, inside [0.25, 4.0] -> valid_normalized with ZERO repairs!
    pilot_p = PROC / "briefings_pilot.jsonl"
    mini = tmp_path / "mini.jsonl"
    mini.write_text("\n".join(pilot_p.read_text().splitlines()[:2]) + "\n")
    out_p = tmp_path / "out.jsonl"

    be = MockBackend("qwen3-8b", inject_sum_offset=0.15)
    summary = run_briefings(mini, out_p, "qwen3-8b", backend_override=be, run_id="test_run_1")
    assert summary["total_calls"] == 4 and summary["repairs"] == 0
    rows = [json.loads(l) for l in out_p.read_text().splitlines()]
    for r in rows:
        assert SPEC_10_3_KEYS.issubset(r.keys())
        assert r["status"] == "valid_normalized"
        assert abs(r["raw_sum"] - 1.15) < 1e-4
        assert abs(r["sum_deviation"] - 0.15) < 1e-4
        assert r["first_attempt_raw_text"] == r["raw_text"]
        assert r["repair_raw_text"] is None
        assert abs(sum(r["weights"].values()) - 1.0) < 1e-9
        if r["system"] == "M2":
            assert r["m1_imputed"] is False


def test_3_repair_and_m1_imputed_handoff_flag(tmp_path: Path):
    pilot_p = PROC / "briefings_pilot.jsonl"
    mini = tmp_path / "mini.jsonl"
    mini.write_text(pilot_p.read_text().splitlines()[0] + "\n")
    out_p = tmp_path / "out_imp.jsonl"

    be = FailingThenRepairBackend("qwen3-8b", repair_succeeds=False)
    run_briefings(mini, out_p, "qwen3-8b", backend_override=be, run_id="test_imp")
    rows = [json.loads(l) for l in out_p.read_text().splitlines()]
    m1 = [r for r in rows if r["system"] == "M1"][0]
    m2 = [r for r in rows if r["system"] == "M2"][0]
    assert m1["status"] == "imputed" and m1["repair_used"] is True
    assert m1["first_attempt_raw_text"] is not None and m1["repair_raw_text"] is not None
    assert abs(m1["first_attempt_raw_sum"] - 0.09) < 1e-4
    assert m2["m1_imputed"] is True


def test_4_e2_e4_e6_conditions_mock(tmp_path: Path):
    # E2: sample 1 of each condition including probes
    e2_all = [json.loads(l) for l in (PROC / "briefings_e2.jsonl").read_text().splitlines() if l.strip()]
    seen = set()
    e2_sub = []
    for r in e2_all:
        if r["condition"] not in seen:
            seen.add(r["condition"])
            e2_sub.append(r)
    e2_p = tmp_path / "e2_sub.jsonl"
    e2_p.write_text("\n".join(json.dumps(x) for x in e2_sub) + "\n")
    e2_out = tmp_path / "e2_out.jsonl"
    s_e2 = run_briefings(e2_p, e2_out, "qwen3-8b", backend_name="mock")
    assert s_e2["total_calls"] == 9  # 3 conds x (M1+M2) + 3 probes
    e2_rows = [json.loads(l) for l in e2_out.read_text().splitlines()]
    assert {"M1", "M2", "MEM_PROBE", "ID_PROBE"}.issubset({r["system"] for r in e2_rows})

    # E4: sample R2, R3 (temp=0.7, different seeds) + PT1..PT4 (temp=0.0)
    e4_all = [json.loads(l) for l in (PROC / "briefings_e4.jsonl").read_text().splitlines() if l.strip()]
    seen4 = set()
    e4_sub = []
    for r in e4_all:
        if r["condition"] not in seen4:
            seen4.add(r["condition"])
            e4_sub.append(r)
    e4_p = tmp_path / "e4_sub.jsonl"
    e4_p.write_text("\n".join(json.dumps(x) for x in e4_sub) + "\n")
    e4_out = tmp_path / "e4_out.jsonl"
    s_e4 = run_briefings(e4_p, e4_out, "qwen3-8b", backend_name="mock")
    assert s_e4["total_calls"] == 12
    e4_rows = [json.loads(l) for l in e4_out.read_text().splitlines()]
    r2_m1 = [r for r in e4_rows if r["condition"] == "R2" and r["system"] == "M1"][0]
    r3_m1 = [r for r in e4_rows if r["condition"] == "R3" and r["system"] == "M1"][0]
    assert r2_m1["repeat"] == 2 and r3_m1["repeat"] == 3
    assert r2_m1["temperature"] == 0.7 and r3_m1["temperature"] == 0.7
    assert r2_m1["weights"] != r3_m1["weights"]  # per-item temp/seed respected!

    # E6: smart filtering between top1 (main models) and qwen3_4b (qwen3-4b)
    e6_all = [json.loads(l) for l in (PROC / "briefings_e6.jsonl").read_text().splitlines() if l.strip()]
    e6_sub = [r for r in e6_all if r["condition"] == "top1"][:2] + [r for r in e6_all if r["condition"] == "qwen3_4b"][:2]
    e6_p = tmp_path / "e6_sub.jsonl"
    e6_p.write_text("\n".join(json.dumps(x) for x in e6_sub) + "\n")
    s_top1 = run_briefings(e6_p, tmp_path / "e6_q8.jsonl", "qwen3-8b", backend_name="mock")
    s_q4 = run_briefings(e6_p, tmp_path / "e6_q4.jsonl", "qwen3-4b", backend_name="mock")
    assert s_top1["total_calls"] == 2  # 2 TOP1 calls only
    assert s_q4["total_calls"] == 4    # 2 x (M1+M2) calls only


def test_5_colab_launcher_quota_detection():
    spec = importlib.util.spec_from_file_location("run_v2_colab", str(ROOT / "runners" / "colab" / "run_v2_colab.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.is_quota_exhausted("Error: You have reached your GPU usage limit on Colab.")
    assert mod.is_quota_exhausted("Cannot connect to GPU backend due to quota")
    assert not mod.is_quota_exhausted("Snapshot downloaded cleanly in 1.2s")
