"""Platform-agnostic, per-batch checkpointed, idempotent-resume LLM runner (Spec v2 Sections 4.5, 4.6, 10.3)."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.llm.prompts_v2 import (
    SYSTEM_PROMPT,
    format_id_probe_prompt,
    format_m1_user_prompt,
    format_m2_user_prompt,
    format_mem_probe_prompt,
    format_repair_prompt,
    format_top1_user_prompt,
)
from src.llm.schemas import CANDIDATES, get_json_schema
from src.llm.validator import EQUAL_WEIGHTS, impute_b6, validate_response

MODEL_REGISTRY = {
    "qwen3-8b": {
        "repo": "Qwen/Qwen3-8B-AWQ",
        "rev": "4da05a8edb55c6046cce958586c33b61da07bb79",
        "quantization": "awq_marlin",
        "enable_thinking": False,
    },
    "granite-3.3-8b": {
        "repo": "drawais/Granite-3.3-8B-Instruct-AWQ-INT4",
        "rev": "b8e10f889dc1ae7bf649da03342484ae548a4e43",
        "quantization": None,
        "enable_thinking": False,
    },
    "phi-4-mini": {
        "repo": "microsoft/Phi-4-mini-instruct",
        "rev": "cfbefacb99257ffa30c83adab238a50856ac3083",
        "quantization": None,
        "enable_thinking": False,
    },
    "qwen3-4b": {
        "repo": "Qwen/Qwen3-4B-AWQ",
        "rev": "74d4bd2bd4bff9cafc9345221320bffb08b406a3",
        "quantization": "awq_marlin",
        "enable_thinking": False,
    },
}


def infer_repeat(rec: dict) -> int:
    if "repeat" in rec and rec["repeat"] is not None:
        return int(rec["repeat"])
    cond = str(rec.get("condition", ""))
    if cond == "R2":
        return 2
    if cond == "R3":
        return 3
    return 1


def prompt_sha256(system_prompt: str, user_prompt: str) -> str:
    h = hashlib.sha256()
    h.update(system_prompt.encode("utf-8"))
    h.update(b"\n---\n")
    h.update(user_prompt.encode("utf-8"))
    return h.hexdigest()


def compute_m1_diagnostics(rec: dict, w: dict[str, float]) -> tuple[float, float, float]:
    sum_sq = sum(float(w[k]) ** 2 for k in CANDIDATES)
    eff_n = 1.0 / max(sum_sq, 1e-12)
    m1_var95 = sum(float(w[k]) * float(rec["cand_var95_bps"][k]) for k in CANDIDATES)
    m1_exc60 = sum(float(w[k]) * float(rec["cand_exc60"][k]) for k in CANDIDATES)
    return eff_n, m1_var95, m1_exc60


def _detect_gpu_name(backend_name: str, gpu_name: str | None) -> str:
    if gpu_name:
        return gpu_name
    if backend_name == "mock":
        return "mock_cpu"
    try:
        import torch
        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    return "unknown_gpu"


class MockBackend:
    """Deterministic mock backend supporting all E1-E6 systems and per-item (temperature, seed)."""

    def __init__(self, model_key: str, inject_sum_offset: float = 0.0) -> None:
        cfg = MODEL_REGISTRY[model_key]
        self.model_key = model_key
        self.model_repo = cfg["repo"]
        self.model_revision = cfg["rev"]
        self.model_id = f"mock://{model_key}"
        self.inject_sum_offset = inject_sum_offset

    def _mock_weights(self, base: dict[str, float], temperature: float, seed: int) -> dict[str, float]:
        if temperature <= 0.0:
            w = dict(base)
        else:
            rng = random.Random(int(seed) + int(round(temperature * 1000)))
            raw = {k: max(0.01, base[k] + rng.uniform(-0.04, 0.04) * temperature) for k in CANDIDATES}
            s = sum(raw.values())
            w = {k: round(raw[k] / s, 4) for k in CANDIDATES}
            diff = round(1.0 - sum(w.values()), 4)
            w[CANDIDATES[-1]] = round(max(0.0, w[CANDIDATES[-1]] + diff), 4)
        if self.inject_sum_offset != 0.0:
            w["B4b"] = round(max(0.0, w["B4b"] + self.inject_sum_offset), 4)
        return w

    def generate_batch(
        self,
        prompts: list[tuple[str, str]],
        system: str,
        temperatures: list[float],
        seeds: list[int],
        max_tokens: int = 512,
    ) -> list[dict]:
        out = []
        for (sys_p, usr_p), temp, seed in zip(prompts, temperatures, seeds):
            if system == "M1":
                base = {"B1": 0.04, "B2a": 0.03, "B2b": 0.03, "B3": 0.10, "B4a": 0.15, "B4b": 0.28, "B5": 0.22, "B_HAR": 0.10, "B7_QR": 0.05}
                w = self._mock_weights(base, temp, seed)
                raw = json.dumps({"regime": "normal", "rationale": "Weighted reactive GARCH/FHS models based on trailing QL130 and coverage.", "weights": w})
            elif system == "M2":
                base = {"B1": 0.05, "B2a": 0.05, "B2b": 0.05, "B3": 0.10, "B4a": 0.15, "B4b": 0.25, "B5": 0.20, "B_HAR": 0.10, "B7_QR": 0.05}
                w = self._mock_weights(base, temp, seed + 17)
                raw = json.dumps({"action": "revise", "critique": "Slightly diversified M1 to reduce concentration.", "rationale": "Balances trailing 130d QL with 60d coverage.", "weights": w})
            elif system == "TOP1":
                sel = "B4b" if (temp == 0.0 or seed % 2 == 0) else "B5"
                raw = json.dumps({"selected_model": sel, "regime": "normal", "rationale": f"{sel} has lowest trailing QL130 with calibrated Exc60."})
            elif system == "MEM_PROBE":
                raw = json.dumps({"known": False, "event": "unknown"})
            else:
                raw = json.dumps({"guessed_year_month": "unknown", "guessed_assets": ["unknown"], "confidence": "low"})
            out.append({
                "raw_text": raw,
                "input_tokens": int(len(sys_p + usr_p) / 4),
                "output_tokens": int(len(raw) / 4),
                "latency_s": 0.002,
            })
        return out


class VLLMBackend:
    def __init__(self, model_key: str, enable_prefix_caching: bool = True) -> None:
        from vllm import LLM
        from transformers import AutoTokenizer

        cfg = MODEL_REGISTRY[model_key]
        self.model_key = model_key
        self.model_repo = cfg["repo"]
        self.model_revision = cfg["rev"]
        self.model_id = f"{cfg['repo']}@{cfg['rev']}"
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["repo"], revision=cfg["rev"], trust_remote_code=True)
        kwargs: dict[str, Any] = {
            "model": cfg["repo"],
            "revision": cfg["rev"],
            "dtype": "float16",
            "gpu_memory_utilization": 0.88,
            "max_model_len": 4096,
            "enable_prefix_caching": bool(enable_prefix_caching),
            "trust_remote_code": True,
        }
        if cfg["quantization"]:
            kwargs["quantization"] = cfg["quantization"]
        self.llm = LLM(**kwargs)

    def _format_chat(self, sys_p: str, usr_p: str) -> str:
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
        kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if self.model_key.startswith("qwen3"):
            kw["enable_thinking"] = False
        try:
            return self.tokenizer.apply_chat_template(msgs, **kw)
        except TypeError:
            kw.pop("enable_thinking", None)
            return self.tokenizer.apply_chat_template(msgs, **kw)

    def generate_batch(
        self,
        prompts: list[tuple[str, str]],
        system: str,
        temperatures: list[float],
        seeds: list[int],
        max_tokens: int = 512,
    ) -> list[dict]:
        from vllm import SamplingParams

        formatted = [self._format_chat(s, u) for s, u in prompts]
        schema = get_json_schema(system)

        def _make_sp(temp: float, seed: int):
            sp_kwargs: dict[str, Any] = {
                "temperature": float(temp),
                "max_tokens": int(max_tokens),
                "seed": int(seed),
            }
            try:
                from vllm.sampling_params import StructuredOutputsParams
                sp_kwargs["structured_outputs"] = StructuredOutputsParams(json=schema)
            except Exception:
                try:
                    from vllm.sampling_params import GuidedDecodingParams
                    sp_kwargs["guided_decoding"] = GuidedDecodingParams(json=schema)
                except Exception:
                    pass
            return SamplingParams(**sp_kwargs)

        sp_list = [_make_sp(t, sd) for t, sd in zip(temperatures, seeds)]
        t0 = time.perf_counter()
        outputs = self.llm.generate(formatted, sp_list, use_tqdm=False)
        elapsed_s = time.perf_counter() - t0
        per_call_s = elapsed_s / max(len(outputs), 1)

        res = []
        for o in outputs:
            gen = o.outputs[0]
            res.append({
                "raw_text": gen.text,
                "input_tokens": len(o.prompt_token_ids),
                "output_tokens": len(gen.token_ids),
                "latency_s": round(per_call_s, 4),
            })
        return res


def load_done_records(out_path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if not out_path.exists():
        return done
    with open(out_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                cid = obj.get("call_id")
                if not cid and all(k in obj for k in ("experiment", "model_key", "system", "condition", "portfolio", "decision_date")):
                    cid = f"{obj['experiment']}|{obj['model_key']}|{obj['system']}|{obj['condition']}|{obj['portfolio']}|{obj['decision_date']}"
                    obj["call_id"] = cid
                if cid:
                    done[cid] = obj
            except json.JSONDecodeError:
                continue
    return done


def append_records(out_path: Path, records: list[dict]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
        f.flush()


def _filter_records_for_model(
    records: list[dict],
    model_key: str,
    conditions: set[str] | None,
) -> list[dict]:
    out = records
    if conditions is not None:
        out = [r for r in out if r.get("condition") in conditions]
    else:
        all_conds = {r.get("condition") for r in out}
        if all_conds == {"top1", "qwen3_4b"}:
            target = "qwen3_4b" if model_key == "qwen3-4b" else "top1"
            out = [r for r in out if r.get("condition") == target]
    return out


def _build_log_record(
    *,
    run_id: str,
    platform: str,
    gpu_name: str,
    backend: Any,
    rec: dict,
    cid: str,
    sys_name: str,
    user_prompt: str,
    input_tokens: int,
    output_tokens: int,
    latency_s: float,
    raw_text: str,
    first_attempt_raw_text: str,
    repair_raw_text: str | None,
    raw_sum: float | None,
    sum_deviation: float | None,
    first_attempt_raw_sum: float | None,
    first_attempt_error: str | None,
    repair_used: bool,
    status: str,
    weights: dict[str, float] | None,
    parsed_json: dict[str, Any] | None,
    error: str | None,
    m1_imputed: bool = False,
) -> dict[str, Any]:
    pj = parsed_json or {}
    return {
        # Exact Spec 10.3 fields
        "run_id": run_id,
        "experiment": rec["experiment"],
        "model_key": backend.model_key,
        "model_repo": backend.model_repo,
        "model_revision": backend.model_revision,
        "platform": platform,
        "gpu_name": gpu_name,
        "system": sys_name,
        "condition": rec["condition"],
        "portfolio": rec["portfolio"],
        "decision_date": rec["decision_date"],
        "repeat": infer_repeat(rec),
        "temperature": float(rec["temperature"]),
        "seed": int(rec["seed"]),
        "prompt_sha256": prompt_sha256(SYSTEM_PROMPT, user_prompt),
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "latency_s": round(float(latency_s), 4),
        "raw_text": raw_text,
        "repair_used": bool(repair_used),
        "status": status,
        "weights": weights,
        "regime": pj.get("regime"),
        "action": pj.get("action"),
        "rationale": pj.get("rationale"),
        "critique": pj.get("critique"),
        "error": error or None,
        # Separate initial/repair outputs + raw sum diagnostics + M2 handoff flag
        "call_id": cid,
        "first_attempt_raw_text": first_attempt_raw_text,
        "repair_raw_text": repair_raw_text,
        "raw_sum": round(raw_sum, 6) if raw_sum is not None else None,
        "sum_deviation": round(sum_deviation, 6) if sum_deviation is not None else None,
        "first_attempt_raw_sum": round(first_attempt_raw_sum, 6) if first_attempt_raw_sum is not None else None,
        "first_attempt_error": first_attempt_error or None,
        "m1_imputed": bool(m1_imputed) if sys_name == "M2" else None,
        "selected_model": pj.get("selected_model"),
        "parsed_json": parsed_json,
    }


def run_briefings(
    briefings_path: Path,
    out_path: Path,
    model_key: str,
    backend_name: str = "mock",
    batch_size: int = 32,
    max_tokens: int = 512,
    on_batch_done=None,
    min_raw_sum: float = 0.25,
    max_raw_sum: float = 4.0,
    strict_sum_tol: float = 0.02,
    enforce_strict_sum: bool = False,
    enable_prefix_caching: bool = True,
    conditions: set[str] | None = None,
    run_id: str | None = None,
    platform: str | None = None,
    gpu_name: str | None = None,
    backend_override: Any = None,
) -> dict:
    raw_records = [json.loads(line) for line in briefings_path.read_text().splitlines() if line.strip()]
    records = _filter_records_for_model(raw_records, model_key, conditions)
    done = load_done_records(out_path)
    backend = backend_override if backend_override is not None else (
        MockBackend(model_key) if backend_name == "mock" else VLLMBackend(model_key, enable_prefix_caching=enable_prefix_caching)
    )
    eff_platform = platform or ("local_mock" if backend_name == "mock" else "colab_t4")
    eff_gpu = _detect_gpu_name(backend_name, gpu_name)
    exp_tag = records[0]["experiment"].lower() if records else "empty"
    eff_run_id = run_id or f"v2_{exp_tag}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    def make_call_id(rec: dict, sys_name: str) -> str:
        return f"{rec['experiment']}|{model_key}|{sys_name}|{rec['condition']}|{rec['portfolio']}|{rec['decision_date']}"

    def run_phase(items: list[tuple[dict, str, str, bool]], sys_name: str) -> dict[str, dict]:
        results: dict[str, dict] = {}
        pending = []
        for rec, cid, up, m1_imp in items:
            if cid in done:
                results[cid] = done[cid]
            else:
                pending.append((rec, cid, up, m1_imp))

        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            temps = [float(rec["temperature"]) for rec, _, _, _ in chunk]
            seeds = [int(rec["seed"]) for rec, _, _, _ in chunk]
            gens = backend.generate_batch(
                [(SYSTEM_PROMPT, up) for _, _, up, _ in chunk],
                sys_name,
                temps,
                seeds,
                max_tokens=max_tokens,
            )

            to_repair = []
            batch_out: dict[str, dict] = {}
            for (rec, cid, up, m1_imp), g in zip(chunk, gens):
                vr = validate_response(
                    sys_name,
                    g["raw_text"],
                    min_raw_sum=min_raw_sum,
                    max_raw_sum=max_raw_sum,
                    strict_sum_tol=strict_sum_tol,
                    enforce_strict_sum=enforce_strict_sum,
                )
                if vr.ok:
                    batch_out[cid] = _build_log_record(
                        run_id=eff_run_id,
                        platform=eff_platform,
                        gpu_name=eff_gpu,
                        backend=backend,
                        rec=rec,
                        cid=cid,
                        sys_name=sys_name,
                        user_prompt=up,
                        input_tokens=g["input_tokens"],
                        output_tokens=g["output_tokens"],
                        latency_s=g["latency_s"],
                        raw_text=g["raw_text"],
                        first_attempt_raw_text=g["raw_text"],
                        repair_raw_text=None,
                        raw_sum=vr.raw_sum,
                        sum_deviation=vr.sum_deviation,
                        first_attempt_raw_sum=vr.raw_sum,
                        first_attempt_error=None,
                        repair_used=False,
                        status=vr.status,
                        weights=vr.weights_final,
                        parsed_json=vr.parsed_json,
                        error=None,
                        m1_imputed=m1_imp,
                    )
                else:
                    to_repair.append((rec, cid, up, m1_imp, g, vr))

            if to_repair:
                rep_prompts = [
                    (SYSTEM_PROMPT, up + "\n\n" + format_repair_prompt(vr0.error_msg, sys_name))
                    for _, _, up, _, _, vr0 in to_repair
                ]
                rep_temps = [0.0] * len(to_repair)
                rep_seeds = [int(rec["seed"]) + 999 for rec, _, _, _, _, _ in to_repair]
                rep_gens = backend.generate_batch(rep_prompts, sys_name, rep_temps, rep_seeds, max_tokens=max_tokens)
                for (rec, cid, up, m1_imp, g0, vr0), g1 in zip(to_repair, rep_gens):
                    vr1 = validate_response(
                        sys_name,
                        g1["raw_text"],
                        min_raw_sum=min_raw_sum,
                        max_raw_sum=max_raw_sum,
                        strict_sum_tol=strict_sum_tol,
                        enforce_strict_sum=enforce_strict_sum,
                    )
                    if vr1.ok:
                        final_vr = vr1
                    else:
                        err_combo = f"initial={vr0.error_msg}; repair={vr1.error_msg}"
                        final_vr = (
                            impute_b6(
                                err_combo,
                                raw_sum=vr1.raw_sum,
                                sum_deviation=vr1.sum_deviation,
                                parsed_json=vr1.parsed_json,
                            )
                            if sys_name in ("M1", "M2", "TOP1")
                            else vr1
                        )
                    batch_out[cid] = _build_log_record(
                        run_id=eff_run_id,
                        platform=eff_platform,
                        gpu_name=eff_gpu,
                        backend=backend,
                        rec=rec,
                        cid=cid,
                        sys_name=sys_name,
                        user_prompt=up,
                        input_tokens=g0["input_tokens"] + g1["input_tokens"],
                        output_tokens=g0["output_tokens"] + g1["output_tokens"],
                        latency_s=g0["latency_s"] + g1["latency_s"],
                        raw_text=g1["raw_text"],
                        first_attempt_raw_text=g0["raw_text"],
                        repair_raw_text=g1["raw_text"],
                        raw_sum=final_vr.raw_sum,
                        sum_deviation=final_vr.sum_deviation,
                        first_attempt_raw_sum=vr0.raw_sum,
                        first_attempt_error=vr0.error_msg,
                        repair_used=True,
                        status=final_vr.status,
                        weights=final_vr.weights_final,
                        parsed_json=final_vr.parsed_json,
                        error=final_vr.error_msg or None,
                        m1_imputed=m1_imp,
                    )

            ordered = [batch_out[cid] for _, cid, _, _ in chunk]
            append_records(out_path, ordered)
            for r in ordered:
                done[r["call_id"]] = r
                results[r["call_id"]] = r
            if on_batch_done is not None:
                on_batch_done(sys_name, len(done))
        return results

    m1_items = [(r, make_call_id(r, "M1"), format_m1_user_prompt(r["data_block"]), False) for r in records if "M1" in r["systems"]]
    m1_res = run_phase(m1_items, "M1")

    m2_items = []
    for r in records:
        if "M2" not in r["systems"]:
            continue
        m1_cid = make_call_id(r, "M1")
        m1_row = m1_res[m1_cid]
        m1_is_imp = m1_row.get("status") == "imputed"
        w1 = m1_row.get("weights") or dict(EQUAL_WEIGHTS)
        reg1 = m1_row.get("regime") or (m1_row.get("parsed_json") or {}).get("regime") or "normal"
        rat1 = m1_row.get("rationale") or (m1_row.get("parsed_json") or {}).get("rationale") or "M1 imputed to equal-weight B6."
        eff_n, m1_v95, m1_exc60 = compute_m1_diagnostics(r, w1)
        up2 = format_m2_user_prompt(
            r["data_block"], w1, reg1, rat1, eff_n, m1_v95, float(r["b6_var95_bps"]), m1_exc60, m1_imputed=m1_is_imp
        )
        m2_items.append((r, make_call_id(r, "M2"), up2, m1_is_imp))
    run_phase(m2_items, "M2")

    top1_items = [(r, make_call_id(r, "TOP1"), format_top1_user_prompt(r["data_block"]), False) for r in records if "TOP1" in r["systems"]]
    if top1_items:
        run_phase(top1_items, "TOP1")

    mem_items = [(r, make_call_id(r, "MEM_PROBE"), format_mem_probe_prompt(r["portfolio"], r.get("p_desc", ""), r["decision_date"]), False) for r in records if "MEM_PROBE" in r["systems"]]
    if mem_items:
        run_phase(mem_items, "MEM_PROBE")

    id_items = [(r, make_call_id(r, "ID_PROBE"), format_id_probe_prompt(r["data_block"]), False) for r in records if "ID_PROBE" in r["systems"]]
    if id_items:
        run_phase(id_items, "ID_PROBE")

    all_out = list(load_done_records(out_path).values())
    n_tot = len(all_out)
    n_val = sum(1 for x in all_out if x["status"] in ("valid", "valid_normalized"))
    n_rep = sum(1 for x in all_out if x["repair_used"])
    return {
        "run_id": eff_run_id,
        "total_calls": n_tot,
        "usable_calls": n_val,
        "valid_calls": n_val,
        "usable_pct": round(100.0 * n_val / max(n_tot, 1), 2),
        "valid_pct": round(100.0 * n_val / max(n_tot, 1), 2),
        "repairs": n_rep,
        "min_raw_sum": min_raw_sum,
        "max_raw_sum": max_raw_sum,
        "enable_prefix_caching": enable_prefix_caching,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--briefings", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=str, required=True, choices=list(MODEL_REGISTRY.keys()))
    ap.add_argument("--backend", type=str, default="mock", choices=["mock", "vllm"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--min-raw-sum", type=float, default=0.25)
    ap.add_argument("--max-raw-sum", type=float, default=4.0)
    ap.add_argument("--strict-sum-tol", type=float, default=0.02)
    ap.add_argument("--enforce-strict-sum", action="store_true")
    ap.add_argument("--disable-prefix-caching", action="store_true")
    ap.add_argument("--conditions", type=str, default="")
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--platform", type=str, default=None)
    ap.add_argument("--gpu-name", type=str, default=None)
    args = ap.parse_args()
    conds = {c.strip() for c in args.conditions.split(",") if c.strip()} or None
    summary = run_briefings(
        args.briefings,
        args.out,
        args.model,
        args.backend,
        args.batch_size,
        args.max_tokens,
        min_raw_sum=args.min_raw_sum,
        max_raw_sum=args.max_raw_sum,
        strict_sum_tol=args.strict_sum_tol,
        enforce_strict_sum=args.enforce_strict_sum,
        enable_prefix_caching=not args.disable_prefix_caching,
        conditions=conds,
        run_id=args.run_id,
        platform=args.platform,
        gpu_name=args.gpu_name,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
