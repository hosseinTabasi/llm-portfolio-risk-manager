#!/usr/bin/env python3
"""One-model worker for colab/trial_throughput.ipynb (trial version 2026-12-30.2).

The notebook writes this file and starts it once per model, so GPU memory is
released when the process exits and a crash cannot stop the other models.
Engines: vllm (pre-quantized 4-bit checkpoint), transformers (installed version,
bitsandbytes NF4, separate virtual environment), mock (local dry run only).
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

JOB = json.load(open(sys.argv[1]))
CFG = JOB["config"]
SPEC = JOB["model"]
ENGINE = JOB["engine"]
OUT_DIR = JOB["out_dir"]
RAW_PATH = JOB["raw_path"]
STATE_PATH = JOB["state_path"]
RESULT_PATH = JOB["result_path"]
PROMPTS = json.load(open(JOB["prompts_path"]))
VERSION = CFG["trial_version"]

sys.path.insert(0, JOB["lib_dir"])
from trial_lib import score_output  # noqa: E402

RESULT = {"model": SPEC["key"], "engine": ENGINE, "status": "started", "modes": {}, "load_s": None}
PHASE_PATH = JOB.get("phase_path")


def set_phase(phase):
    """Tell the parent whether this worker is still downloading/loading or already generating."""
    if not PHASE_PATH:
        return
    tmp = PHASE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"phase": phase, "time": time.time()}, f)
    os.replace(tmp, PHASE_PATH)


class StopTrial(Exception):
    pass


def log(*a):
    print("[worker %s]" % SPEC["key"], *a, flush=True)


def write_result():
    tmp = RESULT_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(RESULT, f, indent=1, default=str)
    os.replace(tmp, RESULT_PATH)


def load_state():
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH) as f:
            st = json.load(f)
        if st.get("trial_version") == VERSION:
            return st
    return {"trial_version": VERSION, "done": {}, "loads": {}, "errors": {}}


def save_state(st):
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1, default=str)
    os.replace(tmp, STATE_PATH)


def append_raw(records):
    with open(RAW_PATH, "a") as f:
        for r in records:
            f.write(json.dumps(r, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def log_error(where, exc):
    os.makedirs(os.path.join(OUT_DIR, "errors"), exist_ok=True)
    path = os.path.join(OUT_DIR, "errors", "%s__%s__%s.txt" % (SPEC["key"], where, time.strftime("%Y%m%d-%H%M%S")))
    with open(path, "w") as f:
        f.write("trial_version %s\nmodel %s\nengine %s\nwhere %s\n\n" % (VERSION, SPEC["key"], ENGINE, where))
        f.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
    st = load_state()
    st.setdefault("errors", {}).setdefault(SPEC["key"], []).append({"where": where, "error": repr(exc)[:1000], "traceback_file": path})
    save_state(st)
    log("ERROR in", where, ":", repr(exc)[:500], "traceback:", path)
    return path


def gpu_peak_gb():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e9
    except Exception:
        pass
    return None


def gpu_used_gb_smi():
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return float(out.strip().splitlines()[0]) / 1024.0
    except Exception:
        return None


# ---------------------------------------------------------------- chat rendering

def render_prompt(tok, user):
    """Render system+user with the model's own chat template. Any failure raises.

    Returns (text, token_ids). Token ids are produced with add_special_tokens=False
    because the rendered text already contains any BOS the template emits.
    """
    msgs = [{"role": "system", "content": JOB["system_prompt"]}, {"role": "user", "content": user}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if SPEC["family"] == "Qwen3":
        kwargs["enable_thinking"] = False
    if SPEC.get("chat_template_override"):
        # The third-party Mistral AWQ repository ships a template that rejects the system role.
        # Use the official template from the pinned upstream revision instead.
        kwargs["chat_template"] = SPEC["chat_template_override"]
    text = tok.apply_chat_template(msgs, **kwargs)
    if not isinstance(text, str) or not text:
        raise RuntimeError("chat template returned no text")
    if SPEC["family"] == "Qwen3" and "<think>\n\n</think>" not in text:
        raise RuntimeError("Qwen3 thinking is not off: rendered prompt lacks the empty <think> block")
    if SPEC["family"] == "Granite" and "Today's Date" in text:
        raise RuntimeError("Granite template inserted today's date; rendering is not deterministic")
    if "strftime_now" in text:
        raise RuntimeError("template left an unevaluated date expression")
    ids = tok(text, add_special_tokens=False)["input_ids"]
    bos = tok.bos_token_id
    if bos is not None and len(ids) >= 2 and ids[0] == bos and ids[1] == bos:
        raise RuntimeError("double BOS token at the start of the prompt")
    if SPEC["family"] == "Mistral" and not (ids and ids[0] == bos and (len(ids) < 2 or ids[1] != bos)):
        raise RuntimeError("Mistral prompt does not start with exactly one BOS")
    return text, list(ids)


# ---------------------------------------------------------------- engines

class VLLMEngine:
    name = "vllm"

    def __init__(self):
        from vllm import LLM
        self.llm = LLM(
            model=SPEC["repo"],
            revision=SPEC["revision"],
            dtype="float16",
            max_model_len=SPEC["max_model_len"],
            gpu_memory_utilization=CFG["gpu_memory_utilization"],
            max_num_seqs=CFG["max_num_seqs"],
            seed=CFG["seed"],
            enable_prefix_caching=False,
            download_dir=JOB["download_dir"],
        )
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(SPEC["repo"], revision=SPEC["revision"], cache_dir=JOB["download_dir"])

    def generate(self, items, max_tokens, constrained):
        from vllm import SamplingParams
        kw = dict(temperature=0.0, top_p=1.0, max_tokens=max_tokens, seed=CFG["seed"])
        if constrained:
            from vllm.sampling_params import StructuredOutputsParams
            kw["structured_outputs"] = StructuredOutputsParams(json=JOB["json_schema"])
        sp = SamplingParams(**kw)
        prompts = [{"prompt_token_ids": it["ids"]} for it in items]
        try:
            import torch
            torch.cuda.synchronize()
        except Exception:
            pass
        t0 = time.time()
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        try:
            import torch
            torch.cuda.synchronize()
        except Exception:
            pass
        wall = time.time() - t0
        recs = []
        for it, o in zip(items, outs):
            c = o.outputs[0]
            engine_ids = list(o.prompt_token_ids or [])
            recs.append({
                "text": c.text, "finish_reason": c.finish_reason,
                "n_in": len(engine_ids) if engine_ids else len(it["ids"]),
                "n_out": len(c.token_ids),
                "engine_prompt_ids_match": engine_ids == list(it["ids"]) if engine_ids else None,
            })
        return recs, wall


class TransformersEngine:
    name = "transformers"

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(SPEC["base_repo"], revision=SPEC["base_revision"], cache_dir=JOB["download_dir"])
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            SPEC["base_repo"], revision=SPEC["base_revision"], quantization_config=qc,
            dtype=torch.float16, device_map={"": 0}, cache_dir=JOB["download_dir"],
        )
        self.model.eval()

    def generate(self, items, max_tokens, constrained):
        if constrained:
            raise RuntimeError("constrained decoding is not implemented for the Transformers fallback")
        torch = self.torch
        bs = CFG["fallback_batch_size"]
        recs = []
        t0 = time.time()
        for i in range(0, len(items), bs):
            chunk = items[i:i + bs]
            width = max(len(it["ids"]) for it in chunk)
            pad = self.tok.pad_token_id
            input_ids = [[pad] * (width - len(it["ids"])) + list(it["ids"]) for it in chunk]
            mask = [[0] * (width - len(it["ids"])) + [1] * len(it["ids"]) for it in chunk]
            enc = {"input_ids": torch.tensor(input_ids, device="cuda"), "attention_mask": torch.tensor(mask, device="cuda")}
            torch.cuda.synchronize()
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=False, pad_token_id=pad)
            torch.cuda.synchronize()
            eos = self.model.generation_config.eos_token_id
            eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
            for j in range(len(chunk)):
                gen = out[j][width:].tolist()
                kept = []
                finished = False
                for t in gen:
                    if t == pad and pad not in eos_ids:
                        break
                    kept.append(t)
                    if t in eos_ids:
                        finished = True
                        break
                text = self.tok.decode(kept, skip_special_tokens=True)
                recs.append({
                    "text": text, "finish_reason": "stop" if finished else ("length" if len(kept) >= max_tokens else None),
                    "n_in": len(chunk[j]["ids"]), "n_out": len(kept), "engine_prompt_ids_match": True,
                })
        return recs, time.time() - t0


class MockEngine:
    """Deterministic fake engine for local dry runs. No GPU and no downloads."""
    name = "mock"

    def __init__(self):
        if SPEC["key"] == os.environ.get("TRIAL_MOCK_FAIL_MODEL"):
            raise RuntimeError("mock load failure requested for " + SPEC["key"])
        self.calls = 0

    def generate(self, items, max_tokens, constrained):
        delay = float(os.environ.get("TRIAL_MOCK_DELAY_S", "0"))
        t0 = time.time()
        recs = []
        for k, it in enumerate(items):
            if delay:
                time.sleep(delay)
            self.calls += 1
            obj = {
                "var_1d_95": 0.012, "var_1d_99": 0.021, "var_1d_975": 0.016,
                "var_10d_95": 0.035, "var_10d_99": 0.060, "var_10d_975": 0.048,
                "es_1d_975": 0.020, "es_10d_975": 0.058, "vol_10d": 0.025, "p_drawdown_10d": 0.30,
                "top_risk_contributors": ["SPY"], "rationale": "mock output", "evidence_ids": [],
            }
            text = json.dumps(obj)
            if not constrained and k % 7 == 6:
                text = "I cannot answer in JSON."
            n_out = 1 if max_tokens == 1 else min(max_tokens, 120 + (k % 5) * 10)
            finish = "stop"
            if max_tokens > 1 and not constrained and k % 11 == 10:
                finish = "length"
            recs.append({"text": text if max_tokens > 1 else "{", "finish_reason": finish,
                         "n_in": len(it["ids"]), "n_out": n_out, "engine_prompt_ids_match": True})
        return recs, time.time() - t0


def mock_tokenize(prompts):
    # Rough token estimate so dry runs exercise length bookkeeping.
    for p in prompts:
        p["ids"] = [0] * max(1, len(JOB["system_prompt"] + p["user"]) // 4)
        p["rendered_chars"] = len(p["user"])


def prepare_prompts(tok):
    for p in PROMPTS:
        text, ids = render_prompt(tok, p["user"])
        if len(ids) + CFG["max_new_tokens"] > SPEC["max_model_len"]:
            raise RuntimeError("prompt %s has %d tokens, which does not fit max_model_len %d with %d output tokens"
                               % (p["prompt_id"], len(ids), SPEC["max_model_len"], CFG["max_new_tokens"]))
        p["ids"] = ids
        p["rendered_chars"] = len(text)
    RESULT["rendered"] = {p["prompt_id"]: len(p["ids"]) for p in PROMPTS}
    RESULT["rendered_example"] = render_prompt(tok, "USER")[0][:300]


# ---------------------------------------------------------------- run plan

def batch_key(mode, idx):
    return "%s|%s|%d" % (SPEC["key"], mode, idx)


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield i // n, xs[i:i + n]


NEW_BATCHES = 0


def maybe_interrupt():
    global NEW_BATCHES
    NEW_BATCHES += 1
    stop = os.environ.get("TRIAL_STOP_AFTER_BATCHES")
    if stop and NEW_BATCHES >= int(stop):
        log("simulated interruption after", NEW_BATCHES, "batches")
        write_result()
        os._exit(75)


def save_batch(mode, idx, items, recs, wall, extra):
    st = load_state()
    by_id = {p["prompt_id"]: p for p in items}
    rows = []
    for r in recs:
        p = by_id[r["prompt_id"]]
        truncated = r.get("finish_reason") == "length"
        if extra.get("scored", True) and not truncated:
            sc = score_output(r["text"], b6=p["anchor"])
        elif truncated:
            # A truncated answer is counted separately, not as invalid JSON.
            sc = {"valid": None, "reasons": ["truncated"], "flags": [], "parsed": None}
        else:
            sc = {"valid": None, "reasons": [], "flags": [], "parsed": None}
        rows.append({
            "trial_version": VERSION, "engine": ENGINE, "model": SPEC["key"], "repo": SPEC["repo"],
            "revision": SPEC["revision"], "mode": mode, "batch": idx, "prompt_id": r["prompt_id"],
            "length_class": p["length_class"], "portfolio": p["portfolio"], "date": p["date"],
            "text": r["text"], "finish_reason": r.get("finish_reason"),
            "truncated": r.get("finish_reason") == "length",
            "n_in": r["n_in"], "n_out": r["n_out"], "local_n_in": len(p["ids"]),
            "engine_prompt_ids_match": r.get("engine_prompt_ids_match"),
            "batch_wall_s": wall, "batch_n": len(items),
            "peak_torch_gb": extra.get("peak_torch_gb"), "smi_used_gb": extra.get("smi_used_gb"),
            "valid": sc["valid"], "reasons": sc["reasons"], "flags": sc["flags"], "parsed": sc["parsed"],
            "realized": p["realized"], "repeat": r.get("repeat"),
        })
    append_raw(rows)
    st["done"][batch_key(mode, idx)] = {"engine": ENGINE, "wall_s": wall, "n": len(items)}
    save_state(st)
    n_valid = sum(1 for r in rows if r["valid"])
    log("%s batch %d: %d outputs, %d valid, %.1f s" % (mode, idx, len(rows), n_valid, wall))
    maybe_interrupt()


def run_batches(eng, mode, prompts, batch_size, max_tokens, constrained, scored=True):
    for idx, chunk in chunks(prompts, batch_size):
        if batch_key(mode, idx) in load_state()["done"]:
            log("skip saved", batch_key(mode, idx))
            continue
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        recs, wall = eng.generate(chunk, max_tokens, constrained)
        for p, r in zip(chunk, recs):
            r["prompt_id"] = p["prompt_id"]
        save_batch(mode, idx, chunk, recs, wall, {"scored": scored, "peak_torch_gb": gpu_peak_gb(), "smi_used_gb": gpu_used_gb_smi()})


def run_determinism(eng, prompt):
    mode = "determinism"
    if batch_key(mode, 0) in load_state()["done"]:
        return
    recs_all = []
    total = 0.0
    for rep in range(CFG["n_determinism"]):
        recs, wall = eng.generate([prompt], CFG["max_new_tokens"], False)
        recs[0]["prompt_id"] = prompt["prompt_id"]
        recs[0]["repeat"] = rep
        recs_all.append(recs[0])
        total += wall
    save_batch(mode, 0, [prompt], recs_all, total, {"scored": True})


def main():
    t_start = time.time()
    short = [p for p in PROMPTS if p["length_class"] == "short"]
    long_ = [p for p in PROMPTS if p["length_class"] == "long"]
    if ENGINE == "transformers":
        short = short[: CFG["fallback_short_prompts"]]
        long_ = long_[: CFG["fallback_long_prompts"]]
    bs = CFG["batch_size"] if ENGINE != "transformers" else CFG["fallback_batch_size"]
    set_phase("loading")
    try:
        t0 = time.time()
        eng = {"vllm": VLLMEngine, "transformers": TransformersEngine, "mock": MockEngine}[ENGINE]()
        RESULT["load_s"] = time.time() - t0
        RESULT["smi_used_gb_after_load"] = gpu_used_gb_smi()
        log("loaded in %.0f s" % RESULT["load_s"])
    except Exception as e:
        RESULT["status"] = "load_failed"
        RESULT["error_file"] = log_error("load", e)
        write_result()
        return 2

    try:
        if ENGINE == "mock":
            mock_tokenize(PROMPTS)
        else:
            prepare_prompts(eng.tok)
    except Exception as e:
        RESULT["status"] = "render_failed"
        RESULT["error_file"] = log_error("chat_template", e)
        write_result()
        return 3

    set_phase("generating")
    # Warmup is not timed and not saved.
    try:
        eng.generate(short[:2], 8, False)
        RESULT["modes"]["warmup"] = "ok"
    except Exception as e:
        RESULT["modes"]["warmup"] = "failed"
        log_error("warmup", e)
    plan = [
        ("prefill_short", short, bs, 1, False, False),
        ("free", short, bs, CFG["max_new_tokens"], False, True),
        ("constrained", short, bs, CFG["max_new_tokens"], True, True),
        ("prefill_long", long_, max(1, len(long_)), 1, False, False),
        ("free_long", long_, max(1, len(long_)), CFG["max_new_tokens"], False, True),
    ]
    for mode, prompts, bsz, max_tokens, constrained, scored in plan:
        if not prompts:
            continue
        if constrained and ENGINE == "transformers":
            RESULT["modes"][mode] = "skipped: fallback engine has no JSON constraint"
            continue
        if mode == "constrained" and os.environ.get("TRIAL_MOCK_FAIL_CONSTRAINED") == SPEC["key"]:
            RESULT["modes"][mode] = "failed"
            log_error(mode, RuntimeError("mock constrained failure"))
            continue
        try:
            run_batches(eng, mode, prompts, bsz, max_tokens, constrained, scored)
            RESULT["modes"][mode] = "ok"
        except StopTrial:
            raise
        except Exception as e:
            RESULT["modes"][mode] = "failed"
            log_error(mode, e)
    # Single-stream timing: prompts run one at a time, which matches sequential agent steps.
    try:
        singles = short[: CFG["single_prompts"]]
        if ENGINE == "transformers":
            singles = singles[: CFG["fallback_single_prompts"]]
        run_batches(eng, "single", singles, 1, CFG["max_new_tokens"], False, True)
        RESULT["modes"]["single"] = "ok"
    except Exception as e:
        RESULT["modes"]["single"] = "failed"
        log_error("single", e)
    try:
        run_determinism(eng, short[0])
        RESULT["modes"]["determinism"] = "ok"
    except Exception as e:
        RESULT["modes"]["determinism"] = "failed"
        log_error("determinism", e)
    RESULT["status"] = "finished"
    set_phase("done")
    RESULT["worker_s"] = time.time() - t_start
    write_result()
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except SystemExit:
        raise
    except BaseException as e:
        RESULT["status"] = "crashed"
        try:
            RESULT["error_file"] = log_error("worker", e)
        except Exception:
            pass
        write_result()
        code = 1
    sys.stdout.flush()
    os._exit(code)
