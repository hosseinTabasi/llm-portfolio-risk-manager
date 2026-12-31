"""Recompute full-study GPU-hour projections from trial_raw.jsonl using separate prefill and decode rates.

Design notes:
- Measures batched and single-prompt prefill throughput (tok/s) from prefill_short/prefill_long (1-token generation).
- Measures batched and single-prompt decode throughput (tok/s) from full-generation modes after subtracting prefill time.
- Applies per-system (in_tokens, out_tokens, expected_calls_per_cell) for full-spec S1-S4, 15% repair allowance,
  resumable checkpoint model loads, and 15% Colab disconnect/resume overhead.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class SystemTokenProfile:
    name: str
    calls_per_cell: float
    in_tokens: int
    out_tokens: int


# Full-spec S1-S4 token & call profiles (compact prompts <= 4,000 input tokens; no scope cuts)
FULL_SPEC_SYSTEMS: dict[str, SystemTokenProfile] = {
    "S1": SystemTokenProfile("S1", calls_per_cell=1.0, in_tokens=2400, out_tokens=320),
    "S2": SystemTokenProfile("S2", calls_per_cell=4.0, in_tokens=3000, out_tokens=380),
    "S3": SystemTokenProfile("S3", calls_per_cell=4.0, in_tokens=3200, out_tokens=450),
    "S4": SystemTokenProfile("S4", calls_per_cell=4.0, in_tokens=3100, out_tokens=400),
}


@dataclass(frozen=True)
class ModelRates:
    model: str
    prefill_tps_batched: float
    decode_tps_batched: float
    prefill_tps_single: float
    decode_tps_single: float
    load_s: float = 120.0


def extract_rates_from_trial_jsonl(jsonl_path: Path | str, load_s_by_model: dict[str, float] | None = None) -> dict[str, ModelRates]:
    """Parse trial_raw.jsonl and estimate separate prefill & decode tok/s per model."""
    rows = [json.loads(line) for line in Path(jsonl_path).read_text().splitlines() if line.strip()]
    by_model: dict[str, list[dict]] = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r)

    rates: dict[str, ModelRates] = {}
    for model, mrows in by_model.items():
        # Group by (mode, batch) because batch_wall_s is the total wall time for all rows in that batch
        batches: dict[tuple[str, int], list[dict]] = {}
        for r in mrows:
            batches.setdefault((r["mode"], int(r["batch"])), []).append(r)

        pf_in, pf_wall = 0.0, 0.0
        dec_out_b, dec_wall_b = 0.0, 0.0
        dec_out_s, dec_wall_s = 0.0, 0.0
        pf_in_s, pf_wall_s = 0.0, 0.0

        # 1. Prefill rate from prefill_short and prefill_long (max_tokens=1)
        for (mode, _), brows in batches.items():
            if mode in ("prefill_short", "prefill_long"):
                pf_in += sum(float(x["n_in"]) for x in brows)
                pf_wall += float(brows[0]["batch_wall_s"])
        prefill_tps_b = pf_in / max(pf_wall, 1e-6) if pf_in > 0 else 1500.0
        # Single-prompt prefill is slightly slower than batched; fallback 0.7x batched if not separately timed
        prefill_tps_s = prefill_tps_b * 0.7

        # 2. Decode rate from full generation modes (free, constrained, free_long) and single
        for (mode, _), brows in batches.items():
            tot_in = sum(float(x["n_in"]) for x in brows)
            tot_out = sum(float(x["n_out"]) for x in brows)
            wall = float(brows[0]["batch_wall_s"])
            if mode in ("free", "constrained", "free_long"):
                est_pf_s = tot_in / max(prefill_tps_b, 1e-6)
                dec_s = max(wall - est_pf_s, wall * 0.25, 1e-6)
                dec_out_b += tot_out
                dec_wall_b += dec_s
            elif mode == "single":
                est_pf_s = tot_in / max(prefill_tps_s, 1e-6)
                dec_s = max(wall - est_pf_s, wall * 0.25, 1e-6)
                dec_out_s += tot_out
                dec_wall_s += dec_s
                pf_in_s += tot_in
                pf_wall_s += min(est_pf_s, wall)

        decode_tps_b = dec_out_b / max(dec_wall_b, 1e-6) if dec_out_b > 0 else 120.0
        decode_tps_s = dec_out_s / max(dec_wall_s, 1e-6) if dec_out_s > 0 else decode_tps_b * 0.25
        rates[model] = ModelRates(
            model=model,
            prefill_tps_batched=round(prefill_tps_b, 2),
            decode_tps_batched=round(decode_tps_b, 2),
            prefill_tps_single=round(prefill_tps_s, 2),
            decode_tps_single=round(decode_tps_s, 2),
            load_s=(load_s_by_model or {}).get(model, 120.0),
        )
    return rates


def call_seconds(in_tokens: int, out_tokens: int, prefill_tps: float, decode_tps: float) -> float:
    return (in_tokens / max(prefill_tps, 1e-6)) + (out_tokens / max(decode_tps, 1e-6))


# Spec hard maxima per forecast cell, including one repair call (C.7).
MAX_CALLS = {"S1": 2.0, "S2": 7.0, "S3": 5.0, "S4": 7.0}
# E3: AB1, AB4, AB5, AB6 use S2; AB2 uses analyst + aggregator; AB3 drops the S3 revision.
# Sum: 21 expected and 35 maximum calls per cell across the six variants, as in C.7.
E12_ALT_DATES = 41  # every 10 trading days across ~405 post-cutoff trading days (new 10-day rebalancing schedule)

def full_study_experiment_table(
    M: int = 3,
    P_e1: int = 8,
    D_e1: int = 400,
    P_e2: int = 4,
    D_e2: int = 120,
    P_e3: int = 4,
    D_e3: int = 48,
    P_e4: int = 3,
    D_e4: int = 24,
    P_e8: int = 3,
    D_e8: int = 24,
    P_pilot: int = 3,
    D_pilot: int = 12,
    grounding_audits: int = 80,
    repair_rate: float = 0.15,
    overhead_factor: float = 1.15,
    session_hours: float = 3.0,
    rates: ModelRates | None = None,
    worst_case: bool = False,
) -> dict:
    """Compute full-spec calls and GPU hours per experiment.

    Expected: spec expected calls per cell plus a 15% repair allowance.
    Worst case: spec hard maximum calls per cell, which already include one repair.
    Prompt development is a hard cap of 200 calls in both cases.
    """
    r = rates or ModelRates("assumed_mid", prefill_tps_batched=2500.0, decode_tps_batched=180.0,
                            prefill_tps_single=1500.0, decode_tps_single=35.0, load_s=120.0)
    S = FULL_SPEC_SYSTEMS
    experiments = []

    class Acc:
        def __init__(self):
            self.calls = 0.0
            self.b = 0.0
            self.s = 0.0

        def add(self, calls, tin, tout):
            self.calls += calls
            self.b += calls * call_seconds(tin, tout, r.prefill_tps_batched, r.decode_tps_batched)
            self.s += calls * call_seconds(tin, tout, r.prefill_tps_single, r.decode_tps_single)

    def system(acc, sk, cells, expected=None, maximum=None):
        prof = S[sk]
        exp_n = prof.calls_per_cell if expected is None else expected
        max_n = MAX_CALLS[sk] if maximum is None else maximum
        n = cells * (max_n if worst_case else exp_n * (1.0 + repair_rate))
        acc.add(n, prof.in_tokens, prof.out_tokens)

    def finish(name, acc):
        experiments.append({
            "experiment": name,
            "expected_calls": int(round(acc.calls)),
            "batched_gpu_hours": round(acc.b / 3600.0 * overhead_factor, 2),
            "single_gpu_hours": round(acc.s / 3600.0 * overhead_factor, 2),
        })

    def add_exp(name, cells_by_sys, extra_calls=0.0, extra_in=1200, extra_out=200):
        acc = Acc()
        for sk, nc in cells_by_sys.items():
            system(acc, sk, nc)
        if extra_calls:
            acc.add(extra_calls if worst_case else extra_calls * (1.0 + repair_rate), extra_in, extra_out)
        finish(name, acc)

    all_sys = ("S1", "S2", "S3", "S4")
    acc = Acc()
    acc.add(200, 2600, 350)
    finish("Prompt_dev", acc)

    add_exp("Pilot", {k: M * P_pilot * D_pilot for k in all_sys})
    add_exp("E1_Main", {k: M * P_e1 * D_e1 for k in all_sys})
    # Memorization probes: two windows; identification probes: one per leakage date (C.7).
    # Probes are single calls in C.7; the worst case equals the expected probe count.
    acc = Acc()
    for k in all_sys:
        system(acc, k, M * P_e2 * D_e2 * 3)
    acc.add(M * D_e2 * 3, 800, 150)
    finish("E2_Leakage", acc)

    acc = Acc()
    system(acc, "S2", M * P_e3 * D_e3 * 4)
    system(acc, "S3", M * P_e3 * D_e3, expected=2.0, maximum=3.0)  # AB2
    system(acc, "S3", M * P_e3 * D_e3, expected=3.0, maximum=4.0)  # AB3
    finish("E3_Ablations_6", acc)

    add_exp("E4_Stability", {k: M * P_e4 * D_e4 * 6 for k in ("S1", "S2")})
    acc = Acc()
    acc.add(grounding_audits, 3500, 500)  # optional LLM judge, budgeted as an allowance
    finish("E6_Grounding_judge", acc)
    add_exp("E5_E7_E9_E10_E11", {})

    # Spec E8: four perturbations on S1 and S2. All four systems were planned in the previous draft;
    # retain S3 and S4 as well so that no planned coverage is removed.
    add_exp("E8_Stress", {k: M * P_e8 * D_e8 * 4 for k in all_sys})

    acc = Acc()
    # Variant 1: new forecasts every 10 trading days with 10-day rebalancing.
    for k in all_sys:
        system(acc, k, M * P_e2 * E12_ALT_DATES)
    # Variant 2: smaller model on the full leakage subset with S1 and S2;
    # retain the previously planned S3/S4 subset for the smaller model.
    for k in ("S1", "S2"):
        system(acc, k, P_e2 * D_e2)
    for k in ("S3", "S4"):
        system(acc, k, 4 * 48)
    # Variants 3-7 reuse saved forecasts. Retain previously planned prompt perturbations as an extra.
    system(acc, "S1", M * 2 * 24 * 2)
    finish("E12_Robustness", acc)

    total_calls = sum(e["expected_calls"] for e in experiments)
    raw_b_hrs = sum(e["batched_gpu_hours"] for e in experiments)
    raw_s_hrs = sum(e["single_gpu_hours"] for e in experiments)
    n_loads_b = max(M, int(math.ceil(raw_b_hrs / session_hours)))
    n_loads_s = max(M, int(math.ceil(raw_s_hrs / session_hours)))
    load_hrs_b = round(n_loads_b * r.load_s / 3600.0, 2)
    load_hrs_s = round(n_loads_s * r.load_s / 3600.0, 2)
    return {
        "rate_label": r.model,
        "scenario": "worst_case" if worst_case else "expected",
        "experiments": experiments,
        "total_expected_calls": total_calls,
        "batched_gpu_hours_incl_loads": round(raw_b_hrs + load_hrs_b, 1),
        "single_gpu_hours_incl_loads": round(raw_s_hrs + load_hrs_s, 1),
        "load_hours_batched": load_hrs_b,
        "assumptions": {
            "prefill_tps_batched": r.prefill_tps_batched,
            "decode_tps_batched": r.decode_tps_batched,
            "repair_rate": repair_rate,
            "overhead_factor": overhead_factor,
        },
    }


SCENARIOS = [
    ModelRates("Conservative_T4_assumed", 1200.0, 90.0, 800.0, 22.0, 180.0),
    ModelRates("Mid_T4_assumed", 2400.0, 180.0, 1500.0, 35.0, 120.0),
    ModelRates("Optimistic_T4_assumed", 4000.0, 300.0, 2200.0, 50.0, 90.0),
]



# ---------------------------------------------------------------------------
# Per-model comparison: (a) current draft design and (b) spec C.7 Large tier.
# ---------------------------------------------------------------------------
MAIN_MODELS = ("qwen3-8b", "granite-3.3-8b", "phi-4-mini")
EXTRA_MODEL = "qwen3-4b"
FOURTH_MODEL = "large_fourth_model"
ALIASES = {
    "Qwen/Qwen3-8B": "qwen3-8b", "Qwen/Qwen3-8B-AWQ": "qwen3-8b",
    "ibm-granite/granite-3.3-8b-instruct": "granite-3.3-8b",
    "microsoft/Phi-4-mini-instruct": "phi-4-mini",
    "Qwen/Qwen3-4B": "qwen3-4b", "Qwen/Qwen3-4B-AWQ": "qwen3-4b",
    "mistralai/Mistral-7B-Instruct-v0.3": "mistral-7b",
}


def design_workload(design: str, worst_case: bool = False, main_models=MAIN_MODELS,
                    grounding_audits: int | None = None, repair_rate: float = 0.15):
    """Return blocks of (experiment, model, calls, input tokens, output tokens)."""
    if design not in ("draft", "large"):
        raise ValueError(f"Unknown design: {design}")
    large = design == "large"
    blocks = []
    models = list(main_models)
    if large:
        models.append(FOURTH_MODEL)

    def put(exp, model, calls, tin, tout):
        blocks.append((exp, model, float(calls), tin, tout))

    def syscalls(exp, model, k, cells, e=None, mx=None):
        p = FULL_SPEC_SYSTEMS[k]
        e = p.calls_per_cell if e is None else e
        mx = MAX_CALLS[k] if mx is None else mx
        put(exp, model, cells * (mx if worst_case else e * (1 + repair_rate)), p.in_tokens, p.out_tokens)

    def all4(exp, model, cells):
        for k in ("S1", "S2", "S3", "S4"):
            syscalls(exp, model, k, cells)

    # C.7 Large sizes; the draft sizes are those in PROTOCOL.md Section 6.
    pilot, main, leak, leak_dates, e3, stab = (
        (3 * 8, 8 * 72, 4 * 36, 36, 4 * 36, 2 * 16) if large
        else (3 * 12, 8 * 400, 4 * 120, 120, 4 * 48, 3 * 24)
    )
    n_audit = grounding_audits if grounding_audits is not None else (120 if large else 80)
    for m in models:
        put("Prompt_dev", m, 200 / len(models), 2600, 350)
        all4("Pilot", m, pilot)
        all4("E1_Main", m, main)
        all4("E2_Leakage", m, leak * 3)
        put("E2_Leakage", m, leak_dates * 3, 800, 150)
        syscalls("E3_Ablations_6", m, "S2", e3 * 4)
        syscalls("E3_Ablations_6", m, "S3", e3, e=2.0, mx=3.0)
        syscalls("E3_Ablations_6", m, "S3", e3, e=3.0, mx=4.0)
        for k in ("S1", "S2"):
            syscalls("E4_Stability", m, k, stab * 6)
        for k in (("S1", "S2") if large else ("S1", "S2", "S3", "S4")):
            syscalls("E8_Stress", m, k, stab * 4)
        if large:
            all4("E12_Robustness", m, leak / 2)
        else:
            all4("E12_Robustness", m, 4 * E12_ALT_DATES)
            syscalls("E12_Robustness", m, "S1", 2 * 24 * 2)

    put("E6_Grounding_judge", models[0], n_audit, 3500, 500)
    # C.7 note 3: Large extra-model run = 576 cells (all leakage cells) x 5 or x 9.
    extra_cells = leak * len(models) if large else leak
    for k in ("S1", "S2"):
        syscalls("E12_Robustness", EXTRA_MODEL, k, extra_cells)
    if not large:
        for k in ("S3", "S4"):
            syscalls("E12_Robustness", EXTRA_MODEL, k, 4 * 48)
    return blocks


def _positive(value, what, allow_zero=False):
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number, got {value!r}") from None
    if not math.isfinite(v) or v < 0 or (v == 0 and not allow_zero):
        raise ValueError(f"{what} must be {'non-negative' if allow_zero else 'positive'}, got {value!r}")
    return v


def load_rate_file(path):
    """Read a JSON object keyed by model, each with the ModelRates fields."""
    obj = json.loads(Path(path).read_text())
    out = {}
    for name, d in obj.items():
        key = ALIASES.get(name, name)
        pf = _positive(d.get("prefill_tps_batched"), f"{key}.prefill_tps_batched")
        de = _positive(d.get("decode_tps_batched"), f"{key}.decode_tps_batched")
        lo = _positive(d.get("load_s"), f"{key}.load_s", allow_zero=True)
        out[key] = ModelRates(
            key, pf, de,
            _positive(d.get("prefill_tps_single", 0.7 * pf), f"{key}.prefill_tps_single"),
            _positive(d.get("decode_tps_single", 0.25 * de), f"{key}.decode_tps_single"),
            lo,
        )
    return out


def load_trial(path, state_path=None):
    """Read per-model rates from trial_raw.jsonl and load times from trial_state.json."""
    path = Path(path)
    sp = Path(state_path) if state_path else path.with_name("trial_state.json")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No rows in {path}")
    loads = json.loads(sp.read_text()).get("loads", {}) if sp.exists() else {}
    notes = []
    by_model = {}
    for r in rows:
        key = ALIASES.get(r["model"], r["model"])
        by_model.setdefault(key, []).append(dict(r, model=key))

    selected = []
    load_values = {}
    for key, mrows in by_model.items():
        info = loads.get(key) or {}
        engines = list(dict.fromkeys(r.get("engine") for r in mrows))
        chosen = info.get("engine") if info.get("engine") in engines else engines[-1]
        if len(engines) > 1:
            notes.append(f"{key}: mixed trial engines {engines}; using {chosen}.")
        selected.extend(r for r in mrows if r.get("engine") == chosen)
        if info.get("load_s") is not None:
            load_values[key] = _positive(info["load_s"], f"{key}.load_s", allow_zero=True)

    import tempfile
    out = {}
    # Extract each model separately so that missing measurements never become default rates.
    for key in by_model:
        mrows = [r for r in selected if r["model"] == key]
        modes = {r["mode"] for r in mrows}
        missing = []
        if not modes & {"prefill_short", "prefill_long"}:
            missing.append("batched prefill")
        if not modes & {"free", "constrained", "free_long"}:
            missing.append("batched decode")
        if missing:
            notes.append(f"{key}: missing " + " and ".join(missing) + "; this model has no measured rates.")
            continue
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "rows.jsonl"
            tmp.write_text("".join(json.dumps(r) + "\n" for r in mrows))
            rate = extract_rates_from_trial_jsonl(tmp, load_values)[key]
        out[key] = rate
    return out, set(load_values), notes


def resolve_models(measured, load_known, base, main_models, allow_missing=False):
    rates = {}
    sources = {}
    missing = []
    for key in list(main_models) + [EXTRA_MODEL]:
        if key in measured:
            r = measured[key]
            if key in load_known:
                sources[key] = "measured"
            else:
                r = replace(r, load_s=base.load_s)
                sources[key] = "measured throughput; ASSUMED load time"
                missing.append(f"{key} load time")
            rates[key] = r
        else:
            rates[key] = replace(base, model=key)
            sources[key] = "ASSUMED"
            missing.append(key)
    main = [rates[k] for k in main_models]
    hm = lambda f: len(main) / sum(1.0 / getattr(r, f) for r in main)
    rates[FOURTH_MODEL] = ModelRates(
        FOURTH_MODEL, hm("prefill_tps_batched"), hm("decode_tps_batched"),
        hm("prefill_tps_single"), hm("decode_tps_single"),
        sum(r.load_s for r in main) / len(main),
    )
    sources[FOURTH_MODEL] = "ASSUMED equal to the average of the three main models (fourth Large-tier model not specified)"
    return rates, sources, missing


def project_design(design, rates, worst_case=False, main_models=MAIN_MODELS,
                   gpu_hours_per_day=(2.0, 3.0, 4.0), grounding_audits=None,
                   repair_rate=0.15, overhead=1.15, prefill_saving=0.0):
    exps = {}
    per = {}
    for exp, m, calls, tin, tout in design_workload(design, worst_case, main_models, grounding_audits, repair_rate):
        r = rates[m]
        b = calls * ((1 - prefill_saving) * tin / r.prefill_tps_batched + tout / r.decode_tps_batched) / 3600 * overhead
        s = calls * ((1 - prefill_saving) * tin / r.prefill_tps_single + tout / r.decode_tps_single) / 3600 * overhead
        for bucket, key in ((exps, exp), (per, m)):
            d = bucket.setdefault(key, {"calls": 0.0, "batched_gpu_hours": 0.0, "single_gpu_hours": 0.0})
            d["calls"] += calls
            d["batched_gpu_hours"] += b
            d["single_gpu_hours"] += s

    calendar = {}
    for g in gpu_hours_per_day:
        g = _positive(g, "GPU hours per day")
        loads_b = time_b = loads_s = time_s = 0.0
        for m, d in per.items():
            # One model at a time: one model load per session/day segment.
            lb = max(1, math.ceil(d["batched_gpu_hours"] / g - 1e-9))
            ls = max(1, math.ceil(d["single_gpu_hours"] / g - 1e-9))
            loads_b += lb
            loads_s += ls
            time_b += lb * rates[m].load_s / 3600
            time_s += ls * rates[m].load_s / 3600
        hb = sum(d["batched_gpu_hours"] for d in per.values()) + time_b
        hs = sum(d["single_gpu_hours"] for d in per.values()) + time_s
        calendar[f"{g:g}"] = {
            "model_loads": int(loads_b),
            "load_hours": round(time_b, 2),
            "batched_gpu_hours": round(hb, 1),
            "calendar_days": int(math.ceil(hb / g - 1e-9)),
            "single_gpu_hours": round(hs, 1),
            "single_calendar_days": int(math.ceil(hs / g - 1e-9)),
        }

    def rounded(d):
        return {k: {a: (int(round(v)) if a == "calls" else round(v, 2)) for a, v in vals.items()}
                for k, vals in d.items()}
    return {
        "total_calls": int(round(sum(d["calls"] for d in per.values()))),
        "generation_gpu_hours": round(sum(d["batched_gpu_hours"] for d in per.values()), 2),
        "experiments": rounded(exps),
        "models": rounded(per),
        "calendar_assumed_gpu_hours_per_day": calendar,
    }


def render_comparison(comp):
    lines = [
        f"**Compute status: {comp['status']}.** Headline estimates credit no prefix-caching saving.",
        "",
        "| Model | Source | Batched prefill tok/s | Batched decode tok/s | Load seconds |",
        "|---|---|---:|---:|---:|",
    ]
    for k, r in comp["rates"].items():
        lines.append(f"| {k} | {comp['sources'][k]} | {r['prefill_tps_batched']:,.1f} | {r['decode_tps_batched']:,.1f} | {r['load_s']:,.1f} |")
    for n in comp["notes"]:
        lines += ["", f"- Note: {n}"]
    a, b = comp["draft"], comp["large"]
    lines += [
        "",
        "| Experiment | (a) Draft expected calls | (a) Draft worst-case calls | (b) Spec Large expected calls | (b) Spec Large worst-case calls |",
        "|---|---:|---:|---:|---:|",
    ]
    for e in a["expected"]["experiments"]:
        vals = [d[c]["experiments"][e]["calls"] for d in (a, b) for c in ("expected", "worst_case")]
        lines.append(f"| {e} | " + " | ".join(f"{v:,}" for v in vals) + " |")
    lines.append("| **Total** | " + " | ".join(
        f"**{d[c]['total_calls']:,}**" for d in (a, b) for c in ("expected", "worst_case")) + " |")

    days = list(a["expected"]["calendar_assumed_gpu_hours_per_day"])
    lines += [
        "",
        "Calendar time assumes one free Colab account with **2, 3, or 4 GPU hours per day** (an assumption, unless overridden on the command line). "
        "GPU hours include one model load per session, 15% interruption overhead, and the expected repair allowance of "
        f"{comp['repair_rate']:.0%}. Spec Large follows C.7, including its **four** main models.",
        "",
        "| Design | Case | Calls | Batched GPU hours (" + " / ".join(days) + " h/day) | Calendar days at assumed "
        + " / ".join(days) + " GPU h/day |",
        "|---|---|---:|---:|---:|",
    ]
    for d, name in ((a, "(a) Current draft"), (b, "(b) Spec Large")):
        for c, label in (("expected", "Expected"), ("worst_case", "Worst case")):
            x = d[c]
            cal = x["calendar_assumed_gpu_hours_per_day"]
            lines.append(
                f"| {name} | {label} | {x['total_calls']:,} | "
                + " / ".join(f"{cal[g]['batched_gpu_hours']:,.1f}" for g in days) + " | "
                + " / ".join(f"{cal[g]['calendar_days']:,}" for g in days) + " |")
    lines += [
        "",
        "**Separate sensitivity only — not included in the headline:** hypothetical prefix-caching reductions of 40% and 60% in **prefill** time.",
        "",
        "| Design | Prefill saving assumed | Expected GPU hours | Worst-case GPU hours |",
        "|---|---:|---:|---:|",
    ]
    ref = "3" if "3" in days else days[0]
    for design, name in (("draft", "(a) Current draft"), ("large", "(b) Spec Large")):
        for saving, cases in comp["prefix_caching_sensitivity"].items():
            lines.append(
                f"| {name} | {float(saving):.0%} | "
                f"{cases[design]['expected'][ref]:,.1f} | {cases[design]['worst_case'][ref]:,.1f} |")
    lines.append("")
    lines.append(f"Sensitivity GPU hours use one session per day at an assumed {ref} GPU hours/day.")
    return "\n".join(lines) + "\n"


def compare(rates, sources, notes=None, status="ASSUMED", main_models=MAIN_MODELS,
            gpu_hours_per_day=(2.0, 3.0, 4.0), e6_audits=80, repair_rate=0.15):
    comp = {
        "status": status,
        "repair_rate": repair_rate,
        "rates": {k: asdict(v) for k, v in rates.items()},
        "sources": sources,
        "notes": notes or [],
    }
    sens = {}
    for design in ("draft", "large"):
        audit = 120 if design == "large" else e6_audits
        comp[design] = {}
        for worst in (False, True):
            c = "worst_case" if worst else "expected"
            kw = dict(main_models=main_models, gpu_hours_per_day=gpu_hours_per_day,
                      grounding_audits=audit, repair_rate=repair_rate)
            comp[design][c] = project_design(design, rates, worst_case=worst, **kw)
            for saving in (0.40, 0.60):
                x = project_design(design, rates, worst_case=worst, prefill_saving=saving, **kw)
                sens.setdefault(f"{saving:.2f}", {}).setdefault(design, {})[c] = {
                    g: v["batched_gpu_hours"] for g, v in x["calendar_assumed_gpu_hours_per_day"].items()}
    comp["prefix_caching_sensitivity"] = sens
    return comp


def cli(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Compare draft and spec Large compute using per-model rates.")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--trial", help="Returned trial_raw.jsonl; otherwise use labeled assumptions.")
    src.add_argument("--rates", help="JSON file of per-model measured rates and load times.")
    ap.add_argument("--state", help="trial_state.json containing load times (default: next to --trial).")
    ap.add_argument("--output", help="Write comparison JSON here.")
    ap.add_argument("--markdown", help="Write the side-by-side Markdown tables here.")
    ap.add_argument("--gpu-hours-per-day", type=float, nargs="+", default=[2.0, 3.0, 4.0],
                    help="Assumed daily GPU hours for one free Colab account.")
    ap.add_argument("--third-model", choices=["phi-4-mini", "mistral-7b"], default="phi-4-mini")
    ap.add_argument("--e6-audits", type=int, choices=[80, 120], default=80)
    ap.add_argument("--allow-missing", action="store_true",
                    help="Fill missing measurements with clearly labeled mid assumptions.")
    args = ap.parse_args(argv)
    for dest in (args.output, args.markdown):
        if dest:
            resolved = Path(dest).resolve()
            protected = [Path(__file__).resolve().parents[2] / "colab"]
            if any(resolved == p or p in resolved.parents for p in protected):
                ap.error(f"Refusing to write to protected directory: {dest}")

    main = ("qwen3-8b", "granite-3.3-8b", args.third_model)
    base = SCENARIOS[1]
    results = {}
    try:
        if args.trial or args.rates:
            if args.trial:
                measured, known, notes = load_trial(args.trial, args.state)
            else:
                measured, notes = load_rate_file(args.rates), []
                known = set(measured)
            rates, sources, missing = resolve_models(measured, known, base, main, args.allow_missing)
            if missing and not args.allow_missing:
                raise ValueError("Missing measurements: " + ", ".join(missing)
                                 + ". Finish the trial or pass --allow-missing to use labeled assumptions.")
            status = ("MIXED: measured and ASSUMED" if missing else
                      "MEASURED throughput and load times; fourth Large-tier model ASSUMED")
            results["trial" if args.trial else "rates"] = compare(
                rates, sources, notes, status, main, args.gpu_hours_per_day, args.e6_audits)
        else:
            if args.state:
                raise ValueError("--state requires --trial")
            for sc in SCENARIOS:
                rates, sources, _ = resolve_models({}, set(), sc, main)
                results[sc.model] = compare(rates, sources, [], "ASSUMED (" + sc.model + ")",
                                            main, args.gpu_hours_per_day, args.e6_audits)
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as e:
        ap.error(str(e))

    md = "\n".join(render_comparison(c) for c in results.values())
    data = json.dumps(results, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(data)
    if args.markdown:
        Path(args.markdown).write_text(md)
    if not args.output and not args.markdown:
        print(md)
    return results


if __name__ == "__main__":
    cli()
