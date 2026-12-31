"""Measure real input token counts per system (S1-S4) and portfolio (P1-P8)
using the actual prompt builders on development-window dates and all 4 pinned
tokenizers, then recompute GPU hours from the measured token counts.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from src.agents.prompts import (
    build_s1_prompt,
    build_s2_prompt,
    build_s3_role_prompt,
    build_s4_prompt,
)
from src.data.pit_access import PITDataset
from src.stats.trial_analysis import ModelRates, project_design

ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = ROOT / "results" / "stats" / "prompt_token_counts.json"

TOKENIZER_SPECS = {
    "qwen3_8b": (str(ROOT / "colab" / "evidence" / "tokenizers" / "qwen3_8b"), None, {"enable_thinking": False}),
    "granite_3.3_8b": (str(ROOT / "colab" / "evidence" / "tokenizers" / "granite"), None, {"thinking": False}),
    "phi4_mini": ("microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083", {}),
    "mistral_7b": (str(ROOT / "colab" / "evidence" / "tokenizers" / "mistral"), None, {}),
}

DUMMY_B6 = {
    "var_1d_95": 0.0152, "var_1d_99": 0.0241, "var_1d_975": 0.0196,
    "var_10d_95": 0.0481, "var_10d_99": 0.0752, "var_10d_975": 0.0616,
    "es_1d_975": 0.0260, "es_10d_975": 0.0815, "vol_10d": 0.0310, "p_drawdown_10d": 0.21,
}
DUMMY_DRAFT = json.dumps({
    **DUMMY_B6,
    "top_risk_contributors": ["SPY", "BTC-USD"],
    "rationale": "Recent 20d volatility rose to 0.19 with elevated VIX; tail risk remains consistent with B6 anchor.",
    "evidence_ids": ["MKT-20210611"],
})
DUMMY_CRITIC = "No unit or monotonicity issues. Check whether 10d ES adequately reflects recent drawdown depth."
DUMMY_TOOL_TRANSCRIPT = [
    {"role": "assistant", "content": '{"tool": "run_baseline", "arguments": {"baseline_id": "B5", "portfolio_id": "P1"}}'},
    {"role": "user", "content": "Tool result (run_baseline): " + json.dumps(DUMMY_B6)},
    {"role": "assistant", "content": '{"tool": "get_drawdowns", "arguments": {"portfolio_id": "P1", "lookback_days": 250}}'},
    {"role": "user", "content": 'Tool result (get_drawdowns): [{"depth": 0.061, "length_days": 14, "end_rel_day": -5}]'},
    {"role": "assistant", "content": '{"tool": "search_documents", "arguments": {"query": "volatility rate", "max_results": 3}}'},
    {"role": "user", "content": 'Tool result (search_documents): [{"evidence_id": "MKT-20210611", "timestamp": "2021-06-11", "title": "Weekly Brief"}]'},
]


def count_msgs(tok, ckw: dict, msgs: list[dict]) -> int:
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **ckw)
    return len(tok.encode(text, add_special_tokens=False))


def main() -> None:
    ds = PITDataset()
    dev_dates = ds.portfolio_returns.index[
        (ds.portfolio_returns.index >= "2020-01-02") & (ds.portfolio_returns.index <= "2022-05-31")
    ]
    idx = np.linspace(0, len(dev_dates) - 1, 6, dtype=int)
    sample_dates = [dev_dates[i] for i in idx]
    pids = ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8")

    tokenizers = {}
    for name, (path, rev, ckw) in TOKENIZER_SPECS.items():
        kw = {"revision": rev} if rev else {}
        tokenizers[name] = (AutoTokenizer.from_pretrained(path, **kw), ckw)

    out = {"dev_dates": [d.strftime("%Y-%m-%d") for d in sample_dates], "encodings": {}}

    for enc in ("bps", "pct2"):
        enc_res = {}
        for tname, (tok, ckw) in tokenizers.items():
            by_sys_port = {s: {p: [] for p in pids} for s in ("S1", "S2_r0", "S2_r3", "S3_mean", "S3_max", "S4_r0", "S4_r3")}
            for dt in sample_dates:
                view = ds.view(dt)
                for pid in pids:
                    p1 = build_s1_prompt(view, pid, encoding=enc)
                    by_sys_port["S1"][pid].append(count_msgs(tok, ckw, [{"role": "system", "content": p1.system}, {"role": "user", "content": p1.user}]))

                    p2 = build_s2_prompt(view, pid, encoding=enc)
                    m2_0 = [{"role": "system", "content": p2.system}, {"role": "user", "content": p2.user}]
                    by_sys_port["S2_r0"][pid].append(count_msgs(tok, ckw, m2_0))
                    by_sys_port["S2_r3"][pid].append(count_msgs(tok, ckw, m2_0 + DUMMY_TOOL_TRANSCRIPT))

                    s3_counts = []
                    for role in ("analyst", "critic", "revision", "aggregator"):
                        p3 = build_s3_role_prompt(
                            role, view, pid,
                            baseline_outputs={"B1": DUMMY_B6, "B5": DUMMY_B6},
                            analyst_draft=DUMMY_DRAFT,
                            critic_comments=DUMMY_CRITIC,
                            encoding=enc,
                        )
                        s3_counts.append(count_msgs(tok, ckw, [{"role": "system", "content": p3.system}, {"role": "user", "content": p3.user}]))
                    by_sys_port["S3_mean"][pid].append(float(np.mean(s3_counts)))
                    by_sys_port["S3_max"][pid].append(int(max(s3_counts)))

                    p4 = build_s4_prompt(view, pid, DUMMY_B6, encoding=enc)
                    m4_0 = [{"role": "system", "content": p4.system}, {"role": "user", "content": p4.user}]
                    by_sys_port["S4_r0"][pid].append(count_msgs(tok, ckw, m4_0))
                    by_sys_port["S4_r3"][pid].append(count_msgs(tok, ckw, m4_0 + DUMMY_TOOL_TRANSCRIPT))

            summary = {}
            for s, pmap in by_sys_port.items():
                all_vals = [v for vals in pmap.values() for v in vals]
                summary[s] = {
                    "mean": round(float(np.mean(all_vals)), 1),
                    "max": int(max(all_vals)),
                    "over_4000": int(sum(1 for v in all_vals if v > 4000)),
                    "by_portfolio": {p: round(float(np.mean(vals)), 1) for p, vals in pmap.items()},
                }
            enc_res[tname] = summary
        out["encodings"][enc] = enc_res

    # Recompute GPU hours on measured Qwen3-8B T4 rates (515.1 prefill, 68.5 decode)
    # Comparing raw 970h baseline (avg_in=3046, avg_out=403) vs new compact bps layout
    q = out["encodings"]["bps"]["qwen3_8b"]
    # Call-weighted average input tokens across S1 (1 call), S2 (4 calls), S3 (4 calls), S4 (4 calls)
    avg_in_bps = (1 * q["S1"]["mean"] + 4 * 0.5 * (q["S2_r0"]["mean"] + q["S2_r3"]["mean"])
                  + 4 * q["S3_mean"]["mean"] + 4 * 0.5 * (q["S4_r0"]["mean"] + q["S4_r3"]["mean"])) / 13.0
    # Compute GPU hours for Full (257,571 calls), D=160 (106,392), D=100 (84,864), Large (91,354), Medium (31,040)
    def t4_hours(calls: int, avg_in: float, avg_out: float, prefill_tps: float = 515.1, decode_tps: float = 68.5, overhead: float = 1.15) -> float:
        sec_per_call = avg_in / prefill_tps + avg_out / decode_tps
        return round(calls * sec_per_call * overhead / 3600.0, 1)

    gpu_recomp = {}
    for label, calls in [
        ("Full_257571", 257571),
        ("D160_106392", 106392),
        ("D100_84864", 84864),
        ("Large_budgeted_91354", 91354),
        ("Medium_31040", 31040),
    ]:
        gpu_recomp[label] = {
            "calls": calls,
            "plan_raw_3046in_403out_h": t4_hours(calls, 3046, 403),
            "compact_bps_403out_h": t4_hours(calls, avg_in_bps, 403),
            "compact_bps_240out_h": t4_hours(calls, avg_in_bps, 240),
            "compact_bps_240out_prefill45pct_cache_h": t4_hours(calls, avg_in_bps * 0.55, 240),
        }
    out["gpu_hour_recomputation_qwen3_t4_estimate"] = {
        "call_weighted_avg_in_bps_qwen3": round(avg_in_bps, 1),
        "assumptions": "Qwen3-8B measured T4 515.1 tok/s prefill, 68.5 tok/s decode, 1.15x overhead; ESTIMATE only",
        "designs": gpu_recomp,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    print(f"=== BPS ENCODING (mean / max / >4000) ===")
    for tname in TOKENIZER_SPECS:
        s = out["encodings"]["bps"][tname]
        print(tname, {k: f"{v['mean']}/{v['max']}(>{4000}:{v['over_4000']})" for k, v in s.items()})
    print(f"=== PCT2 FALLBACK (Qwen3 mean / max / >4000) ===")
    s = out["encodings"]["pct2"]["qwen3_8b"]
    print({k: f"{v['mean']}/{v['max']}(>{4000}:{v['over_4000']})" for k, v in s.items()})
    print("=== GPU HOURS RECOMPUTATION (Qwen3 T4 ESTIMATE) ===")
    print(json.dumps(out["gpu_hour_recomputation_qwen3_t4_estimate"], indent=2))


if __name__ == "__main__":
    main()
