"""Generate MOCK LLM outputs mapped onto DEV-window dates for end-to-end pipeline testing.

No LLM is called. Weights are synthetic. Dev calendar mapping:
  mock "post" window = dev second half, mock "pre" window = dev first half.
Usage: python -m src.scoring.mock_outputs_v2 --out-dir /scratch/mock_inputs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.combiners_b8_b9 import CANDIDATES, DEV_END, DEV_START, build_weekly_decision_dates

MODELS = ["qwen3-8b", "granite-3.3-8b", "phi-4-mini"]
PORTS = [f"P{i}" for i in range(1, 9)]
E2P = ["P2", "P4", "P5", "P6"]


def spaced(xs, n):
    if len(xs) <= n:
        return list(xs)
    idx = np.linspace(0, len(xs) - 1, n).round().astype(int)
    return [xs[i] for i in sorted(set(idx))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    bl = pd.read_parquet("results/forecasts/baselines_v2.parquet", columns=["forecast_date"])
    dates = sorted(d for d in bl["forecast_date"].astype(str).unique() if DEV_START <= d <= DEV_END)
    decs = build_weekly_decision_dates(dates)
    mid = dates[len(dates) // 2]
    pre_decs = [d for d in decs if d < mid]
    post_decs = [d for d in decs if d >= mid]
    rng = np.random.default_rng(a.seed)

    def weights(conc=1.5):
        w = rng.dirichlet(np.ones(9) * conc)
        return {c: float(x) for c, x in zip(CANDIDATES, w)}

    def rec(exp, model, system, cond, pid, d, **kw):
        w = kw.pop("weights", None) or weights()
        raw_sum = kw.pop("raw_sum", 1.0)
        status = kw.pop("status", "valid")
        r = {"experiment": exp, "model_key": model, "system": system, "condition": cond, "portfolio": pid,
             "decision_date": d, "weights": w, "raw_sum": raw_sum, "status": status, "platform": "mock",
             "gpu_name": "none", "latency_s": float(rng.uniform(2, 6)), "action": None,
             "rationale": f"B4b QL130 is low and B5 Exc60 is 1/60; VaR95 about {rng.uniform(40, 90):.1f} bps on {d}.",
             "critique": None, "call_id": f"{exp}|{model}|{system}|{cond}|{pid}|{d}"}
        r.update(kw)
        return r

    e1 = []
    for m in MODELS:
        for p in PORTS:
            for i, d in enumerate(decs):
                w1 = weights()
                rs = 1.0
                st = "valid"
                u = rng.random()
                if u < 0.05:
                    rs, st = 0.6, "valid_normalized"
                elif u < 0.07:
                    st = "imputed"
                    w1 = {c: 1 / 9 for c in CANDIDATES}
                e1.append(rec("E1", m, "M1", "mock_post_named", p, d, weights=w1, raw_sum=rs, status=st))
                if rng.random() < 0.4:
                    w2 = w1 if rng.random() < 0.25 else weights()
                    act = "revise"
                else:
                    w2, act = w1, "keep"
                e1.append(rec("E1", m, "M2", "mock_post_named", p, d, weights=w2, action=act,
                              critique="M1 weights look reasonable; checked B6 comparison.", raw_sum=1.0))
    e2 = []
    pre_s, post_s = spaced(pre_decs, 26), spaced(post_decs, 26)
    for m in MODELS:
        for p in E2P:
            for cond, ds in (("pre_named", pre_s), ("pre_anon", pre_s), ("post_anon", post_s)):
                for d in ds:
                    for s in ("M1", "M2"):
                        e2.append(rec("E2", m, s, cond, p, d, action="keep" if s == "M2" else None))
        for cond, ds, sysn in (("probe_pre_mem", pre_s, "MEM_PROBE"), ("probe_post_mem", post_s, "MEM_PROBE"), ("probe_anon_id", post_s, "MEM_PROBE")):
            for d in ds:
                if cond == "probe_anon_id":
                    pj = {"guessed_year_month": d[:7] if rng.random() < 0.08 else "unknown", "guessed_assets": ["unknown"]}
                    sysn2 = "ID_PROBE"
                else:
                    pj = {"known": bool(rng.random() < 0.2), "event": "covid crash" if rng.random() < 0.2 else "unknown"}
                    if not pj["known"]:
                        pj["event"] = "unknown"
                    sysn2 = "MEM_PROBE"
                e2.append({"experiment": "E2", "model_key": m, "system": sysn2, "condition": cond, "portfolio": "P2",
                           "decision_date": d, "parsed_json": pj, "status": "valid"})
    e4 = []
    e4_ds = post_s[1::2][:12] if len(post_s) > 12 else post_s
    e4_ds = spaced(post_decs, 12)
    for m in MODELS:
        for p in ["P4", "P5", "P6"]:
            for d in e4_ds:
                for cond in ("R2", "R3", "PT1", "PT2", "PT3", "PT4"):
                    for s in ("M1", "M2"):
                        e4.append(rec("E4", m, s, cond, p, d, action="keep" if s == "M2" else None,
                                      critique="The summary contradicts the unchanged table." if cond == "PT4" and rng.random() < 0.5 else "ok"))
    e6 = []
    for m in MODELS:
        for p in E2P:
            for d in spaced(post_decs, 24):
                sel = str(rng.choice(CANDIDATES))
                e6.append(rec("E6", m, "TOP1", "top1", p, d, selected_model=sel,
                              weights={c: (1.0 if c == sel else 0.0) for c in CANDIDATES}))
    for p in E2P:
        for d in spaced(post_decs, 42):
            for s in ("M1", "M2"):
                e6.append(rec("E6", "qwen3-4b", s, "qwen3_4b", p, d, action="keep" if s == "M2" else None))

    meta = {"mock": True, "dev_dates": [dates[0], dates[-1]], "mock_pre_window": [pre_decs[0], pre_decs[-1]],
            "mock_post_window": [post_decs[0], dates[-1]], "split_date": mid,
            "counts": {"e1": len(e1), "e2": len(e2), "e4": len(e4), "e6": len(e6)}}
    for name, rows in (("e1", e1), ("e2", e2), ("e4", e4), ("e6", e6)):
        with (a.out_dir / f"mock_{name}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    (a.out_dir / "mock_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
