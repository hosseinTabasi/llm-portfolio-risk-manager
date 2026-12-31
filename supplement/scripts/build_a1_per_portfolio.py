#!/usr/bin/env python3
"""Derive per-portfolio accuracy breakdown (Table A1) from saved E1 forecasts without rescoring.

Reads saved daily forecasts (results/scoring/forecasts_e1_daily.parquet),
saved baseline forecasts (results/forecasts/baselines_v2.parquet), realized targets
(data/processed/targets_full.parquet), and dev-window B6 normalization means
(configs/dev_b6_means_v2.json). Does not modify any scoring outputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # repository root


def pinball_95(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    u = y - q
    return np.where(u >= 0.0, 0.95 * u, -0.05 * u)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e1-forecasts", type=Path, default=ROOT / "results" / "scoring" / "forecasts_e1_daily.parquet")
    ap.add_argument("--baselines", type=Path, default=ROOT / "results" / "forecasts" / "baselines_v2.parquet")
    ap.add_argument("--targets", type=Path, default=ROOT / "data" / "processed" / "targets_full.parquet")
    ap.add_argument("--dev-means", type=Path, default=ROOT / "configs" / "dev_b6_means_v2.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "scoring" / "tables" / "A1_per_portfolio_derived.csv")
    args = ap.parse_args()

    e1 = pd.read_parquet(args.e1_forecasts)
    base = pd.read_parquet(args.baselines)
    tgt = pd.read_parquet(args.targets)
    if isinstance(tgt.index, pd.MultiIndex):
        tgt = tgt.reset_index()
    date_col = [c for c in tgt.columns if "date" in c.lower()][0]
    port_col = [c for c in tgt.columns if "port" in c.lower()][0]
    tgt = tgt.rename(columns={date_col: "forecast_date", port_col: "portfolio"})
    tgt["forecast_date"] = pd.to_datetime(tgt["forecast_date"]).dt.strftime("%Y-%m-%d")
    e1["forecast_date"] = pd.to_datetime(e1["forecast_date"]).dt.strftime("%Y-%m-%d")
    base["forecast_date"] = pd.to_datetime(base["forecast_date"]).dt.strftime("%Y-%m-%d")

    dev_means: dict[str, float] = json.loads(args.dev_means.read_text(encoding="utf-8"))

    e1_keys = e1[["forecast_date", "portfolio"]].drop_duplicates()
    b6 = base[base["model"] == "B6"].merge(e1_keys, on=["forecast_date", "portfolio"], how="inner")
    b6 = b6.merge(tgt[["forecast_date", "portfolio", "loss_1d"]], on=["forecast_date", "portfolio"], how="left")
    b6["ql95"] = pinball_95(b6["loss_1d"].to_numpy(), b6["var_1d_95"].to_numpy())
    b6["ql95_norm"] = b6["ql95"] / b6["portfolio"].map(dev_means)

    e1m = e1.merge(tgt[["forecast_date", "portfolio", "loss_1d"]], on=["forecast_date", "portfolio"], how="left")
    e1m["ql95"] = pinball_95(e1m["loss_1d"].to_numpy(), e1m["var_1d_95"].to_numpy())
    e1m["ql95_norm"] = e1m["ql95"] / e1m["portfolio"].map(dev_means)
    b6_map = b6.set_index(["forecast_date", "portfolio"])[["ql95", "ql95_norm"]].rename(columns={"ql95": "b6_ql95", "ql95_norm": "b6_ql95_norm"})
    e1m = e1m.join(b6_map, on=["forecast_date", "portfolio"])
    e1m["diff_vs_b6_pct"] = 100.0 * (e1m["ql95_norm"] - e1m["b6_ql95_norm"])
    e1m["is_valid"] = e1m["status"] != "imputed"

    for sys_name in ("M1", "M2"):
        sub = e1m[e1m["system"] == sys_name]
        per_model_bps = sub.groupby("model_key")["ql95"].mean() * 10000.0
        print(f"Pooled {sys_name} mean of individual model QL95 (bps): {per_model_bps.mean():.4f} | per model: {per_model_bps.round(4).to_dict()}")

    portfolios = sorted(e1m["portfolio"].unique())
    rows = []
    for p in portfolios:
        b6_p = b6[b6["portfolio"] == p]
        n_days = len(b6_p)
        b6_bps = b6_p["ql95"].mean() * 10000.0
        rec: dict[str, object] = {
            "portfolio": p,
            "n_days": int(n_days),
            "b6_ql95_bps": round(float(b6_bps), 4),
        }
        for sys_name in ("M1", "M2"):
            sub = e1m[(e1m["portfolio"] == p) & (e1m["system"] == sys_name)]
            m_bps = sub.groupby("model_key")["ql95"].mean().mean() * 10000.0
            m_diff = sub.groupby("model_key")["diff_vs_b6_pct"].mean().mean()
            sub_v = sub[sub["is_valid"]]
            v_diff = sub_v.groupby("model_key")["diff_vs_b6_pct"].mean().mean()
            n_imp = int((~sub["is_valid"]).sum())
            rec[f"{sys_name.lower()}_ql95_bps"] = round(float(m_bps), 4)
            rec[f"{sys_name.lower()}_diff_vs_b6_pct"] = round(float(m_diff), 4)
            rec[f"{sys_name.lower()}_valid_only_diff_vs_b6_pct"] = round(float(v_diff), 4)
            rec[f"{sys_name.lower()}_imputed_days"] = n_imp
            for mk, short in [("qwen3-8b", "qwen"), ("granite-3.3-8b", "granite"), ("phi-4-mini", "phi")]:
                sm = sub[sub["model_key"] == mk]
                rec[f"{short}_{sys_name.lower()}_diff_pct"] = round(float(sm["diff_vs_b6_pct"].mean()), 4)
        rows.append(rec)

    all_rec: dict[str, object] = {
        "portfolio": "All (P1-P8)",
        "n_days": int(len(b6)),
        "b6_ql95_bps": round(float(b6["ql95"].mean() * 10000.0), 4),
    }
    for sys_name in ("M1", "M2"):
        sub = e1m[e1m["system"] == sys_name]
        all_rec[f"{sys_name.lower()}_ql95_bps"] = round(float(sub.groupby("model_key")["ql95"].mean().mean() * 10000.0), 4)
        all_rec[f"{sys_name.lower()}_diff_vs_b6_pct"] = round(float(sub.groupby("model_key")["diff_vs_b6_pct"].mean().mean()), 4)
        sub_v = sub[sub["is_valid"]]
        all_rec[f"{sys_name.lower()}_valid_only_diff_vs_b6_pct"] = round(float(sub_v.groupby("model_key")["diff_vs_b6_pct"].mean().mean()), 4)
        all_rec[f"{sys_name.lower()}_imputed_days"] = int((~sub["is_valid"]).sum())
        for mk, short in [("qwen3-8b", "qwen"), ("granite-3.3-8b", "granite"), ("phi-4-mini", "phi")]:
            sm = sub[sub["model_key"] == mk]
            all_rec[f"{short}_{sys_name.lower()}_diff_pct"] = round(float(sm["diff_vs_b6_pct"].mean()), 4)
    rows.append(all_rec)

    out_df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(f"Wrote {args.out} ({len(out_df)} rows)")
    print(out_df[["portfolio", "n_days", "b6_ql95_bps", "m1_ql95_bps", "m1_diff_vs_b6_pct", "m2_ql95_bps", "m2_diff_vs_b6_pct", "m1_imputed_days"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
