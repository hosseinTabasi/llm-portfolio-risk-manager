#!/usr/bin/env python3
"""Write corrected supplement copies of T3 and T9.

The locked scoring files in results/scoring/tables are read only and never modified.
- T3_main_accuracy_corrected.csv: pooled M1/M2 rows report the mean of the three individual
  LLMs' losses (as in main-paper Table 1); the averaged-forecast pooled values from the scoring
  file are kept in separate rows labeled as the descriptive 3-LLM ensemble.
- T9_robustness_corrected.csv: adds verdict_relabeled, naming each row's actual comparator and
  marking the verdict uncorrected, matching the appendix robustness table.
"""
from __future__ import annotations

import csv
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(ROOT / "paper"))
from generate_results import t9_verdict_label  # noqa: E402

SRC = ROOT / "results" / "scoring" / "tables"
OUT = ROOT / "supplement" / "tables"
MODELS = ["qwen3-8b", "granite-3.3-8b", "phi-4-mini"]


def read(p: Path):
    with p.open(encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def write(p: Path, fields, rows):
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    fields, rows = read(SRC / "T3_main_accuracy.csv")
    by = {r["method"]: r for r in rows}
    out_rows = []
    ens_rows = []
    for r in rows:
        if r["method"] in ("Pooled_M1", "Pooled_M2"):
            sysname = r["method"].split("_")[1]
            new = dict(r)
            for c in fields:
                if c in ("method", "diff_vs_b6_pct", "ci_low", "ci_high", "ql_1d_95_norm", "valid_only_diff_vs_b6_pct", "imputed_pct"):
                    continue
                vals = [by[f"{m}_{sysname}"][c] for m in MODELS]
                if any(v.strip() == "" for v in vals):
                    new[c] = ""
                else:
                    new[c] = f"{sum(Decimal(v) for v in vals) / 3:.4f}"
            new["method"] = f"{r['method']}_mean_of_individual_losses"
            out_rows.append(new)
            ens = dict(r)
            ens["method"] = f"{r['method']}_averaged_forecast_ensemble_descriptive"
            ens_rows.append(ens)
        else:
            out_rows.append(dict(r))
    # Place ensemble rows after the pooled rows block (at end) to avoid mixing definitions.
    out_rows.extend(ens_rows)
    write(OUT / "T3_main_accuracy_corrected.csv", fields, out_rows)

    fields9, rows9 = read(SRC / "T9_robustness.csv")
    fields9 = list(fields9) + ["verdict_relabeled"]
    for r in rows9:
        lab = t9_verdict_label(r["check"], r.get("verdict_uncorrected", ""))
        lab = lab.replace(r"\_\allowbreak{}", "_").replace(r"$\pm$", "+/-").replace(r"\%", "%")
        r["verdict_relabeled"] = "" if lab == "--" else lab
    write(OUT / "T9_robustness_corrected.csv", fields9, rows9)
    for r in out_rows:
        if r["method"].startswith("Pooled"):
            print(r["method"], r["ql_1d_95_bps"])
    for r in rows9:
        if r["verdict_uncorrected"] in ("superior_to_B6", "inferior_to_B6"):
            print(r["check"], "->", r["verdict_relabeled"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
