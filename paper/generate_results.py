#!/usr/bin/env python3
"""Generate traceable LaTeX macros and manuscript tables from scoring CSV files."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent

FILES = {
    "T1": "T1_design_summary.csv",
    "T2": "T2_baseline_validation.csv",
    "T3": "T3_main_accuracy.csv",
    "T4": "T4_dm_iut_mcs.csv",
    "T5": "T5_leakage_did.csv",
    "T6": "T6_calibration_weights_grounding.csv",
    "T7": "T7_stability_stress.csv",
    "T8": "T8_regimes_economic.csv",
    "T9": "T9_robustness.csv",
    "F3": "F3_secondary_family.csv",
    "NF": "noise_floor_temp0_reorder.csv",
}
IDENT = {
    "T1": ["component"], "T2": ["model"], "T3": ["method"], "T4": ["family", "comparison"],
    "T5": ["model", "system"], "T6": ["method"], "T7": ["model", "system"],
    "T8": ["method", "overlay", "cost"], "T9": ["check"], "F3": ["test"], "NF": ["model", "system"],
}
FIGURES = [
    "F1_architecture", "F2_forest_vs_b6", "F3_leakage_bars",
    "F4_weight_evolution_and_reliability", "F5_stress_responses", "F6_regimes_and_overlays",
]
MODELS = ["qwen3-8b", "granite-3.3-8b", "phi-4-mini"]
TABLE_IDS = ["t1", "t2", "t3", "t4", "t5", "a1", "a2", "a3", "a4", "a5", "a6"]

ESC = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}",
}


def tex(s: str) -> str:
    out = "".join(ESC.get(c, c) for c in str(s))
    # Allow long identifiers to wrap in narrow columns.
    return out.replace(r"\_", r"\_\allowbreak{}")


OVERLAY_NAMES = {"vol_target": "volatility target", "var_limit": "VaR limit", "buy_hold": "buy and hold"}
SHORT = {
    "qwen3-8b": "Qwen3-8B", "granite-3.3-8b": "Granite-3.3-8B", "phi-4-mini": "Phi-4-mini",
    "qwen3-4b": "Qwen3-4B", "Pooled": "Pooled",
}


def label(s: str) -> str:
    special = {
        "P_SHUF_single_draw_rep0": "P_SHUF (single draw)",
        "P_DIR_single_draw_rep0": "P_DIR (single draw)",
        "Pooled_M2_vs_{M1,B8,B9}_IUT": "M2 vs. all three (IUT)",
    }
    if s in special:
        return tex(special[s])
    m = re.fullmatch(r"(P_SHUF|P_DIR)_MC(\d+)_mean", s)
    if m:
        return tex(f"{m.group(1)} (mean of {m.group(2)})")
    for k, v in SHORT.items():
        if s == k:
            return tex(v)
        if s.startswith(k + "_"):
            s = v + " " + s[len(k) + 1:]
            break
    if s.startswith("MCS_"):
        return label(s[4:])
    s = s.replace("_vs_", " vs. ")
    for k, v in SHORT.items():
        s = s.replace(k, v)
    return tex(s)


def number(s: str):
    try:
        d = Decimal(s)
    except (InvalidOperation, ValueError):
        return None
    return d if d.is_finite() else None


def missing(s: str) -> bool:
    return s.strip() == "" or s.strip().lower() in ("nan", "none", "null")


def fmt(col: str, raw: str) -> str:
    if missing(raw):
        return "--"
    if raw in ("True", "False"):
        return "Yes" if raw == "True" else "No"
    d = number(raw)
    if d is None:
        return tex(raw)
    if col in ("p", "p_value", "raw_p", "adj_p", "tost_p", "p_one_sided", "bh_fdr_q") or col.endswith("_p") or col.endswith("_p_boot"):
        if abs(d) < Decimal("0.001"):
            return r"\textless{}0.001"
        places = 3
    elif col == "cost":
        return tex(raw)
    elif col == "sharpe_diff_vs_b6" and abs(d) > 0 and abs(d) < Decimal("0.001"):
        out = f"{d.quantize(Decimal('0.0001'), rounding=ROUND_HALF_UP):.4f}"
        return r"\ensuremath{" + out + "}" if out.startswith("-") else out
    elif col.startswith("n_") or col in ("n", "n_rows", "fomc_n_cells", "noise_floor_n", "m2_revise_nochange_n"):
        places = 0
    elif col in ("ql_1d_95_norm", "bss_dd10d", "brier_dd10d", "ece_dd10d", "fz0_1d_975", "fz0_10d_975"):
        places = 3
    elif "pct" in col or col.startswith(("A_", "DiD_")) or col in ("ci_low", "ci_high", "regime_ci_low", "regime_ci_high"):
        places = 2
    else:
        places = 2 if abs(d) >= 10 else 3
    q = d.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    if q == 0:
        q = abs(q)
    out = f"{q:.{places}f}"
    return r"\ensuremath{" + out + "}" if out.startswith("-") else out


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Trace:
    def __init__(self, source: Path):
        self.root = source if (source / "tables").is_dir() else None
        self.tables_dir = source / "tables" if self.root else source
        self.data: dict[str, list[dict]] = {}
        self.inputs: dict[str, Path] = {}
        self.values: dict[str, dict] = {}
        for t, name in FILES.items():
            p = self.tables_dir / name
            if not p.is_file():
                raise ValueError(f"Missing scoring table: {p}")
            with p.open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                if not reader.fieldnames or any(c not in reader.fieldnames for c in IDENT[t]):
                    raise ValueError(f"{p}: missing identifying columns {IDENT[t]}")
            seen = set()
            self.inputs[name] = p
            data = []
            for i, row in enumerate(rows, start=2):
                ident = "/".join(row[c] for c in IDENT[t])
                if ident in seen:
                    raise ValueError(f"{p}: duplicate row identifier {ident}")
                seen.add(ident)
                if any(c in ident for c in "%#{}\\"):
                    # The IUT identifier contains braces; encode them consistently.
                    ident_safe = safe(ident)
                else:
                    ident_safe = ident
                data.append({"_id": ident_safe, **row})
                for c in reader.fieldnames:
                    v = row.get(c)
                    if v is None:
                        raise ValueError(f"{p}:{i}: incomplete CSV row")
                    if c in IDENT[t]:
                        continue
                    key = f"{t}|{ident_safe}|{c}"
                    self.values[key] = {
                        "file": name, "csv_line": i, "column": c, "raw": v, "latex": fmt(c, v),
                    }
            self.data[t] = data

    def find(self, t: str, **where: str):
        rows = [r for r in self.data[t] if all(r.get(k) == v for k, v in where.items())]
        if len(rows) > 1:
            raise ValueError(f"Ambiguous selection in {t}: {where}")
        return rows[0] if rows else None

    def req(self, t: str, **where: str):
        r = self.find(t, **where)
        if r is None:
            raise ValueError(f"Missing required row in {t}: {where}")
        return r

    def v(self, t: str, row, col: str) -> str:
        if row is None:
            return "--"
        key = f"{t}|{row['_id']}|{col}"
        if key not in self.values:
            raise ValueError(f"Missing column: {key}")
        return r"\Res{" + key + "}"

    def ci(self, t, row, mid, lo, hi):
        if row is None:
            return "--"
        if all(missing(row.get(c, "")) for c in (mid, lo, hi)):
            return "--"
        if missing(row.get(lo, "")) and missing(row.get(hi, "")):
            return self.v(t, row, mid)
        return f"{self.v(t, row, mid)} [{self.v(t, row, lo)}, {self.v(t, row, hi)}]"


def safe(s: str) -> str:
    return s.replace("{", "(").replace("}", ")").replace("%", "pct").replace("#", "").replace("\\", "")


def macros_header(mock: bool | None) -> list[str]:
    flag = "true" if mock else "false"
    return [
        "% Generated file. Do not edit.",
        r"\newif\ifPaperMock",
        r"\PaperMock" + flag,
        r"\makeatletter",
    ]


def render_common() -> list[str]:
    return [
        r"\makeatother",
        r"\newcommand{\Res}[1]{\ifcsname paperres@#1\endcsname\csname paperres@#1\endcsname\else\PackageError{paper-results}{Unknown result key: #1}{Use a key listed in generated/trace.json}\fi}",
    ]


def table(caption: str, lab: str, headers: list[str], rows: list[list[str]], spec: str | None = None,
          wide: bool = True, split: int = 32) -> str:
    if not rows:
        raise ValueError(f"No rows for table {lab}")
    mock = r"\ifPaperMock\textbf{[MOCK]} \fi{}"
    # Merge separate header markers into stacked headers.
    rendered_headers = []
    for h in headers:
        if "||" in h:
            parts = h.split("||")
            rendered_headers.append(r"\begin{tabular}[b]{@{}c@{}}" + r"\\".join(parts) + r"\end{tabular}")
        else:
            rendered_headers.append(h)
    if spec is None:
        spec = r"@{}>{\raggedright\arraybackslash}X" + "c" * (len(headers) - 1) + "@{}"
    out = []
    descriptive = lab == "tab:design"
    inner = "tabularx" if descriptive else "tabular*"
    if not descriptive:
        spec = r"@{\extracolsep{\fill}}l" + "c" * (len(headers) - 1) + "@{}"
    for j in range(0, len(rows), split):
        chunk = rows[j:j + split]
        idx = j // split
        env = "table*" if wide else "table"
        cap = caption + (" (continued)" if idx else "")
        labj = lab if not idx else f"{lab}-{idx + 1}"
        out += [
            rf"\begin{{{env}}}[t]", r"\centering", rf"\caption{{{mock}{cap}}}", rf"\label{{{labj}}}",
            r"\scriptsize", r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{0.96}",
            rf"\begin{{{inner}}}{{\linewidth}}{{{spec}}}", r"\toprule",
            " & ".join(rendered_headers) + r" \\", r"\midrule",
        ]
        for r in chunk:
            if len(r) != len(headers):
                raise ValueError(f"{lab}: row width {len(r)} != {len(headers)}")
            cells = list(r)
            if not descriptive:
                for col in range(len(cells)):
                    text_col = col == 0 or (col == 6 and lab == "tab:confirmatory") or (col == 4 and lab == "tab:robustness")
                    if not text_col:
                        continue
                    resolved = re.sub(r"\\Res\{([^{}]+)\}", lambda m: values_for_width.get(m.group(1), m.group(0)), cells[col])
                    plain = resolved.replace(r"\_\allowbreak{}", "_")
                    limit = 34 if wide else 18
                    if col != 0:
                        limit = 27
                    if len(plain) > limit:
                        width = ("0.25" if wide else "0.36") if col == 0 else "0.22"
                        if lab == "tab:overlays":
                            width = "0.30"
                        cells[col] = (
                            r"\begin{tabular}[c]{@{}>{\raggedright\arraybackslash}p{" + width + r"\linewidth}@{}}"
                            + cells[col] + r"\end{tabular}"
                        )
            out.append(" & ".join(cells) + r" \\")
        out += [r"\bottomrule", rf"\end{{{inner}}}", rf"\end{{{env}}}", ""]
    return "\n".join(out)


def lh(*hs: str) -> list[str]:
    return ["||".join(r"\textbf{" + p + "}" for p in h.split("||")) for h in hs]


values_for_width: dict[str, str] = {}



def t9_verdict_label(check: str, raw: str) -> str:
    """Relabel T9 verdicts with the row's actual comparator and mark as uncorrected (Condition 1)."""
    if missing(raw):
        return "--"
    if raw == "not_rejected":
        return "Not rejected"
    if raw == "exploratory_descriptive":
        return "Exploratory (descriptive)"
    # Determine actual comparator from check name
    comp = "B6"
    if "_vs_" in check:
        rhs = check.split("_vs_", 1)[1]
        comp_map = {
            "B4b": "B4b",
            "B5": "B5",
            "B6": "B6",
            "B6_7": "B6 (7-cand.)",
            "B8": "B8",
            "B9": "B9",
            "B9_smooth": "B9-smooth",
            "continuous_M1_same_cells": "cont. M1",
            "qwen3_8b_M1_same_cells": "Qwen3-8B M1",
            "qwen3_8b_M2_same_cells": "Qwen3-8B M2",
        }
        comp = comp_map.get(rhs, rhs.replace("_", " "))
    if raw == "equivalent_within_5pct":
        return tex(f"Equiv. vs. {comp} (+/-5%, uncorr.)").replace("+/-", r"$\pm$")
    if raw == "superior_to_B6":
        return tex(f"Lower loss vs. {comp} (uncorr.)")
    if raw == "inferior_to_B6":
        return tex(f"Higher loss vs. {comp} (uncorr.)")
    return tex(raw + " (uncorr.)")


def pooled_mean_of_models(t: Trace, sys_name: str, col: str) -> str:
    """Mean of individual LLM rows in T3 for pooled raw/secondary metrics (Condition 2)."""
    vals = []
    for mk in MODELS:
        r = t.find("T3", method=f"{mk}_{sys_name}")
        if r is None or missing(r.get(col, "")):
            return "--"
        d = number(r[col])
        if d is None:
            return "--"
        vals.append(d)
    if not vals:
        return "--"
    mean_d = sum(vals) / Decimal(len(vals))
    return fmt(col, str(mean_d))


def build_tables(t: Trace) -> dict[str, str]:
    o: dict[str, str] = {}
    v = t.v
    values_for_width.clear()
    values_for_width.update({k: info["raw"] for k, info in t.values.items()})

    rows = []
    order = {(r["component"]): r for r in t.data["T1"]}
    for name in ["Portfolios", "Windows", "Candidates (K=9)", "Comparators", "LLMs"]:
        if name not in order:
            raise ValueError(f"T1 lacks component {name}")
        rows.append([tex(name), v("T1", order[name], "detail")])
    for r in t.data["T1"]:
        if r["component"] not in {"Portfolios", "Windows", "Candidates (K=9)", "Comparators", "LLMs"}:
            if r["component"] == "Run mode":
                continue
            rows.append([tex(r["component"]), v("T1", r, "detail")])
    model_notes = []
    for line in (PAPER / "sections" / "models_table.tex").read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split(" & ")]
        if len(parts) == 4 and re.fullmatch(r"[0-9a-f]{40}", parts[2]):
            cutoff = parts[3].rstrip("\\").strip()
            model_notes.append(f"{parts[0]}: {parts[2][:8]}, {cutoff}")
    if len(model_notes) != 4:
        raise ValueError("Expected four pinned models in sections/models_table.tex")
    rows.insert(1, ["Portfolio definitions", "P1 equal-weight; P2 60/40 equity--bond; P3 inverse volatility; P4 technology; P5 cryptocurrency and equity--bond; P6 defensive; P7--P8 fixed Dirichlet weights."])
    rows.append(["Pinned revisions", tex("; ".join(model_notes))])
    t1 = table(r"Study design recorded by the scoring run. Pinned revisions are abbreviated and followed by conservative cutoffs; full revision hashes are listed in Table~\ref{tab:models}.",
               "tab:design", lh("Component", "Details"), rows, spec=r"@{}l>{\raggedright\arraybackslash}X@{}")
    o["t1"] = t1

    t3 = t.data["T3"]
    accuracy_headers = lh("Method", "Norm.||QL", "1d||QL95", r"$\Delta$ B6 [95\% CI]", "1d||FZ0", "10d||QL95", "QLIKE", r"Exc. \%", "Kupiec $p$", r"Imp. \%")
    accuracy_spec = r"@{}>{\raggedright\arraybackslash}Xccccccccc@{}"
    core, secondary, ensemble_rows = [], [], []
    for r in t3:
        name = r["method"]
        if name in ("Pooled_M1", "Pooled_M2"):
            sys_name = name.split("_")[1]
            # Condition 2: main T3 pooled row uses mean of individual model losses (9.6598 / 9.6468 bp).
            rendered = [
                label(name) + " (mean)",
                v("T3", r, "ql_1d_95_norm"),
                pooled_mean_of_models(t, sys_name, "ql_1d_95_bps"),
                t.ci("T3", r, "diff_vs_b6_pct", "ci_low", "ci_high"),
                pooled_mean_of_models(t, sys_name, "fz0_1d_975"),
                pooled_mean_of_models(t, sys_name, "ql_10d_95_bps"),
                pooled_mean_of_models(t, sys_name, "qlike_10d"),
                pooled_mean_of_models(t, sys_name, "exc_95_pct"),
                "--",
                v("T3", r, "imputed_pct"),
            ]
            core.append(rendered)
            # Averaged-forecast metrics moved to explicitly labeled descriptive ensemble table in supplement.
            ensemble_rows.append([
                f"3-LLM {sys_name} ensemble (avg. forecast)",
                v("T3", r, "ql_1d_95_bps"),
                v("T3", r, "fz0_1d_975"),
                v("T3", r, "ql_10d_95_bps"),
                v("T3", r, "qlike_10d"),
                v("T3", r, "exc_95_pct"),
                v("T3", r, "kupiec_p"),
            ])
            continue
        rendered = [
            label(name),
            v("T3", r, "ql_1d_95_norm"),
            v("T3", r, "ql_1d_95_bps"),
            v("T3", r, "diff_vs_b6_pct") if name == "B6" else t.ci("T3", r, "diff_vs_b6_pct", "ci_low", "ci_high"),
            v("T3", r, "fz0_1d_975"),
            v("T3", r, "ql_10d_95_bps"),
            v("T3", r, "qlike_10d"),
            v("T3", r, "exc_95_pct"),
            v("T3", r, "kupiec_p"),
            v("T3", r, "imputed_pct"),
        ]
        # Condition 8: keep both MC500 placebos and both oracles in main T3; single-draw placebos & B9_smooth in supplement.
        if name in ("B9_smooth", "P_SHUF_single_draw_rep0", "P_DIR_single_draw_rep0"):
            secondary.append(rendered)
        else:
            core.append(rendered)
    o["t2"] = table(
        r"Main forecasting accuracy (E1, 404 post-cutoff trading days $\times$ 8 portfolios). QL denotes pinball loss (bp); $\Delta$ B6 (\%) is normalized by each portfolio's dev-window mean B6 loss, with 95\% moving-block bootstrap CIs. Pooled M1 and M2 rows report the mean of the three individual LLMs' losses (9.6598 and 9.6468 bp); averaged-forecast ensemble metrics appear in the online appendix. Placebos average 500 Monte Carlo draws; oracles use realized outcomes.",
        "tab:accuracy", accuracy_headers, core, spec=accuracy_spec)
    secondary_accuracy = table(
        "Additional accuracy comparators (B9-smooth and single-draw placebos from Monte Carlo repetition 0).",
        "tab:accuracy-additional", accuracy_headers, secondary, spec=accuracy_spec) if secondary else ""
    ensemble_table = table(
        "3-LLM averaged-forecast ensemble (descriptive only). Metrics are evaluated on the equal-weight average of the three LLMs' daily forecasts, separated from the pooled mean-of-individual-losses rows in the main paper.",
        "tab:ensemble-descriptive",
        lh("Ensemble (descriptive)", "1d||QL95", "1d||FZ0", "10d||QL95", "QLIKE", r"Exc. \%", "Kupiec $p$"),
        ensemble_rows, wide=True, split=100) if ensemble_rows else ""

    t4 = [r for r in t.data["T4"] if r["family"] in ("F1_Holm_m2", "F2_component", "F2_IUT_m1")]
    rows = []
    for r in t4:
        m = None
        if r["family"] == "F1_Holm_m2":
            meth = r["comparison"].replace("_vs_B6", "")
            m = t.find("T4", family="MCS", comparison="MCS_" + meth)
        elif r["family"] == "F2_component":
            other = r["comparison"].split("_vs_")[-1]
            if other in ("B8", "B9"):
                m = t.find("T4", family="MCS", comparison="MCS_" + other)
        p = v("T4", r, "p_one_sided") if r["family"] == "F2_component" else v("T4", r, "adj_p")
        mcs = "--"
        if r["family"] == "F1_Holm_m2" and m is not None:
            mcs = v("T4", m, "mcs_90") + "/" + v("T4", m, "mcs_75")
        ci90 = "--"
        if r["family"] == "F1_Holm_m2":
            ci90 = "[" + v("T4", r, "ci90_low_pct") + ", " + v("T4", r, "ci90_high_pct") + "]"
        verdict_disp = v("T4", r, "verdict")
        if r["family"] == "F1_Holm_m2" and r.get("verdict") == "equivalent_within_5pct":
            verdict_disp = r"Equiv. ($\pm 5\%$)"
        elif r["family"] == "F2_IUT_m1" and r.get("verdict") == "not_rejected":
            verdict_disp = "Not rejected"
        rows.append([
            tex(r["family"].split("_")[0]) + ": " + label(r["comparison"]),
            v("T4", r, "mean_diff_pct"),
            v("T4", r, "se_nw_pct"),
            ci90,
            v("T4", r, "raw_p"), p, v("T4", r, "tost_p"),
            verdict_disp, mcs,
        ])
    for row in rows:
        if row[0].startswith("F2: "):
            other = row[0].split(" vs. ")[-1]
            if other in ("B8", "B9"):
                m = t.req("T4", family="MCS", comparison="MCS_" + other)
                row[-1] = v("T4", m, "mcs_90") + "/" + v("T4", m, "mcs_75")
    mcs_rows = [t.req("T4", family="MCS", comparison="MCS_B6")]
    for m in mcs_rows:
        rows.append(["MCS: " + label(m["comparison"]), "--", "--", "--", "--", "--", "--", "--",
                     v("T4", m, "mcs_90") + "/" + v("T4", m, "mcs_75")])
    o["t3"] = table(
        r"Confirmatory hypothesis tests (F1 and F2) and Model Confidence Set (MCS). Differences ($\Delta$, \%) and Newey--West SEs are normalized; 90\% HAC CIs support $\pm 5\%$ TOST equivalence for F1. F1 test $p$-values are Holm-adjusted; F2 component test $p$-values are one-sided. MCS reports 90\%/75\% membership (blank on F2 IUT; comparator membership on F2 component rows).",
        "tab:confirmatory", lh("Test", r"$\Delta$ (\%)", "SE", r"90\% CI", "Raw $p$", "Test $p$", "TOST $p$", "Verdict", "MCS"),
        rows, spec=r"@{}>{\raggedright\arraybackslash}Xcccccccc@{}")

    rows = []
    for r in t.data["T5"]:
        name = label(r["model"] if r["model"] == "Pooled" and r["system"] == "M1+M2" else r["model"] + "_" + r["system"])
        rows.append([name, v("T5", r, "A_pre_named"), v("T5", r, "A_pre_anon"), v("T5", r, "A_post_named"),
                     v("T5", r, "A_post_anon"), t.ci("T5", r, "DiD_time", "ci_low", "ci_high"),
                     v("T5", r, "self_reported_recall_pre_pct"), v("T5", r, "self_reported_recall_post_pct"),
                     v("T5", r, "anon_id_pct"), v("T5", r, "anon_id_ticker_correct_pct"),
                     v("T5", r, "residual_fingerprint_flag")])
    o["t4"] = table(
        r"Temporal and entity leakage controls (E2). $A$ is the normalized advantage over B6 (\%). DiD is pre-cutoff minus post-cutoff named advantage. Recall is self-reported without verifying event accuracy (\%). All 78 identification probes abstained (\texttt{unknown}).",
        "tab:leakage", lh("Model", "Pre||named", "Pre||anon.", "Post||named", "Post||anon.", r"DiD [95\% CI]", "Recall||pre", "Recall||post", "ID", "Ticker", "Flag"),
        rows, spec=r"@{}>{\raggedright\arraybackslash}Xcccccccccc@{}")

    rows = []
    for r in t.data["T6"]:
        m = r["method"]
        e1 = t.find("T8", method=m, overlay="vol_target", cost="10bps")
        e2 = t.find("T8", method=m, overlay="var_limit", cost="10bps")
        rows.append([label(m), v("T6", r, "bss_dd10d"), v("T6", r, "mean_effective_n"), v("T6", r, "mean_l1_turnover"),
                     v("T6", r, "grounding_0contra_pct"),
                     t.ci("T8", e1, "did_regime_pct", "regime_ci_low", "regime_ci_high"),
                     v("T8", e1, "sharpe"), v("T8", e2, "sharpe")])
    o["t5"] = table(
        r"Calibration, weight dynamics, grounding, and economic overlays. Regime DiD is high- minus low-volatility normalized loss difference versus B6 (\%). Sharpe ratios use a 10 bp one-way cost.",
        "tab:calibration", lh("Method", "BSS", r"Eff. $N$", "Turnover", r"Grounded \%", r"Regime DiD [95\% CI]", "Vol.||Sharpe", "VaR||Sharpe"),
        rows, spec=r"@{}>{\raggedright\arraybackslash}Xccccccc@{}")

    rows = [[label(r["method"]), v("T3", r, "diff_vs_b6_pct"), v("T3", r, "valid_only_diff_vs_b6_pct"),
             v("T3", r, "imputed_pct")] for r in t3 if not r["method"].endswith("_mean") or not re.search(r"_MC\d+_mean$", r["method"])]
    o["a1"] = table(r"Primary and valid-only normalized differences from B6 (\%). Leave-one-portfolio-out results appear in Table~\ref{tab:robustness}.",
                    "tab:validonly", lh("Method", "Primary", "Valid-only", r"Imputed \%"), rows, wide=True, split=100)
    if ensemble_table:
        o["a1"] += "\n" + ensemble_table

    # Condition 7: Per-portfolio A1 table derived from saved forecasts without rescoring (if present).
    a1_csv = t.tables_dir / "A1_per_portfolio_derived.csv"
    if a1_csv.is_file():
        with a1_csv.open(encoding="utf-8", newline="") as f:
            a1_rows = list(csv.DictReader(f))
        pp_rows = [[
            tex(r["portfolio"]),
            tex(r["n_days"]),
            fmt("ql_1d_95_bps", r["b6_ql95_bps"]),
            fmt("ql_1d_95_bps", r["m1_ql95_bps"]),
            fmt("diff_vs_b6_pct", r["m1_diff_vs_b6_pct"]),
            fmt("diff_vs_b6_pct", r["m1_valid_only_diff_vs_b6_pct"]),
            fmt("ql_1d_95_bps", r["m2_ql95_bps"]),
            fmt("diff_vs_b6_pct", r["m2_diff_vs_b6_pct"]),
            tex(r["m1_imputed_days"]),
        ] for r in a1_rows]
        o["a1"] += "\n" + table(
            r"Per-portfolio E1 accuracy breakdown (Table A1), derived from saved daily forecasts without rescoring. Pooled M1 and M2 values average the three individual LLMs' losses. Valid-only excludes the 24 imputed Phi-4-mini M1 forecast days (5 decision weeks).",
            "tab:per-portfolio",
            lh("Portfolio", "Days", "B6||QL95", "M1||QL95", r"M1 $\Delta$ B6||(\%)", r"M1 Valid||only (\%)", "M2||QL95", r"M2 $\Delta$ B6||(\%)", "Imp.||days"),
            pp_rows, wide=True, split=100)

    rows = [[tex(r["model"])] + [v("T2", r, c) for c in ["ql_1d_95_bps", "fz0_1d_975", "exc_1d_95_pct", "kupiec_p", "bss_dd10d"]]
            for r in t.data["T2"]]
    o["a1"] += "\n" + table("Candidate and non-LLM comparator forecasts.", "tab:baselines",
                            lh("Model", "1d||QL95", "1d||FZ0", r"Exc. \%", "Kupiec $p$", "BSS"), rows, wide=True, split=100)

    cols = ["n_repeat_cells", "median_repeat_l1", "median_repeat_l1_halved", "median_var_cv", "pt1_pass_pct",
            "pt2_pass_pct", "pt3_invariance_pct", "pt4_flag_pct"]
    o["a2"] = table(r"Repeat stability and stress tests (E4). Primary L1 is $\sum_k|\Delta w_k|$; halved L1 is secondary. PT columns are percentages.",
                    "tab:stability", lh("Model", "$n$", "L1", "L1 / 2", "VaR CV", "PT1", "PT2", "PT3", "PT4 flag"),
                    [[label(r["model"] + "_" + r["system"])] + [v("T7", r, c) for c in cols] for r in t.data["T7"]],
                    spec=r"@{}>{\raggedright\arraybackslash}X" + "c" * len(cols) + "@{}")

    cols = ["sharpe", "sharpe_diff_vs_b6", "ann_return", "ann_vol", "max_drawdown", "turnover", "worst_5pct_day"]
    rows = []
    for r in t.data["T8"]:
        rows.append([label(r["method"]) + ", " + OVERLAY_NAMES.get(r["overlay"], tex(r["overlay"])) + ", " + tex(r["cost"])] + [v("T8", r, c) for c in cols])
    o["a3"] = table("Economic overlays at 0, 10, and 25 bp one-way costs. Returns, volatility, drawdown, and worst-day loss are recorded as fractions.",
                    "tab:overlays", lh("Method, overlay, cost", "Sharpe", r"$\Delta$ Sharpe", "Ann. ret.", "Ann. vol.", "Max DD", "Turnover", r"Worst 5\%"),
                    rows, spec=r"@{}>{\raggedright\arraybackslash}X" + "c" * len(cols) + "@{}", split=36)

    # Condition 1: relabel each T9 row with its actual comparator, marked uncorrected, alongside BH q.
    base9 = [r for r in t.data["T9"] if not r["check"].startswith("E6_FOMC_") and not (missing(r.get("diff_pct", "")) and missing(r.get("p_value", "")))]
    o["a4"] = table(r"Robustness and secondary checks (T9). Differences are normalized percentages. Verdicts reflect uncorrected nominal tests relabeled to each row's actual comparator; family-wise multiple-testing control is given by BH $q$ (family F3, 98 tests). No interval or BH $q$ was computed for the sensitivity rows. Only M1/M2 vs. B5 survive BH FDR at $q < 0.05$.",
                    "tab:robustness", lh("Check", r"Difference [95\% CI]", "$p$", "BH $q$", "Uncorrected verdict"),
                    [[tex(r["check"]), t.ci("T9", r, "diff_pct", "ci_low", "ci_high"), v("T9", r, "p_value"),
                      v("T9", r, "bh_fdr_q"), t9_verdict_label(r["check"], r.get("verdict_uncorrected", ""))] for r in base9],
                    spec=r"@{}>{\raggedright\arraybackslash}Xccc>{\raggedright\arraybackslash}X@{}", split=36)

    fomc = [r for r in t.data["T9"] if r["check"].startswith("E6_FOMC_exploratory_")]
    if fomc:
        o["a5"] = table(r"Exploratory FOMC comparison with the same E1 cells, restricted to each selected holding week. Descriptive only; excluded from F3.",
                        "tab:fomc", lh("Model", "Cells", r"$\Delta$ QL (\%)", "Median L1", "Mean L1", "Noise median L1", "Noise mean L1"),
                        [[label(r["fomc_model"] + "_" + r["fomc_system"]), v("T9", r, "fomc_n_cells"), v("T9", r, "diff_pct"),
                          v("T9", r, "fomc_median_l1"), v("T9", r, "fomc_mean_l1"), v("T9", r, "noise_floor_median_l1"),
                          v("T9", r, "noise_floor_mean_l1")] for r in fomc],
                        spec=r"@{}>{\raggedright\arraybackslash}Xcccccc@{}")
    else:
        o["a5"] = "\\begin{table}[t]\\centering\\caption{Exploratory FOMC comparison.}\\label{tab:fomc}No FOMC records.\\end{table}\n"

    o["a6"] = table("Temperature-0 reordered noise-floor diagnostic.", "tab:noise",
                    lh("Model", "System", "$n$", "Median L1", "Mean L1"),
                    [[label(r["model"]), tex(r["system"]), v("NF", r, "n"), v("NF", r, "median_l1"), v("NF", r, "mean_l1")] for r in t.data["NF"]],
                    wide=True, split=100)
    o["a1"] = o["a1"] + "\n" + secondary_accuracy
    return o


def pending_files() -> dict[str, str]:
    lines = macros_header(False) + [
        r"\newcommand{\PaperResultsPending}{1}",
        r"\makeatother",
        r"\newcommand{\Res}[1]{\textbf{[pending result]}}",
    ]
    files = {"results.tex": "\n".join(lines) + "\n"}
    labels = {
        "t1": ("tab:design", "Study design"), "t2": ("tab:accuracy", "Main forecasting accuracy"),
        "t3": ("tab:confirmatory", "Confirmatory tests"), "t4": ("tab:leakage", "Leakage controls"),
        "t5": ("tab:calibration", "Calibration and economic overlays"), "a1": ("tab:validonly", "Valid-only accuracy"),
        "a2": ("tab:stability", "Stability and stress tests"), "a3": ("tab:overlays", "Economic overlays"),
        "a4": ("tab:robustness", "Robustness checks"), "a5": ("tab:fomc", "Exploratory FOMC comparison"),
        "a6": ("tab:noise", "Noise-floor diagnostic"),
    }
    for k, (lab, cap) in labels.items():
        env = "table*" if k in ("t1", "t2", "t3", "t4", "t5") else "table"
        files[f"{k}.tex"] = (
            rf"\begin{{{env}}}[t]\centering\caption{{{cap}.}}\label{{{lab}}}" + "\n"
            + r"\fbox{\parbox{0.9\linewidth}{\centering Pending scoring output.}}" + "\n"
            + rf"\end{{{env}}}" + "\n"
        )
    files["figures.tex"] = "\\newcommand{\\PaperFigureDir}{}\n\\newif\\ifPaperFigures\n\\PaperFiguresfalse\n"
    return files


def generate(source: Path, allow_mock: bool = False) -> tuple[dict[str, str], dict[str, Path]]:
    source = source.resolve()
    t = Trace(source)
    run = source if (source / "tables").is_dir() else source.parent
    summary_path = run / "analysis_summary.json"
    if not summary_path.is_file():
        raise ValueError(f"Missing {summary_path}; cannot determine whether scoring output is mock or real")
    summary = json.loads(summary_path.read_text())
    mode = t.find("T1", component="Run mode")
    mode_text = mode["detail"] if mode else ""
    mock = bool(summary.get("mock_dev")) or "MOCK" in mode_text.upper()
    if "mock_dev" not in summary:
        raise ValueError("analysis_summary.json does not declare mock_dev")
    if mock and not allow_mock:
        raise ValueError("Scoring output is mock/dev; pass --allow-mock and write to a directory outside the repository")
    if not mock and not summary.get("input_validation", {}).get("validated"):
        raise ValueError("Real scoring output lacks successful input validation")

    lines = macros_header(mock)
    digits = str.maketrans({"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
                            "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"})
    used_names: set[str] = set()
    for key, info in t.values.items():
        if "\\end" in key:
            raise ValueError(key)
        lines.append(r"\expandafter\def\csname paperres@" + key + r"\endcsname{" + info["latex"] + "}")
        # Direct control sequences contain letters only.
        parts = re.findall(r"[A-Za-z]+", key.translate(digits))
        name = "Res" + "".join(p[:1].upper() + p[1:] for p in parts)
        if name in used_names:
            raise ValueError(f"Macro name collision: {name}")
        used_names.add(name)
        info["macro"] = name
    lines += render_common()
    for key, info in t.values.items():
        lines.append("\\newcommand{\\" + info["macro"] + "}{\\Res{" + key + "}}")

    files = {"results.tex": "\n".join(lines) + "\n"}
    files.update({k + ".tex": val for k, val in build_tables(t).items()})
    copies: dict[str, Path] = {}
    for f in FIGURES:
        # Presentation copies with corrected in-image titles (D-051); fall back to locked figures.
        p = PAPER / "figures_presentation" / f"{f}.pdf"
        if not p.is_file():
            p = run / "figures" / f"{f}.pdf"
        if not p.is_file():
            raise ValueError(f"Missing scoring figure: {p}")
        copies[f"figures/{f}.pdf"] = p
    files["figures.tex"] = "\\newif\\ifPaperFigures\n\\PaperFigurestrue\n"

    manifest = {
        "mock": mock,
        "source_directory": str(run),
        "inputs": {name: sha(p) for name, p in t.inputs.items()},
        "summary_sha256": sha(summary_path),
        "figures": {name: sha(p) for name, p in copies.items()},
        "values": t.values,
    }
    manifest["generated"] = {name: hashlib.sha256(content.encode("utf-8")).hexdigest() for name, content in files.items()}
    files["trace.json"] = json.dumps(manifest, indent=1, ensure_ascii=False) + "\n"
    return files, copies


def write_output(out: Path, files: dict[str, str], copies: dict[str, Path], mock: bool) -> None:
    out = out.resolve()
    if mock and (out == ROOT or ROOT in out.parents):
        raise ValueError("Mock results must be generated outside the repository")
    if out in (ROOT, PAPER) or out in PAPER.parents:
        raise ValueError(f"Unsafe output directory: {out}")
    if out.exists():
        if any(out.iterdir()) and not (out / ".paper-generated").exists():
            raise ValueError(f"Refusing to replace a directory not created by this generator: {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / ".paper-generated").write_text("paper/generate_results.py\n")
    for name, content in files.items():
        (out / name).write_text(content, encoding="utf-8")
    for name, src in copies.items():
        dst = out / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def verify(out: Path) -> None:
    manifest = json.loads((out / "trace.json").read_text())
    source = Path(manifest["source_directory"])
    for name, digest in manifest["generated"].items():
        p = out / name
        if not p.is_file() or sha(p) != digest:
            raise ValueError(f"Generated file changed or missing: {p}")
    for name, digest in manifest["figures"].items():
        if not (out / name).is_file() or sha(out / name) != digest:
            raise ValueError(f"Generated figure changed or missing: {out / name}")
    files, copies = generate(source, allow_mock=bool(manifest["mock"]))
    for name, content in files.items():
        if (out / name).read_text(encoding="utf-8") != content:
            raise ValueError(f"Generated output is stale relative to scoring files: {name}")
    for name, src in copies.items():
        if sha(src) != manifest["figures"][name]:
            raise ValueError(f"Source figure changed: {src}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, help="Scoring output directory containing tables/, figures/, and analysis_summary.json")
    ap.add_argument("--out", type=Path, default=PAPER / "generated")
    ap.add_argument("--allow-mock", action="store_true")
    ap.add_argument("--verify", action="store_true", help="Verify --out against its original scoring files")
    a = ap.parse_args()
    try:
        if a.verify:
            verify(a.out.resolve())
            print("Traceability verification passed.")
            return 0
        if not a.source:
            ap.error("--source is required")
        files, copies = generate(a.source, a.allow_mock)
        mock = json.loads(files["trace.json"])["mock"]
        write_output(a.out, files, copies, mock)
        n = len(json.loads(files["trace.json"])["values"])
        print(f"Generated {n} traced values and {len(TABLE_IDS)} table files in {a.out}" + (" (MOCK)" if mock else ""))
    except (ValueError, OSError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
