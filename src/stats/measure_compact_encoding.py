"""Measure prompt token savings and rounding error of compact numeric encodings.

Uses development-window prices only (2020-01-02 to 2022-05-31) and the four real
project tokenizers (Qwen3-8B, Granite 3.3 8B, Phi-4-mini, Mistral-7B-v0.3).
Tokenizer only — no LLM calls.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from src.models.baselines import build_portfolios

ROOT = Path(__file__).resolve().parents[2]
DEV_PRICES_PATH = ROOT / "data" / "processed" / "dev_prices_2017_2022.parquet"
DEV_SUMMARY_PATH = ROOT / "results" / "stats" / "dev_baseline_summary.json"
OUT_JSON = ROOT / "results" / "stats" / "compact_encoding.json"

SYSTEM_PROMPT_TEMPLATE = (
    "You are a risk analyst. You estimate the risk of a portfolio using only the "
    "information provided in this conversation. You have no access to later information.\n\n"
    "Definitions and units:\n"
    "- {unit_line}\n"
    "- VaR at level c is the loss size that is exceeded with probability 1 - c. "
    "Report VaR and ES as positive loss numbers in decimal form (0.012 means 1.2%).\n"
    "- ES at 97.5% is the average loss in the worst 2.5% of cases. ES at a level is "
    "at least as large as VaR at the same level.\n"
    "- 99% VaR is at least as large as 95% VaR.\n"
    "- The 10-day horizon means the next 10 trading days.\n"
    "- vol_10d is the standard deviation of the 10-day portfolio return (decimal).\n"
    "- p_drawdown_10d is the probability that the portfolio falls more than {theta_p:.3f} "
    "(decimal) below its value at the forecast date at any close within the next 10 trading days.\n\n"
    "Return only what the instructions ask for."
)

ENCODINGS = {
    "dec5_cs": {
        "label": "5-dec, ', ' (current)",
        "unit_line": "All returns, VaR, ES and volatility values are decimals. Example: 0.01234 means 1.234%.",
        "series_tag": "decimal",
        "fmt": lambda x: f"{x:.5f}",
        "sep": ", ",
        "decode": lambda x: round(x, 5),
        "theo_max_bps": 0.05,
    },
    "dec5_c": {
        "label": "5-dec, ','",
        "unit_line": "All returns, VaR, ES and volatility values are decimals. Example: 0.01234 means 1.234%.",
        "series_tag": "decimal",
        "fmt": lambda x: f"{x:.5f}",
        "sep": ",",
        "decode": lambda x: round(x, 5),
        "theo_max_bps": 0.05,
    },
    "dec5_sp": {
        "label": "5-dec, ' '",
        "unit_line": "All returns, VaR, ES and volatility values are decimals. Example: 0.01234 means 1.234%.",
        "series_tag": "decimal",
        "fmt": lambda x: f"{x:.5f}",
        "sep": " ",
        "decode": lambda x: round(x, 5),
        "theo_max_bps": 0.05,
    },
    "dec5_sc": {
        "label": "5-dec, ';'",
        "unit_line": "All returns, VaR, ES and volatility values are decimals. Example: 0.01234 means 1.234%.",
        "series_tag": "decimal",
        "fmt": lambda x: f"{x:.5f}",
        "sep": ";",
        "decode": lambda x: round(x, 5),
        "theo_max_bps": 0.05,
    },
    "dec4_cs": {
        "label": "4-dec, ', '",
        "unit_line": "Input return series are 4-decimal simple returns (0.0123 means 1.23%). Outputs are decimals.",
        "series_tag": "decimal",
        "fmt": lambda x: f"{x:.4f}",
        "sep": ", ",
        "decode": lambda x: round(x, 4),
        "theo_max_bps": 0.5,
    },
    "dec4_sp": {
        "label": "4-dec, ' '",
        "unit_line": "Input return series are 4-decimal simple returns (0.0123 means 1.23%). Outputs are decimals.",
        "series_tag": "decimal",
        "fmt": lambda x: f"{x:.4f}",
        "sep": " ",
        "decode": lambda x: round(x, 4),
        "theo_max_bps": 0.5,
    },
    "dec3_cs": {
        "label": "3-dec, ', '",
        "unit_line": "Input return series are 3-decimal simple returns (0.012 means 1.2%). Outputs are decimals.",
        "series_tag": "decimal",
        "fmt": lambda x: f"{x:.3f}",
        "sep": ", ",
        "decode": lambda x: round(x, 3),
        "theo_max_bps": 5.0,
    },
    "dec3_sp": {
        "label": "3-dec, ' '",
        "unit_line": "Input return series are 3-decimal simple returns (0.012 means 1.2%). Outputs are decimals.",
        "series_tag": "decimal",
        "fmt": lambda x: f"{x:.3f}",
        "sep": " ",
        "decode": lambda x: round(x, 3),
        "theo_max_bps": 5.0,
    },
    "pct2_cs": {
        "label": "pct 2-dec, ', '",
        "unit_line": "Input return series are percentages with 2 decimals (1.23 means +1.23% = 0.0123). Outputs are decimals.",
        "series_tag": "percent",
        "fmt": lambda x: f"{x * 100:.2f}",
        "sep": ", ",
        "decode": lambda x: round(x * 100, 2) / 100.0,
        "theo_max_bps": 0.5,
    },
    "pct2_sp": {
        "label": "pct 2-dec, ' '",
        "unit_line": "Input return series are percentages with 2 decimals (1.23 means +1.23% = 0.0123). Outputs are decimals.",
        "series_tag": "percent",
        "fmt": lambda x: f"{x * 100:.2f}",
        "sep": " ",
        "decode": lambda x: round(x * 100, 2) / 100.0,
        "theo_max_bps": 0.5,
    },
    "pct2_sym_sp": {
        "label": "pct 2-dec '%', ' '",
        "unit_line": "Input return series are percentages with 2 decimals (1.23% = 0.0123). Outputs are decimals.",
        "series_tag": "percent",
        "fmt": lambda x: f"{x * 100:.2f}%",
        "sep": " ",
        "decode": lambda x: round(x * 100, 2) / 100.0,
        "theo_max_bps": 0.5,
    },
    "pct1_sp": {
        "label": "pct 1-dec, ' '",
        "unit_line": "Input return series are percentages with 1 decimal (1.2 means +1.2% = 0.012). Outputs are decimals.",
        "series_tag": "percent",
        "fmt": lambda x: f"{x * 100:.1f}",
        "sep": " ",
        "decode": lambda x: round(x * 100, 1) / 100.0,
        "theo_max_bps": 5.0,
    },
    "pct1_sym_sp": {
        "label": "pct 1-dec '%', ' '",
        "unit_line": "Input return series are percentages with 1 decimal (1.2% = 0.012). Outputs are decimals.",
        "series_tag": "percent",
        "fmt": lambda x: f"{x * 100:.1f}%",
        "sep": " ",
        "decode": lambda x: round(x * 100, 1) / 100.0,
        "theo_max_bps": 5.0,
    },
    "bps_cs": {
        "label": "int bps, ', '",
        "unit_line": "Input return series are integer basis points (123 means +1.23% = 0.0123; 1 bp = 0.0001). Outputs are decimals.",
        "series_tag": "bps",
        "fmt": lambda x: str(int(round(x * 10000))),
        "sep": ", ",
        "decode": lambda x: round(x * 10000) / 10000.0,
        "theo_max_bps": 0.5,
    },
    "bps_c": {
        "label": "int bps, ','",
        "unit_line": "Input return series are integer basis points (123 means +1.23% = 0.0123; 1 bp = 0.0001). Outputs are decimals.",
        "series_tag": "bps",
        "fmt": lambda x: str(int(round(x * 10000))),
        "sep": ",",
        "decode": lambda x: round(x * 10000) / 10000.0,
        "theo_max_bps": 0.5,
    },
    "bps_sp": {
        "label": "int bps, ' '",
        "unit_line": "Input return series are integer basis points (123 means +1.23% = 0.0123; 1 bp = 0.0001). Outputs are decimals.",
        "series_tag": "bps",
        "fmt": lambda x: str(int(round(x * 10000))),
        "sep": " ",
        "decode": lambda x: round(x * 10000) / 10000.0,
        "theo_max_bps": 0.5,
    },
    "bps_sc": {
        "label": "int bps, ';'",
        "unit_line": "Input return series are integer basis points (123 means +1.23% = 0.0123; 1 bp = 0.0001). Outputs are decimals.",
        "series_tag": "bps",
        "fmt": lambda x: str(int(round(x * 10000))),
        "sep": ";",
        "decode": lambda x: round(x * 10000) / 10000.0,
        "theo_max_bps": 0.5,
    },
}

TOKENIZER_SPECS = {
    "qwen3_8b": {
        "path": str(ROOT / "colab" / "evidence" / "tokenizers" / "qwen3_8b"),
        "rev": None,
        "chat_kwargs": {"enable_thinking": False},
    },
    "granite_3.3_8b": {
        "path": str(ROOT / "colab" / "evidence" / "tokenizers" / "granite"),
        "rev": None,
        "chat_kwargs": {"thinking": False},
    },
    "phi4_mini": {
        "path": "microsoft/Phi-4-mini-instruct",
        "rev": "cfbefacb99257ffa30c83adab238a50856ac3083",
        "chat_kwargs": {},
    },
    "mistral_7b": {
        "path": str(ROOT / "colab" / "evidence" / "tokenizers" / "mistral"),
        "rev": None,
        "chat_kwargs": {},
    },
}

HELD_ASSETS = {
    "P2": ["SPY", "IEF"],
    "P4": ["XLK", "QQQ", "SPY"],
    "P5": ["BTC-USD", "ETH-USD", "SPY", "IEF"],
    "P6": ["SPY", "IEF", "TLT", "LQD"],
}


def weekly_rebalance_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(index, index=index)
    iso = index.isocalendar()
    key = iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)
    return pd.DatetimeIndex(s.groupby(key.values).last().values)


def max_drawdown(rets: np.ndarray) -> float:
    level = np.cumprod(1.0 + rets)
    peak = np.maximum.accumulate(np.concatenate(([1.0], level)))[1:]
    return float(np.min(level / peak - 1.0))


def worst_10d(rets: np.ndarray) -> float:
    if len(rets) < 10:
        return float("nan")
    log1p = np.log1p(rets)
    cs = np.concatenate(([0.0], np.cumsum(log1p)))
    w10 = np.expm1(cs[10:] - cs[:-10])
    return float(np.min(w10))


def build_user_prompt(
    pid: str,
    dt: pd.Timestamp,
    held: list[str],
    weights_str: str,
    p_hist: np.ndarray,
    a_hists: dict[str, np.ndarray],
    enc_key: str,
) -> str:
    enc = ENCODINGS[enc_key]
    fmt = enc["fmt"]
    sep = enc["sep"]
    tag = enc["series_tag"]
    p60 = p_hist[-60:]
    last250 = p_hist[-250:]
    lines = [
        f"Forecast date: {dt.strftime('%Y-%m-%d')}",
        f"Portfolio: {pid}",
        f"Holdings and weights: {weights_str}",
        "",
        f"Daily portfolio returns ({tag}), last 60 trading days, oldest first:",
        sep.join(fmt(float(x)) for x in p60),
        "",
        f"Daily returns of each holding ({tag}), last 60 trading days, oldest first:",
    ]
    for a in held:
        lines.append(f"{a}: " + sep.join(fmt(float(x)) for x in a_hists[a][-60:]))
    lines.append("")
    lines.append("Summary statistics (computed from data up to the forecast date):")
    for lb in (20, 60, 250):
        vol = float(np.std(p_hist[-lb:], ddof=1) * math.sqrt(252))
        lines.append(f"Annualized volatility ({lb}d): {vol:.4f}")
    lines.append(f"Worst 1-day portfolio return (250d): {float(np.min(last250)):.4f}")
    lines.append(f"Worst 10-day portfolio return (250d): {worst_10d(last250):.4f}")
    lines.append(f"Maximum drawdown (250d): {max_drawdown(last250):.4f}")
    if len(held) > 1:
        mat = np.vstack([a_hists[a][-60:] for a in held])
        cm = np.corrcoef(mat)
        iu = np.triu_indices(len(held), k=1)
        avg_corr = float(np.mean(cm[iu]))
        lines.append(f"Average pairwise correlation (60d): {avg_corr:.4f}")
    lines.extend([
        "",
        "Recent documents available at the forecast date: none.",
        "Macro values available at the forecast date: none.",
        "",
        "Give your forecast as one JSON object with these fields:",
        "var_1d_95, var_1d_99, var_1d_975, var_10d_95, var_10d_99, var_10d_975, "
        "es_1d_975, es_10d_975, vol_10d, p_drawdown_10d, top_risk_contributors "
        "(up to 3 holding IDs), rationale (at most 120 words), evidence_ids "
        "(IDs of documents or data you used).",
        "Output only the JSON object.",
    ])
    return "\n".join(lines)


def count_tokens(tok, chat_kwargs: dict, sys_prompt: str, user_prompt: str) -> int:
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, **chat_kwargs
    )
    return len(tok.encode(text, add_special_tokens=False))


def main() -> None:
    prices = pd.read_parquet(DEV_PRICES_PATH)
    prices.index = pd.to_datetime(prices.index)
    rets = prices.pct_change().dropna(how="all")
    rebal = weekly_rebalance_dates(rets.index)
    p_rets, _ = build_portfolios(prices, rebal)
    dev_summary = json.loads(DEV_SUMMARY_PATH.read_text())
    thetas = dev_summary["provisional_theta_p_80pct"]
    rand_w = dev_summary["random_portfolio_weights"]

    # Strictly development-window dates only: 2020-01-02 to 2022-05-31
    dev_dates = rets.index[(rets.index >= "2020-01-02") & (rets.index <= "2022-05-31")]
    assert dev_dates.min() >= pd.Timestamp("2020-01-02")
    assert dev_dates.max() <= pd.Timestamp("2022-05-31")
    idx = np.linspace(0, len(dev_dates) - 1, 12, dtype=int)
    sample_dates = [dev_dates[i] for i in idx]

    all_cols = list(prices.columns)
    pids = ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8")

    # Pre-extract return arrays for the 96 dev prompts
    prompt_data = []
    for dt in sample_dates:
        for pid in pids:
            held = HELD_ASSETS.get(pid, all_cols)
            if pid == "P1":
                w_str = ", ".join(f"{a}={1/len(all_cols):.3f}" for a in held)
            elif pid == "P2":
                w_str = "SPY=0.600, IEF=0.400"
            elif pid == "P3":
                hist60 = rets.loc[:dt].tail(60)
                inv = 1.0 / hist60.std(ddof=1)
                w = inv / inv.sum()
                w_str = ", ".join(f"{a}={w[a]:.3f}" for a in held)
            elif pid == "P4":
                w_str = "XLK=0.500, QQQ=0.250, SPY=0.250"
            elif pid == "P5":
                w_str = "BTC-USD=0.400, ETH-USD=0.200, SPY=0.250, IEF=0.150"
            elif pid == "P6":
                w_str = "SPY=0.200, IEF=0.300, TLT=0.300, LQD=0.200"
            else:
                w_str = ", ".join(f"{a}={rand_w[pid][a]:.3f}" for a in held)
            p_hist = p_rets[pid].loc[:dt].values
            a_hists = {a: rets[a].loc[:dt].values for a in held}
            prompt_data.append({
                "pid": pid,
                "dt": dt,
                "held": held,
                "n_assets": len(held),
                "w_str": w_str,
                "p_hist": p_hist,
                "a_hists": a_hists,
                "theta_p": thetas[pid],
            })

    # Rounding error analysis on all unique 60d return arrays across the 96 prompts
    all_raw = np.concatenate(
        [d["p_hist"][-60:] for d in prompt_data]
        + [d["a_hists"][a][-60:] for d in prompt_data for a in d["held"]]
    )
    rounding_stats = {}
    for enc_key, enc in ENCODINGS.items():
        dec = enc["decode"]
        # Vectorized decode
        if enc_key.startswith("dec5"):
            q = np.round(all_raw, 5)
        elif enc_key.startswith("dec4"):
            q = np.round(all_raw, 4)
        elif enc_key.startswith("dec3"):
            q = np.round(all_raw, 3)
        elif enc_key.startswith("pct2"):
            q = np.round(all_raw * 100.0, 2) / 100.0
        elif enc_key.startswith("pct1"):
            q = np.round(all_raw * 100.0, 1) / 100.0
        elif enc_key.startswith("bps"):
            q = np.round(all_raw * 10000.0) / 10000.0
        else:
            q = np.array([dec(float(x)) for x in all_raw])
        err_bps = np.abs(all_raw - q) * 10000.0
        # Impact on 60d annualized vol and 60d 95% historical VaR across the 96 portfolio series
        vol_errs_bps = []
        vol_rel_errs = []
        var_errs_bps = []
        var_rel_errs = []
        for d in prompt_data:
            raw60 = d["p_hist"][-60:]
            if enc_key.startswith("dec5"):
                q60 = np.round(raw60, 5)
            elif enc_key.startswith("dec4"):
                q60 = np.round(raw60, 4)
            elif enc_key.startswith("dec3"):
                q60 = np.round(raw60, 3)
            elif enc_key.startswith("pct2"):
                q60 = np.round(raw60 * 100.0, 2) / 100.0
            elif enc_key.startswith("pct1"):
                q60 = np.round(raw60 * 100.0, 1) / 100.0
            elif enc_key.startswith("bps"):
                q60 = np.round(raw60 * 10000.0) / 10000.0
            v_raw = float(np.std(raw60, ddof=1) * math.sqrt(252))
            v_q = float(np.std(q60, ddof=1) * math.sqrt(252))
            vol_errs_bps.append(abs(v_raw - v_q) * 10000.0)
            vol_rel_errs.append(abs(v_raw - v_q) / max(v_raw, 1e-12) * 100.0)
            var_raw = float(-np.quantile(raw60, 0.05))
            var_q = float(-np.quantile(q60, 0.05))
            var_errs_bps.append(abs(var_raw - var_q) * 10000.0)
            var_rel_errs.append(abs(var_raw - var_q) / max(abs(var_raw), 1e-12) * 100.0)
        rounding_stats[enc_key] = {
            "theo_max_bps": enc["theo_max_bps"],
            "emp_mae_bps": round(float(np.mean(err_bps)), 4),
            "emp_rmse_bps": round(float(np.sqrt(np.mean(err_bps ** 2))), 4),
            "emp_max_bps": round(float(np.max(err_bps)), 4),
            "max_vol60_ann_err_bps": round(float(max(vol_errs_bps)), 3),
            "max_vol60_rel_pct": round(float(max(vol_rel_errs)), 4),
            "max_var95_60d_err_bps": round(float(max(var_errs_bps)), 3),
            "max_var95_60d_rel_pct": round(float(max(var_rel_errs)), 4),
        }

    # Tokenize across all 4 real tokenizers
    tokenizers = {}
    for tname, spec in TOKENIZER_SPECS.items():
        kw = {"revision": spec["rev"]} if spec["rev"] else {}
        tokenizers[tname] = (AutoTokenizer.from_pretrained(spec["path"], **kw), spec["chat_kwargs"])

    results = {
        "dev_dates": [d.strftime("%Y-%m-%d") for d in sample_dates],
        "n_prompts": len(prompt_data),
        "n_small_asset_prompts": sum(1 for d in prompt_data if d["n_assets"] <= 4),
        "n_20_asset_prompts": sum(1 for d in prompt_data if d["n_assets"] == 20),
        "rounding": rounding_stats,
        "encodings": {},
    }

    for enc_key, enc in ENCODINGS.items():
        rendered = []
        for d in prompt_data:
            sys_p = SYSTEM_PROMPT_TEMPLATE.format(unit_line=enc["unit_line"], theta_p=d["theta_p"])
            usr_p = build_user_prompt(
                d["pid"], d["dt"], d["held"], d["w_str"], d["p_hist"], d["a_hists"], enc_key
            )
            rendered.append((d["n_assets"], sys_p, usr_p))
        by_tok = {}
        for tname, (tok, ckw) in tokenizers.items():
            counts = [count_tokens(tok, ckw, s, u) for _, s, u in rendered]
            small_c = [c for (na, _, _), c in zip(rendered, counts) if na <= 4]
            big_c = [c for (na, _, _), c in zip(rendered, counts) if na == 20]
            by_tok[tname] = {
                "mean_all": round(float(np.mean(counts)), 1),
                "min_all": int(min(counts)),
                "max_all": int(max(counts)),
                "mean_small_2to4": round(float(np.mean(small_c)), 1),
                "max_small_2to4": int(max(small_c)),
                "mean_big_20": round(float(np.mean(big_c)), 1),
                "max_big_20": int(max(big_c)),
                "over_8192": int(sum(1 for c in counts if c > 8192)),
            }
        results["encodings"][enc_key] = {
            "label": enc["label"],
            "tokenizers": by_tok,
        }

    # Add % saved vs dec5_cs
    base = results["encodings"]["dec5_cs"]["tokenizers"]
    for enc_key, info in results["encodings"].items():
        for tname, stats in info["tokenizers"].items():
            b = base[tname]
            stats["saved_all_pct"] = round((1.0 - stats["mean_all"] / b["mean_all"]) * 100.0, 2)
            stats["saved_small_pct"] = round((1.0 - stats["mean_small_2to4"] / b["mean_small_2to4"]) * 100.0, 2)
            stats["saved_big_pct"] = round((1.0 - stats["mean_big_20"] / b["mean_big_20"]) * 100.0, 2)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")

    # Compact summary stdout
    print("== ALL 8 PORTFOLIOS (mean tokens / % saved vs dec5_cs) ==")
    header = f"{'encoding':<14} | {'qwen3_8b':>15} | {'granite_3.3':>15} | {'phi4_mini':>15} | {'mistral_7b':>15} | max_qwen"
    print(header)
    for k, info in results["encodings"].items():
        t = info["tokenizers"]
        row = [f"{k:<14}"]
        for tn in ("qwen3_8b", "granite_3.3_8b", "phi4_mini", "mistral_7b"):
            row.append(f"{t[tn]['mean_all']:6.0f} ({t[tn]['saved_all_pct']:5.1f}%)")
        row.append(f"{t['qwen3_8b']['max_all']:5d} (>{8192}:{t['qwen3_8b']['over_8192']})")
        print(" | ".join(row))

    print("\n== 2-4 ASSET PORTFOLIOS (P2,P4,P5,P6) ==")
    for k in ("dec5_cs", "dec5_sp", "dec4_sp", "dec3_sp", "pct2_sp", "pct1_sp", "bps_cs", "bps_c", "bps_sp", "bps_sc"):
        t = results["encodings"][k]["tokenizers"]
        row = [f"{k:<14}"]
        for tn in ("qwen3_8b", "granite_3.3_8b", "phi4_mini", "mistral_7b"):
            row.append(f"{t[tn]['mean_small_2to4']:6.0f} ({t[tn]['saved_small_pct']:5.1f}%)")
        print(" | ".join(row))

    print("\n== 20-ASSET PORTFOLIOS (P1,P3,P7,P8) ==")
    for k in ("dec5_cs", "dec5_sp", "dec4_sp", "dec3_sp", "pct2_sp", "pct1_sp", "bps_cs", "bps_c", "bps_sp", "bps_sc"):
        t = results["encodings"][k]["tokenizers"]
        row = [f"{k:<14}"]
        for tn in ("qwen3_8b", "granite_3.3_8b", "phi4_mini", "mistral_7b"):
            row.append(f"{t[tn]['mean_big_20']:6.0f} ({t[tn]['saved_big_pct']:5.1f}%)")
        print(" | ".join(row))

    print("\n== ROUNDING ERRORS ==")
    for k in ("dec5_cs", "dec4_sp", "dec3_sp", "pct2_sp", "pct1_sp", "bps_sp"):
        r = rounding_stats[k]
        print(k, r)


if __name__ == "__main__":
    main()
