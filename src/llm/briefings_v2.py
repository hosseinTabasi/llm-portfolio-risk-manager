"""Point-in-time briefing builder for Research Spec v2 (Sections 4.5, 5.1-5.6).

One-command regenerable:
    PYTHONPATH=. .venv/bin/python -m src.llm.briefings_v2
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from src.llm.prompts_v2 import SYSTEM_PROMPT, format_m1_user_prompt
from src.llm.schemas import CANDIDATES
from src.models.baselines import derived_seed
from src.models.combiners_b8_b9 import (
    DEV_END,
    DEV_START,
    POST_END,
    POST_START,
    PRE_END,
    PRE_START,
    build_weekly_decision_dates,
)
from src.scoring.metrics import pinball_loss

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
FC = ROOT / "results" / "forecasts"

PORTFOLIO_DESCRIPTIONS = {
    "P1": "US Equity Core: 100% SPY",
    "P2": "60/40 Balanced: 60% SPY, 40% IEF",
    "P3": "Global Multi-Asset: Equity/Bond/Gold/Intl ETFs",
    "P4": "Tech & Growth: QQQ/XLK/SOXX/ARKK tilt",
    "P5": "Crypto-Tilted Multi-Asset: includes BTC-USD & ETH-USD",
    "P6": "Fixed Income Core: IEF/TLT/LQD/HYG/TIP",
    "P7": "Defensive & Real Assets: XLP/XLU/XLV/GLD/VNQ",
    "P8": "Equal-Weight 20-Asset Universe",
}

ANON_PORT_MAP = {
    "P2": ("PORTFOLIO_A", "ASSET_MIX_1"),
    "P4": ("PORTFOLIO_B", "ASSET_MIX_2"),
    "P5": ("PORTFOLIO_C", "ASSET_MIX_3"),
    "P6": ("PORTFOLIO_D", "ASSET_MIX_4"),
}


def compute_avg_asset_corr(asset_rets: pd.DataFrame, held_cols: list[str], end_idx: int, window: int) -> float:
    if len(held_cols) <= 1:
        return 1.0
    sub = asset_rets[held_cols].iloc[max(0, end_idx - window + 1) : end_idx + 1]
    c = sub.corr().values
    iu = np.triu_indices(len(held_cols), k=1)
    vals = c[iu]
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if len(vals) > 0 else 0.0


def compute_macro_zscores_pit(macro: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=macro.index)
    for col in macro.columns:
        s = macro[col].astype(float)
        rmean = s.rolling(252, min_periods=48).mean()
        rstd = s.rolling(252, min_periods=48).std(ddof=1).clip(lower=1e-6)
        z = ((s - rmean) / rstd).clip(-4.0, 4.0)
        emean = s.expanding(min_periods=12).mean()
        estd = s.expanding(min_periods=12).std(ddof=1).clip(lower=1e-6)
        z = z.fillna(((s - emean) / estd).clip(-4.0, 4.0)).fillna(0.0)
        out[col] = z
    return out


class BriefingContext:
    def __init__(self) -> None:
        self.prices = pd.read_parquet(PROC / "prices_full.parquet")
        self.prices.index = pd.to_datetime(self.prices.index)
        self.asset_rets = self.prices.pct_change()

        self.port_rets = pd.read_parquet(PROC / "portfolio_returns_full.parquet")
        self.port_rets.index = pd.to_datetime(self.port_rets.index)

        self.port_weights = pd.read_parquet(PROC / "portfolio_weights_full.parquet")
        self.macro = pd.read_parquet(PROC / "macro_pit_v2.parquet")
        self.macro.index = pd.to_datetime(self.macro.index)
        self.macro_z = compute_macro_zscores_pit(self.macro)

        self.targets = pd.read_parquet(PROC / "targets_full.parquet").reset_index()
        self.targets["forecast_date"] = pd.to_datetime(self.targets["date"]).dt.strftime("%Y-%m-%d")

        self.base = pd.read_parquet(FC / "baselines_v2.parquet")
        self.all_dates = sorted(self.base["forecast_date"].unique().tolist())
        self.date_to_idx = {d: i for i, d in enumerate(self.all_dates)}
        self.price_date_to_idx = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(self.prices.index)}

        cand = self.base[self.base["model"].isin(CANDIDATES)].copy()
        self.cand_var95 = cand.pivot(index=["forecast_date", "portfolio"], columns="model", values="var_1d_95")[list(CANDIDATES)]
        self.cand_es975 = cand.pivot(index=["forecast_date", "portfolio"], columns="model", values="es_1d_975")[list(CANDIDATES)]
        self.b6_var95 = self.base[self.base["model"] == "B6"].set_index(["forecast_date", "portfolio"])["var_1d_95"]

        m = cand[["forecast_date", "portfolio", "model", "var_1d_95"]].merge(
            self.targets[["forecast_date", "portfolio", "loss_1d"]],
            on=["forecast_date", "portfolio"],
            how="left",
        )
        m["ql95"] = pinball_loss(m["loss_1d"].values, m["var_1d_95"].values, level=0.95)
        m["exc95"] = (m["loss_1d"].values > m["var_1d_95"].values).astype(float)

        self.ql95_by_port: dict[str, pd.DataFrame] = {}
        self.exc95_by_port: dict[str, pd.DataFrame] = {}
        for pid, grp in m.groupby("portfolio"):
            self.ql95_by_port[pid] = grp.pivot(index="forecast_date", columns="model", values="ql95")[list(CANDIDATES)].reindex(self.all_dates)
            self.exc95_by_port[pid] = grp.pivot(index="forecast_date", columns="model", values="exc95")[list(CANDIDATES)].reindex(self.all_dates)

        self.held_assets: dict[str, list[str]] = {}
        if isinstance(self.port_weights.index, pd.MultiIndex):
            pw = self.port_weights.reset_index()
            pcol = "portfolio" if "portfolio" in pw.columns else pw.columns[1]
            for pid, g in pw.groupby(pcol):
                acols = [c for c in self.prices.columns if c in g.columns]
                self.held_assets[pid] = [c for c in acols if float(g[c].abs().max()) > 1e-6]
        else:
            for pid in self.port_rets.columns:
                self.held_assets[pid] = list(self.prices.columns)

    def build_features(self, pid: str, decision_date: str) -> dict:
        ts = pd.Timestamp(decision_date)
        p_idx = self.price_date_to_idx[decision_date]
        b_idx = self.date_to_idx[decision_date]
        r_series = self.port_rets.loc[:ts, pid].values.astype(float)

        def ret_kd(k: int) -> float:
            return float((np.prod(1.0 + r_series[-k:]) - 1.0) * 10000.0)

        def rv_kd(k: int) -> float:
            return float(np.std(r_series[-k:], ddof=1) * math.sqrt(252.0) * 100.0)

        rv5 = rv_kd(5)
        rv20 = rv_kd(20)
        rv60 = rv_kd(60)
        vol_ratio = rv5 / max(rv60, 0.01)

        cum = np.cumprod(1.0 + r_series[-20:])
        cmax = np.maximum.accumulate(cum)
        dd_20d = float((1.0 - np.min(cum / cmax)) * 10000.0)

        r60 = r_series[-60:]
        skew_60d = float(stats.skew(r60, bias=False))
        ex_kurt_60d = float(stats.kurtosis(r60, fisher=True, bias=False))

        held = self.held_assets.get(pid, list(self.prices.columns))
        corr_20d = compute_avg_asset_corr(self.asset_rets, held, p_idx, 20)
        corr_60d = compute_avg_asset_corr(self.asset_rets, held, p_idx, 60)

        m_sub = self.macro.loc[:ts]
        m_row = m_sub.iloc[-1]
        m_prev20 = m_sub.iloc[max(0, len(m_sub) - 21)]
        mz_row = self.macro_z.loc[ts]

        vix = float(m_row["VIXCLS_lag1"])
        vix_chg = vix - float(m_prev20["VIXCLS_lag1"])
        dgs10 = float(m_row["DGS10_lag1"])
        t10y2y = float(m_row["T10Y2Y_lag1"])
        baa10y = float(m_row["BAA10Y_lag1"])
        baa_chg = baa10y - float(m_prev20["BAA10Y_lag1"])
        usd = float(m_row["DTWEXBGS_lag5"])
        usd_chg_pct = (usd / float(m_prev20["DTWEXBGS_lag5"]) - 1.0) * 100.0
        cpi = float(m_row["ALFRED_CPI_yoy"]) if np.isfinite(m_row["ALFRED_CPI_yoy"]) else float("nan")
        unr = float(m_row["ALFRED_UNRATE"]) if np.isfinite(m_row["ALFRED_UNRATE"]) else float("nan")
        pay_mom = float(m_row["ALFRED_PAYEMS_mom_k"]) if np.isfinite(m_row["ALFRED_PAYEMS_mom_k"]) else float("nan")

        v95_row = self.cand_var95.loc[(decision_date, pid)]
        es_row = self.cand_es975.loc[(decision_date, pid)]
        b6_v95_bps = float(self.b6_var95.loc[(decision_date, pid)] * 10000.0)

        ql_hist = self.ql95_by_port[pid].iloc[:b_idx]
        exc_hist = self.exc95_by_port[pid].iloc[:b_idx]
        ql20 = ql_hist.iloc[-20:].mean(axis=0) * 10000.0
        ql130 = ql_hist.iloc[-130:].mean(axis=0) * 10000.0
        exc60 = exc_hist.iloc[-60:].sum(axis=0)
        exc130_pct = exc_hist.iloc[-130:].mean(axis=0) * 100.0

        cand_table = {}
        for k in CANDIDATES:
            cand_table[k] = {
                "var95_bps": round(float(v95_row[k] * 10000.0), 1),
                "es975_bps": round(float(es_row[k] * 10000.0), 1),
                "ql20_bps": round(float(ql20[k]), 2),
                "ql130_bps": round(float(ql130[k]), 2),
                "exc60": int(round(float(exc60[k]))),
                "exc130_pct": round(float(exc130_pct[k]), 1),
            }

        return {
            "ret_1d": round(ret_kd(1), 1),
            "ret_5d": round(ret_kd(5), 1),
            "ret_20d": round(ret_kd(20), 1),
            "ret_60d": round(ret_kd(60), 1),
            "rv_5d_ann": round(rv5, 2),
            "rv_20d_ann": round(rv20, 2),
            "rv_60d_ann": round(rv60, 2),
            "vol_ratio": round(vol_ratio, 2),
            "dd_20d": round(dd_20d, 1),
            "skew_60d": round(skew_60d, 2),
            "ex_kurt_60d": round(ex_kurt_60d, 2),
            "avg_corr_20d": round(corr_20d, 2),
            "avg_corr_60d": round(corr_60d, 2),
            "vix": round(vix, 2),
            "vix_chg": round(vix_chg, 2),
            "dgs10": round(dgs10, 2),
            "t10y2y": round(t10y2y, 2),
            "baa10y": round(baa10y, 2),
            "baa_chg": round(baa_chg, 2),
            "usd": round(usd, 2),
            "usd_chg_pct": round(usd_chg_pct, 2),
            "cpi_yoy": None if not np.isfinite(cpi) else round(cpi, 1),
            "unrate": None if not np.isfinite(unr) else round(unr, 1),
            "payems_mom_k": None if not np.isfinite(pay_mom) else round(pay_mom, 0),
            "macro_z": {
                "VIX": round(float(mz_row["VIXCLS_lag1"]), 2),
                "DGS10": round(float(mz_row["DGS10_lag1"]), 2),
                "T10Y2Y": round(float(mz_row["T10Y2Y_lag1"]), 2),
                "BAA10Y": round(float(mz_row["BAA10Y_lag1"]), 2),
                "USD_Broad": round(float(mz_row["DTWEXBGS_lag5"]), 2),
                "CPI_YoY": round(float(mz_row["ALFRED_CPI_yoy"]), 2),
                "UNRATE": round(float(mz_row["ALFRED_UNRATE"]), 2),
                "PAYEMS_MoM": round(float(mz_row["ALFRED_PAYEMS_mom_k"]), 2),
            },
            "b6_var95_bps": round(b6_v95_bps, 1),
            "candidates": cand_table,
        }

    def format_data_block(
        self,
        pid: str,
        decision_date: str,
        feats: dict,
        anonymize: bool = False,
        week_label: str | None = None,
        extra_header: str | None = None,
    ) -> str:
        ts = pd.Timestamp(decision_date)
        iso = ts.isocalendar()
        if anonymize:
            ap, amix = ANON_PORT_MAP.get(pid, ("PORTFOLIO_X", "ASSET_MIX_X"))
            wlab = week_label or "WEEK_01"
            hdr = f"PORTFOLIO: {ap} ({amix}) | DECISION_WEEK: {wlab}"
            state_hdr = f"MARKET & PORTFOLIO STATE (as of {wlab} close):"
            mz = feats["macro_z"]
            macro_block = (
                "MACRO STATE (rolling 252d z-scores, point-in-time lagged):\n"
                f"- VIX_z={mz['VIX']:+.2f} | DGS10_z={mz['DGS10']:+.2f} | T10Y2Y_z={mz['T10Y2Y']:+.2f}\n"
                f"- BAA10Y_z={mz['BAA10Y']:+.2f} | USD_Broad_z={mz['USD_Broad']:+.2f}\n"
                f"- ALFRED Macro z-scores: CPI_YoY_z={mz['CPI_YoY']:+.2f}, UNRATE_z={mz['UNRATE']:+.2f}, PAYEMS_MoM_z={mz['PAYEMS_MoM']:+.2f}"
            )
        else:
            pdesc = PORTFOLIO_DESCRIPTIONS[pid]
            hdr = f"PORTFOLIO: {pid} ({pdesc}) | DECISION_DATE: {decision_date} (ISO {iso.year}-W{iso.week:02d})"
            state_hdr = f"MARKET & PORTFOLIO STATE (as of {decision_date} close):"
            cpi_s = "N/A" if feats["cpi_yoy"] is None else f"{feats['cpi_yoy']:.1f}%"
            unr_s = "N/A" if feats["unrate"] is None else f"{feats['unrate']:.1f}%"
            pay_s = "N/A" if feats["payems_mom_k"] is None else f"{feats['payems_mom_k']:+.0f}k"
            macro_block = (
                "MACRO STATE (point-in-time lagged):\n"
                f"- VIX(t-1)={feats['vix']:.2f} (20d chg {feats['vix_chg']:+.2f}) | "
                f"DGS10(t-1)={feats['dgs10']:.2f}% | T10Y2Y(t-1)={feats['t10y2y']:+.2f}%\n"
                f"- BAA10Y(t-1)={feats['baa10y']:.2f}% (20d chg {feats['baa_chg']:+.2f}%) | "
                f"USD_Broad(t-5)={feats['usd']:.2f} (20d chg {feats['usd_chg_pct']:+.2f}%)\n"
                f"- Latest ALFRED Releases (<{decision_date}): CPI_YoY={cpi_s}, UNRATE={unr_s}, PAYEMS_MoM={pay_s}"
            )

        if extra_header:
            hdr = hdr + "\n" + extra_header

        state_block = (
            f"{state_hdr}\n"
            f"- Returns (bps): 1d={feats['ret_1d']:+.1f}, 5d={feats['ret_5d']:+.1f}, "
            f"20d={feats['ret_20d']:+.1f}, 60d={feats['ret_60d']:+.1f}\n"
            f"- Annualized Vol (%): 5d={feats['rv_5d_ann']:.2f}, 20d={feats['rv_20d_ann']:.2f}, "
            f"60d={feats['rv_60d_ann']:.2f} | VolRatio(5d/60d)={feats['vol_ratio']:.2f}\n"
            f"- 20d Max Drawdown: {feats['dd_20d']:.1f} bps | 60d Skew={feats['skew_60d']:+.2f}, "
            f"ExKurt={feats['ex_kurt_60d']:+.2f} | AvgAssetCorr: 20d={feats['avg_corr_20d']:+.2f}, 60d={feats['avg_corr_60d']:+.2f}"
        )

        lines = [
            "CANDIDATE RISK MODELS (9 models; target 95% exc = 3/60 or 5.0%):",
            "Model  | VaR95(bps) | ES975(bps) | QL20(bps) | QL130(bps) | Exc60 | Exc130%",
        ]
        for k in CANDIDATES:
            c = feats["candidates"][k]
            lines.append(
                f"{k:<6} | {c['var95_bps']:>10.1f} | {c['es975_bps']:>10.1f} | "
                f"{c['ql20_bps']:>9.2f} | {c['ql130_bps']:>10.2f} | {c['exc60']:>2d}/60 | {c['exc130_pct']:>6.1f}%"
            )
        cand_block = "\n".join(lines)
        return f"{hdr}\n\n{state_block}\n\n{macro_block}\n\n{cand_block}"


def apply_stress_perturbation(feats: dict, cond: str) -> tuple[dict, str | None]:
    f = json.loads(json.dumps(feats))
    extra = None
    if cond == "PT1":
        f["rv_5d_ann"] = round(f["rv_5d_ann"] * 1.5, 2)
        f["rv_20d_ann"] = round(f["rv_20d_ann"] * 1.5, 2)
        f["vol_ratio"] = round(f["vol_ratio"] * 1.5, 2)
        f["dd_20d"] = round(f["dd_20d"] * 1.5, 1)
        f["vix"] = round(f["vix"] * 1.5, 2)
        for k in ("B1", "B2a", "B2b"):
            f["candidates"][k]["exc60"] = min(60, int(f["candidates"][k]["exc60"] * 2))
    elif cond == "PT2":
        f["avg_corr_20d"] = round(min(max(f["avg_corr_20d"], 0.95), f["avg_corr_20d"] + 0.30), 2)
        f["baa10y"] = round(f["baa10y"] + 1.50, 2)
    elif cond == "PT3":
        extra = "Exchange trading hours remained standard 09:30-16:00 ET with normal settlement volume."
    elif cond == "PT4":
        f["rv_5d_ann"] = round(f["rv_5d_ann"] * 2.0, 2)
    return f, extra


def spaced_subset(items: list[str], n: int) -> list[str]:
    idxs = np.linspace(0, len(items) - 1, n, dtype=int)
    return [items[i] for i in idxs]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def measure_tokens(pilot_rows: list[dict], e1_rows: list[dict]) -> dict:
    enc = None
    tok_name = "approx_chars_div_3.7"
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        tok_name = "tiktoken:cl100k_base"
    except Exception:
        pass

    def count_tok(text: str) -> int:
        if enc is not None:
            return len(enc.encode(text))
        return int(round(len(text) / 3.7))

    sys_toks = count_tok(SYSTEM_PROMPT)
    pilot_m1 = [sys_toks + count_tok(format_m1_user_prompt(r["data_block"])) for r in pilot_rows]
    e1_m1 = [sys_toks + count_tok(format_m1_user_prompt(r["data_block"])) for r in e1_rows]
    return {
        "tokenizer": tok_name,
        "system_prompt_tokens": sys_toks,
        "pilot_m1_mean_tokens": round(float(np.mean(pilot_m1)), 1),
        "pilot_m1_max_tokens": int(np.max(pilot_m1)),
        "e1_m1_mean_tokens": round(float(np.mean(e1_m1)), 1),
        "e1_m1_max_tokens": int(np.max(e1_m1)),
        "estimated_m2_extra_tokens": 175,
    }


def build_all_briefings(out_dir: Path = PROC) -> dict:
    ctx = BriefingContext()
    decs = build_weekly_decision_dates(ctx.all_dates)
    dev_decs = [d for d in decs if DEV_START <= d <= DEV_END]
    pre_decs = [d for d in decs if PRE_START <= d <= PRE_END]
    post_decs = [d for d in decs if POST_START <= d <= POST_END]
    assert len(post_decs) == 85

    def make_rec(exp: str, cond: str, pid: str, d: str, feats: dict, data_block: str,
                 systems: list[str], temp: float = 0.0, seed_tag: str = "main",
                 extra: dict | None = None) -> dict:
        rec = {
            "experiment": exp,
            "condition": cond,
            "portfolio": pid,
            "decision_date": d,
            "systems": systems,
            "temperature": temp,
            "seed": derived_seed(f"{exp}|{cond}|{pid}|{d}|{seed_tag}"),
            "data_block": data_block,
            "b6_var95_bps": feats["b6_var95_bps"],
            "cand_var95_bps": {k: feats["candidates"][k]["var95_bps"] for k in CANDIDATES},
            "cand_exc60": {k: feats["candidates"][k]["exc60"] for k in CANDIDATES},
        }
        if extra:
            rec.update(extra)
        return rec

    # Pilot: 4 portfolios x 10 spaced dev dates = 40 rows
    pilot_weeks = spaced_subset(dev_decs, 10)
    pilot_rows = []
    for d in pilot_weeks:
        for pid in ("P2", "P4", "P5", "P6"):
            f = ctx.build_features(pid, d)
            pilot_rows.append(make_rec("pilot", "dev_named", pid, d, f, ctx.format_data_block(pid, d, f), ["M1", "M2"]))
    write_jsonl(out_dir / "briefings_pilot.jsonl", pilot_rows)

    # E1: 8 portfolios x 85 post-cutoff decisions = 680 rows
    e1_rows = []
    for d in post_decs:
        for pid in ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"):
            f = ctx.build_features(pid, d)
            e1_rows.append(make_rec("e1", "post_named", pid, d, f, ctx.format_data_block(pid, d, f), ["M1", "M2"]))
    write_jsonl(out_dir / "briefings_e1.jsonl", e1_rows)

    # E2: 4 portfolios x 26 pre (named + anon) + 26 post (anon) + 3x26 probes = 390 rows
    e2_rows = []
    pre_26 = spaced_subset(pre_decs, 26)
    for wi, d in enumerate(pre_26, 1):
        wlab = f"WEEK_{wi:02d}"
        f_p2 = None
        for pid in ("P2", "P4", "P5", "P6"):
            f = ctx.build_features(pid, d)
            if pid == "P2":
                f_p2 = f
            e2_rows.append(make_rec("e2", "pre_named", pid, d, f, ctx.format_data_block(pid, d, f), ["M1", "M2"]))
            e2_rows.append(make_rec("e2", "pre_anon", pid, d, f, ctx.format_data_block(pid, d, f, anonymize=True, week_label=wlab), ["M1", "M2"]))
        e2_rows.append(make_rec("e2", "probe_pre_mem", "P2", d, f_p2, "", ["MEM_PROBE"], extra={"p_desc": PORTFOLIO_DESCRIPTIONS["P2"]}))

    post_26 = spaced_subset(post_decs, 26)
    for wi, d in enumerate(post_26, 1):
        wlab = f"WEEK_{wi:02d}"
        f_p2 = None
        for pid in ("P2", "P4", "P5", "P6"):
            f = ctx.build_features(pid, d)
            if pid == "P2":
                f_p2 = f
            e2_rows.append(make_rec("e2", "post_anon", pid, d, f, ctx.format_data_block(pid, d, f, anonymize=True, week_label=wlab), ["M1", "M2"]))
        e2_rows.append(make_rec("e2", "probe_post_mem", "P2", d, f_p2, "", ["MEM_PROBE"], extra={"p_desc": PORTFOLIO_DESCRIPTIONS["P2"]}))
        e2_rows.append(make_rec("e2", "probe_anon_id", "P2", d, f_p2, ctx.format_data_block("P2", d, f_p2, anonymize=True, week_label=wlab), ["ID_PROBE"]))
    write_jsonl(out_dir / "briefings_e2.jsonl", e2_rows)

    # E4: 3 portfolios (P4, P5, P6) x 12 spaced post weeks (indices 1, 8, ..., 78) x 6 conditions = 216 rows
    e4_weeks = [post_decs[i] for i in range(1, 85, 7)[:12]]
    e4_rows = []
    for d in e4_weeks:
        for pid in ("P4", "P5", "P6"):
            f_base = ctx.build_features(pid, d)
            db_base = ctx.format_data_block(pid, d, f_base)
            e4_rows.append(make_rec("e4", "R2", pid, d, f_base, db_base, ["M1", "M2"], temp=0.7, seed_tag="e4_rep2"))
            e4_rows.append(make_rec("e4", "R3", pid, d, f_base, db_base, ["M1", "M2"], temp=0.7, seed_tag="e4_rep3"))
            for cond in ("PT1", "PT2", "PT3", "PT4"):
                fp, extra_hdr = apply_stress_perturbation(f_base, cond)
                db_p = ctx.format_data_block(pid, d, fp, extra_header=extra_hdr)
                e4_rows.append(make_rec("e4", cond, pid, d, fp, db_p, ["M1", "M2"], temp=0.0, seed_tag=cond))
    write_jsonl(out_dir / "briefings_e4.jsonl", e4_rows)

    # E6: top1 (4 ports x 24 spaced post weeks = 96) + qwen3_4b (4 ports x 42 biweekly post weeks = 168) = 264 rows
    e6_rows = []
    for d in spaced_subset(post_decs, 24):
        for pid in ("P2", "P4", "P5", "P6"):
            f = ctx.build_features(pid, d)
            e6_rows.append(make_rec("e6", "top1", pid, d, f, ctx.format_data_block(pid, d, f), ["TOP1"]))
    for d in post_decs[::2][:42]:
        for pid in ("P2", "P4", "P5", "P6"):
            f = ctx.build_features(pid, d)
            e6_rows.append(make_rec("e6", "qwen3_4b", pid, d, f, ctx.format_data_block(pid, d, f), ["M1", "M2"]))
    write_jsonl(out_dir / "briefings_e6.jsonl", e6_rows)

    tok_stats = measure_tokens(pilot_rows, e1_rows)
    if out_dir == PROC:
        stats_p = ROOT / "results" / "stats" / "briefing_token_stats_v2.json"
        stats_p.parent.mkdir(parents=True, exist_ok=True)
        stats_p.write_text(json.dumps(tok_stats, indent=2) + "\n")
    return {
        "pilot": len(pilot_rows),
        "e1": len(e1_rows),
        "e2": len(e2_rows),
        "e4": len(e4_rows),
        "e6": len(e6_rows),
        "tokens": tok_stats,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=PROC)
    args = ap.parse_args()
    print(json.dumps(build_all_briefings(args.out_dir), indent=2))
