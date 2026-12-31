"""Mandatory PIT & leakage tests for Spec v2 briefings (Section 10.2)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.llm.briefings_v2 import BriefingContext
from src.llm.prompts_v2 import MODEL_LEGEND, SYSTEM_PROMPT, format_m1_user_prompt, format_m2_user_prompt
from src.llm.schemas import CANDIDATES

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


def test_1_briefing_pit_invariance():
    """Perturbing prices, macro, and targets strictly after t_w (and target at t_w) changes 0 briefing features at t_w."""
    ctx1 = BriefingContext()
    f1 = ctx1.build_features("P2", "2021-06-18")

    ctx2 = BriefingContext()
    t_cut = pd.Timestamp("2021-06-18")
    ctx2.port_rets.loc[ctx2.port_rets.index > t_cut] += 0.50
    ctx2.asset_rets.loc[ctx2.asset_rets.index > t_cut] += 0.50
    ctx2.macro.loc[ctx2.macro.index > t_cut] += 99.0
    # Also perturb QL95 & Exc95 at t_cut itself (unobserved until t_cut + 1 close!)
    ctx2.ql95_by_port["P2"].loc["2021-06-18":] = 999.0
    ctx2.exc95_by_port["P2"].loc["2021-06-18":] = 1.0
    f2 = ctx2.build_features("P2", "2021-06-18")

    assert f1 == f2, "PIT leakage detected in BriefingContext.build_features!"


def test_2_addendum_1_and_2_prompt_requirements():
    """Shared system prompt carries code-matched legend; user prompts use <float> placeholders and zero B8/B9 leakage."""
    for k in CANDIDATES:
        assert f"{k}=" in MODEL_LEGEND
    assert "daily refit" in MODEL_LEGEND
    assert "squared return" in MODEL_LEGEND and "Gaussian tails" in MODEL_LEGEND
    assert "log-HAR" not in MODEL_LEGEND
    assert "QL20/QL130" in MODEL_LEGEND and "pinball loss" in MODEL_LEGEND

    m1p = format_m1_user_prompt("DUMMY_DATA")
    assert '"B1":<float>' in m1p
    assert '"B1":0.0' not in m1p

    w = {k: 1.0 / 9.0 for k in CANDIDATES}
    m2p = format_m2_user_prompt("DUMMY_DATA", w, "normal", "test", 9.0, 80.0, 80.0, 3.0)
    assert '"B1":<float>' in m2p
    assert "B9" not in m2p and "B8" not in m2p


def test_3_e2_anonymization_and_pilot_counts():
    pilot = [json.loads(l) for l in (PROC / "briefings_pilot.jsonl").read_text().splitlines() if l.strip()]
    e1 = [json.loads(l) for l in (PROC / "briefings_e1.jsonl").read_text().splitlines() if l.strip()]
    e2 = [json.loads(l) for l in (PROC / "briefings_e2.jsonl").read_text().splitlines() if l.strip()]
    assert len(pilot) == 40
    assert all("2020-01-02" <= r["decision_date"] <= "2022-05-31" for r in pilot)
    assert len(e1) == 680  # 8 ports x 85 post weeks

    # Anonymized E2 prompts must not leak tickers or calendar years 2022/2023/2025/2026
    anon_recs = [r for r in e2 if r["condition"] in ("pre_anon", "post_anon")]
    assert len(anon_recs) == 208  # 4 ports x 26 x 2
    for r in anon_recs[:10]:
        blk = r["data_block"]
        for forbidden in ("SPY", "IEF", "BTC-USD", "2022-", "2023-", "2025-", "2026-"):
            assert forbidden not in blk, f"Leaked {forbidden} in anonymized E2 briefing"


def test_5_stored_e4_pt2_zero_reversals():
    """Read STORED data/processed/briefings_e4.jsonl and assert 0/36 PT2 correlation reversals."""
    import re
    p = Path(__file__).resolve().parents[1] / "data" / "processed" / "briefings_e4.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    base_corr = {}
    pt2_rows = []
    corr_re = re.compile(r"AvgAssetCorr:\s*20d=([+-]?\d+\.\d+)")
    for r in rows:
        m = corr_re.search(r["data_block"])
        assert m is not None, f"Missing AvgAssetCorr in {r['condition']} {r['portfolio']} {r['decision_date']}"
        val = float(m.group(1))
        if r["condition"] == "R2":
            base_corr[(r["portfolio"], r["decision_date"])] = val
        elif r["condition"] == "PT2":
            pt2_rows.append((r["portfolio"], r["decision_date"], val))
    assert len(pt2_rows) == 36
    reversals = []
    for pid, dt, pt2_val in pt2_rows:
        b_val = base_corr[(pid, dt)]
        if pt2_val < b_val:
            reversals.append((pid, dt, b_val, pt2_val))
    assert reversals == [], f"PT2 reversals in stored briefings_e4.jsonl: {reversals}"
    # Explicitly check the 3 previously reversed P4 rows
    pt2_map = {(pid, dt): v for pid, dt, v in pt2_rows}
    assert pt2_map[("P4", "2025-05-09")] == 0.97
    assert pt2_map[("P4", "2025-11-21")] == 0.96
    assert pt2_map[("P4", "2026-04-17")] == 0.97
