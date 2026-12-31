"""Automated numeric grounding check for LLM rationales (Spec v2 Section 12.4)."""
from __future__ import annotations

import re

NUM_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?%?")
MODEL_RE = re.compile(r"\b(B1|B2a|B2b|B3|B4a|B4b|B5|B_HAR|B7_QR|B6)\b")


def check_rationale_grounding(rationale: str, briefing_text: str, rel_tol: float = 0.02) -> dict:
    """Verify every number cited in rationale matches a figure in the PIT briefing."""
    brief_nums = [float(x.rstrip("%")) for x in NUM_RE.findall(briefing_text)]
    cited_nums = [float(x.rstrip("%")) for x in NUM_RE.findall(rationale)]
    unmatched = []
    for c in cited_nums:
        if any(abs(c - b) <= max(0.15, rel_tol * abs(b)) for b in brief_nums):
            continue
        unmatched.append(c)
    cited_models = sorted(set(MODEL_RE.findall(rationale)))
    return {
        "n_nums_cited": len(cited_nums),
        "n_unmatched": len(unmatched),
        "zero_contradictions": len(unmatched) == 0,
        "cites_ge2_figures": len(cited_nums) >= 2,
        "n_models_cited": len(cited_models),
    }
