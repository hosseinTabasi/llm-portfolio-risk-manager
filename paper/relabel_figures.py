#!/usr/bin/env python3
"""Create presentation copies of the locked scoring figures with corrected in-image titles.

Title-text-only correction recorded in protocol/DECISIONS.md (D-051).
Reads results/scoring/figures/*.pdf (never modified) and writes paper/figures_presentation/*.pdf.
Only title text and the two forest-plot placebo tick labels are changed; plotted data are untouched.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pymupdf

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
SRC = ROOT / "results" / "scoring" / "figures"
DST = PAPER / "figures_presentation"
FONTS = Path(pymupdf.__file__).resolve().parent  # placeholder, replaced below
import matplotlib
FONT_DIR = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"

# (figure, exact old text, new text, alignment) ; alignment "center" keeps the title centered,
# "right" keeps tick labels right-aligned against the axes.
EDITS = {
    "F1_architecture": [("Figure 1: Weekly Point-in-Time LLM Portfolio Risk-Manager Pipeline (Spec v2)",
                         "Weekly Point-in-Time LLM Portfolio Risk-Manager Pipeline", "center")],
    "F2_forest_vs_b6": [("Figure 2: Post-Cutoff Accuracy vs. Equal-Weight B6 (95% MBB CI & +/-5% TOST Band)",
                        "Post-Cutoff Accuracy vs. Equal-Weight B6 (95% MBB CI & +/-5% TOST Band)", "center"),
                       ("P_SHUF_single_draw_rep0", "P_SHUF (single draw)", "right"),
                       ("P_DIR_single_draw_rep0", "P_DIR (single draw)", "right")],
    "F3_leakage_bars": [("Figure 3: E2 Temporal & Entity Leakage Control (Pre/Post x Named/Anon)",
                        "E2 Temporal & Entity Leakage Control (Pre/Post x Named/Anon)", "center")],
    "F4_weight_evolution_and_reliability": [("Figure 4: Weekly Weight Evolution (M1, M2, B9) & 10-Day Drawdown Reliability (E3)",
                                            "Weekly Weight Evolution (M1, M2, B9) & 10-Day Drawdown Reliability (E3)", "center")],
    "F5_stress_responses": [("Figure 5: E4 Controlled Stress-Testing Responses (PT1-PT4)",
                             "E4 Controlled Stress-Testing Responses (PT1-PT4)", "center")],
    "F6_regimes_and_overlays": [("Figure 6: Market Regimes & Economic Value Overlays (E5)",
                                "Market Regimes & Economic Value Overlays (E5)", "center")],
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def find_line(page, text):
    hits = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            if "".join(s["text"] for s in l["spans"]) == text:
                hits.append(l)
    if len(hits) != 1:
        raise SystemExit(f"expected one occurrence of {text!r}, found {len(hits)}")
    return hits[0]


def main() -> int:
    DST.mkdir(parents=True, exist_ok=True)
    log = []
    for name, edits in EDITS.items():
        src = SRC / f"{name}.pdf"
        doc = pymupdf.open(src)
        page = doc[0]
        jobs = []
        for old, new, align in edits:
            line = find_line(page, old)
            span = line["spans"][0]
            jobs.append((old, new, align, pymupdf.Rect(line["bbox"]), span["origin"], span["font"], span["size"]))
        for old, new, align, bbox, origin, font, size in jobs:
            page.add_redact_annot(bbox + (-0.5, -0.5, 0.5, 0.5), fill=None)
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
        for old, new, align, bbox, origin, font, size in jobs:
            fname = "DejaVuSans-Bold.ttf" if "Bold" in font else "DejaVuSans.ttf"
            fontname = "dvb" if "Bold" in font else "dv"
            fobj = pymupdf.Font(fontfile=str(FONT_DIR / fname))
            width = fobj.text_length(new, fontsize=size)
            if align == "center":
                x = (bbox.x0 + bbox.x1) / 2 - width / 2
            else:
                x = bbox.x1 - width
            page.insert_text((x, origin[1]), new, fontname=fontname, fontfile=str(FONT_DIR / fname), fontsize=size, color=(0, 0, 0))
            log.append(f"{name}: {old!r} -> {new!r}")
        out = DST / f"{name}.pdf"
        doc.save(out, garbage=3, deflate=True)
        doc.close()
        log.append(f"{name}: source sha256 {sha(src)}  presentation sha256 {sha(out)}")
    print("\n".join(log))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
