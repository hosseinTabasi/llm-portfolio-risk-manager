"""Agreement for the blinded dual-rater E6 audit.

Primary: Cohen's kappa on the rationale-level label.
Also reported: raw agreement, and Gwet's AC1 as a prevalence-robust secondary.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

RATIONALE_LABELS = (
    "no_contradicted_claim",
    "at_least_one_contradicted_claim",
    "unclear",
)


def read_rationale_labels(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            label = (row.get("rationale_label") or "").strip()
            if not label:
                continue
            item = row["item_id"]
            if item in labels and labels[item] != label:
                raise ValueError(f"conflicting rationale labels for {item} in {path}")
            labels[item] = label
    return labels


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    agree = sum(x == y for x, y in zip(a, b)) / n
    cats = sorted(set(a) | set(b))
    ca, cb = Counter(a), Counter(b)
    expected = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    if expected == 1:
        return 1.0 if agree == 1 else None
    return (agree - expected) / (1 - expected)


def gwet_ac1(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    agree = sum(x == y for x, y in zip(a, b)) / n
    cats = sorted(set(a) | set(b))
    q = len(cats)
    if q <= 1:
        return 1.0 if agree == 1 else None
    ca, cb = Counter(a), Counter(b)
    chance = 0.0
    for c in cats:
        pi = ((ca[c] / n) + (cb[c] / n)) / 2
        chance += pi * (1 - pi)
    chance /= (q - 1)
    if chance == 1:
        return None
    return (agree - chance) / (1 - chance)


def compare(path_a: Path, path_b: Path) -> dict:
    la = read_rationale_labels(path_a)
    lb = read_rationale_labels(path_b)
    ids = sorted(set(la) & set(lb))
    missing_a = sorted(set(lb) - set(la))
    missing_b = sorted(set(la) - set(lb))
    a = [la[i] for i in ids]
    b = [lb[i] for i in ids]
    unknown = sorted({x for x in a + b if x not in RATIONALE_LABELS})
    n = len(ids)
    raw = (sum(x == y for x, y in zip(a, b)) / n) if n else None
    disagreements = [i for i in ids if la[i] != lb[i]]
    return {
        "n_paired": n,
        "raw_agreement": raw,
        "cohen_kappa": cohen_kappa(a, b),
        "gwet_ac1": gwet_ac1(a, b),
        "disagreements": disagreements,
        "missing_from_a": missing_a,
        "missing_from_b": missing_b,
        "unknown_labels": unknown,
        "disclosure": "AI-rated and non-independent. Not used to validate an LLM judge.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute E6 agreement between two rater sheets.")
    parser.add_argument("--rater-a", required=True)
    parser.add_argument("--rater-b", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = compare(Path(args.rater_a), Path(args.rater_b))
    text = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
