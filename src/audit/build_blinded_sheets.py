"""Build blinded E6 rating sheets from E1 outputs.

The unblinding key is written to a separate directory. Raters receive only the
blinded sheets. Blinding is by instruction: the raters share one filesystem.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from src.audit.precheck import NUMBER_RE, evidence_precheck, numeric_precheck, package_numbers
from pathlib import Path

GROUNDING_SEED = 110715298  # configs/seeds.csv, derived seed "grounding"
DEFAULT_N = 80
SHEET_FIELDS = [
    "item_id",
    "claim_id",
    "claim_type",
    "claim_text",
    "precheck_result",
    "claim_label",
    "rationale_label",
    "note",
]
KEY_FIELDS = ["item_id", "rationale_id", "model", "system", "portfolio", "date"]


def load_e1(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def stratified_sample(rows: list[dict], n: int, seed: int = GROUNDING_SEED) -> list[dict]:
    if n <= 0:
        raise ValueError("n must be positive")
    if n > len(rows):
        raise ValueError(f"n={n} exceeds available rationales ({len(rows)})")
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((str(row["model"]), str(row["system"])), []).append(row)
    rng = random.Random(seed)
    for key in groups:
        groups[key] = sorted(groups[key], key=lambda r: str(r["rationale_id"]))
        rng.shuffle(groups[key])
    keys = sorted(groups)
    chosen: list[dict] = []
    index = {k: 0 for k in keys}
    while len(chosen) < n:
        progressed = False
        for key in keys:
            if len(chosen) >= n:
                break
            i = index[key]
            if i < len(groups[key]):
                chosen.append(groups[key][i])
                index[key] = i + 1
                progressed = True
        if not progressed:
            break
    return chosen


def opaque_id(rationale_id: str, seed: int = GROUNDING_SEED) -> str:
    digest = hashlib.sha256(f"{seed}|{rationale_id}".encode()).hexdigest()
    return "E6-" + digest[:10]


def claims_for(row: dict) -> list[dict]:
    text = str(row.get("rationale") or "")
    package = row.get("input_package") or {}
    claims = []
    for i, match in enumerate(NUMBER_RE.findall(text), start=1):
        number = float(match)
        claims.append({
            "claim_id": f"N{i}",
            "claim_type": "numeric",
            "claim_text": match,
            "precheck_result": numeric_precheck(number, package),
        })
    available = [str(x) for x in row.get("evidence_available_at_t") or []]
    known = [str(x) for x in row.get("evidence_known") or available]
    for i, eid in enumerate(row.get("evidence_ids") or [], start=1):
        claims.append({
            "claim_id": f"E{i}",
            "claim_type": "evidence",
            "claim_text": str(eid),
            "precheck_result": evidence_precheck(str(eid), available, known),
        })
    claims.append({
        "claim_id": "Q1",
        "claim_type": "qualitative",
        "claim_text": text,
        "precheck_result": "rater_judges",
    })
    return claims


def sheet_rows(sample: list[dict], seed: int, rater: str) -> list[dict]:
    items = []
    for row in sample:
        item_id = opaque_id(str(row["rationale_id"]), seed)
        for claim in claims_for(row):
            items.append({
                "item_id": item_id,
                "claim_id": claim["claim_id"],
                "claim_type": claim["claim_type"],
                "claim_text": claim["claim_text"],
                "precheck_result": claim["precheck_result"],
                "claim_label": "",
                "rationale_label": "",
                "note": "",
            })
    order = sorted({r["item_id"] for r in items})
    rng = random.Random(f"{seed}|{rater}")
    rng.shuffle(order)
    rank = {item_id: i for i, item_id in enumerate(order)}
    items.sort(key=lambda r: (rank[r["item_id"]], r["claim_id"]))
    return items


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build(e1_path: Path, out_dir: Path, key_dir: Path, n: int = DEFAULT_N, seed: int = GROUNDING_SEED) -> dict:
    if out_dir.resolve() == key_dir.resolve():
        raise ValueError("the unblinding key directory must be separate from the blinded sheets")
    rows = load_e1(e1_path)
    sample = stratified_sample(rows, n, seed)
    key_rows = []
    for row in sample:
        key_rows.append({
            "item_id": opaque_id(str(row["rationale_id"]), seed),
            "rationale_id": row["rationale_id"],
            "model": row["model"],
            "system": row["system"],
            "portfolio": row.get("portfolio", ""),
            "date": row.get("date", ""),
        })
    write_csv(out_dir / "rater_A.csv", SHEET_FIELDS, sheet_rows(sample, seed, "A"))
    write_csv(out_dir / "rater_B.csv", SHEET_FIELDS, sheet_rows(sample, seed, "B"))
    write_csv(key_dir / "unblinding_key.csv", KEY_FIELDS, key_rows)
    return {"n": len(sample), "items": [r["item_id"] for r in key_rows]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build blinded E6 sheets from E1 JSONL.")
    parser.add_argument("--e1", required=True)
    parser.add_argument("--out-dir", required=True, help="blinded sheets for the raters")
    parser.add_argument("--key-dir", required=True, help="separate directory for the unblinding key")
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="sample size; default 80. 120 is allowed if Hossein chooses it.")
    parser.add_argument("--seed", type=int, default=GROUNDING_SEED)
    args = parser.parse_args()
    result = build(Path(args.e1), Path(args.out_dir), Path(args.key_dir), args.n, args.seed)
    print(json.dumps({"n": result["n"]}))


if __name__ == "__main__":
    main()
