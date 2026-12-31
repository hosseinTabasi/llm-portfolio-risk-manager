"""Standalone builder for the 60-item blinded E3 rationale audit (PROTOCOL_v2 Sec. 5.3).

Runnable from E1 outputs alone (accepts single file, multiple per-model Kaggle files, directory, or glob):
    PYTHONPATH=. python -m src.scoring.build_blinded_audit_v2 \
        --e1 /path/to/results/e1_qwen3-8b.jsonl /path/to/results/e1_granite-3.3-8b.jsonl /path/to/results/e1_phi-4-mini.jsonl \
        --briefings-dir data/processed --out-dir /scratch/audit

Stratification: 60 items over the 6 (model x system) strata of the 3 main LLMs x {M1, M2}
= 10 per stratum (the spec's parenthetical "5 per model x system" sums to 30; see DECISIONS.md).
Writes audit_blinded/rater_A.csv, audit_blinded/rater_B.csv (independently shuffled, no model/system/
portfolio/date identifiers) and audit_key/unblinding_key.csv in a separate directory.
Round 2: add --round2 to write only rater_A_v2.csv and rater_B_v2.csv, with the item's
final normalized weights and Effective_N, plus the verified proposal reviewed by each critic.
Optional: --ratings-a/--ratings-b compute Cohen's kappa (non-independent dual-AI audit).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import tempfile
from pathlib import Path
from typing import Any

from src.scoring.protocol_extras_v2 import load_jsonl_inputs

MAIN_MODELS = ["qwen3-8b", "granite-3.3-8b", "phi-4-mini"]
GROUNDING_SEED = 110715298
SHEET_FIELDS = ["item_id", "case_label", "briefing_context", "rationale_text", "critique_text", "grounding_label", "note"]
KEY_FIELDS = ["item_id", "call_id", "model_key", "system", "portfolio", "decision_date", "status"]
LABELS = {"fully_grounded", "partially_grounded", "unsupported"}


def _redact(text: str) -> str:
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "[DATE]", text or "")
    text = re.sub(r"\b\d{4}-W\d{2}\b", "[WEEK]", text)
    text = re.sub(r"\b(qwen3-8b|granite-3\.3-8b|phi-4-mini|qwen3-4b|Qwen|Granite|Phi)\b", "[MODEL]", text, flags=re.I)
    text = re.sub(r"\bP[1-8]\b", "[PORTFOLIO]", text)
    return text


def _redact_briefing(data_block: str) -> str:
    if not data_block:
        return ""
    lines = data_block.splitlines()
    # Strip header line carrying portfolio name/tickers and decision date
    if lines and lines[0].startswith("PORTFOLIO:"):
        lines = lines[1:]
    return _redact("\n".join(lines).strip())


def build_blinded_sheets(
    e1_records: list[dict[str, Any]],
    blinded_dir: Path,
    key_dir: Path,
    n_total: int = 60,
    seed: int = GROUNDING_SEED,
    briefings_by_key: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if Path(blinded_dir).resolve() == Path(key_dir).resolve():
        raise ValueError("key_dir must be separate from blinded_dir")
    blinded_dir = Path(blinded_dir)
    key_dir = Path(key_dir)
    blinded_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)

    strata: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in e1_records:
        if r.get("model_key") in MAIN_MODELS and r.get("system") in ("M1", "M2") and (r.get("rationale") or r.get("critique")):
            strata.setdefault((str(r["model_key"]), str(r["system"])), []).append(r)
    keys = sorted(strata)
    if not keys:
        raise ValueError("no E1 M1/M2 records with rationale/critique found")
    per = n_total // len(keys)
    extra = n_total - per * len(keys)
    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for i, k in enumerate(keys):
        rows = sorted(strata[k], key=lambda x: (str(x["portfolio"]), str(x["decision_date"])))
        rng.shuffle(rows)
        take = per + (1 if i < extra else 0)
        chosen.extend(rows[:take])
        counts[f"{k[0]}|{k[1]}"] = min(take, len(rows))

    items, key_rows = [], []
    bmap = briefings_by_key or {}
    for r in chosen:
        cid = r.get("call_id") or f"{r.get('experiment', 'e1')}|{r['model_key']}|{r['system']}|{r.get('condition', '')}|{r['portfolio']}|{r['decision_date']}"
        item_id = "E3-" + hashlib.sha256(f"{seed}|{cid}".encode()).hexdigest()[:10]
        key_rows.append({
            "item_id": item_id, "call_id": cid, "model_key": r["model_key"], "system": r["system"],
            "portfolio": r["portfolio"], "decision_date": r["decision_date"], "status": r.get("status"),
        })
        b = bmap.get((str(r["portfolio"]), str(r["decision_date"])))
        ctx = _redact_briefing(b["data_block"]) if (b and b.get("data_block")) else ""
        items.append({
            "item_id": item_id,
            "case_label": "",
            "briefing_context": ctx,
            "rationale_text": _redact(str(r.get("rationale") or "")),
            "critique_text": _redact(str(r.get("critique") or "")),
            "grounding_label": "",
            "note": "",
        })

    for rater, salt in (("rater_A", 1), ("rater_B", 2)):
        rows = [dict(x) for x in items]
        random.Random(seed + salt).shuffle(rows)
        for j, row in enumerate(rows):
            row["case_label"] = f"CASE_{j + 1:03d}"
        with (blinded_dir / f"{rater}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
            w.writeheader()
            w.writerows(rows)
    with (key_dir / "unblinding_key.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=KEY_FIELDS)
        w.writeheader()
        w.writerows(key_rows)
    return {"n_items": len(chosen), "per_stratum": counts, "blinded_dir": str(blinded_dir), "key_dir": str(key_dir),
            "disclosure": "non-independent dual-AI audit"}


def _call_id(r: dict[str, Any]) -> str:
    return str(r.get("call_id") or f"{r.get('experiment', 'e1')}|{r['model_key']}|{r['system']}|{r.get('condition', '')}|{r['portfolio']}|{r['decision_date']}")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _index_records(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in records:
        if r.get("model_key") in MAIN_MODELS and r.get("system") in ("M1", "M2"):
            cid = _call_id(r)
            if cid in out:
                raise ValueError(f"duplicate call record: {cid}")
            out[cid] = r
    return out


def round2_weight_context(
    r: dict[str, Any],
    records_by_id: dict[str, dict[str, Any]],
    briefings_by_key: dict[tuple[str, str], dict[str, Any]],
) -> str:
    """Return neutral, blinded weight information; fail if a critic prompt cannot be reproduced."""
    from src.llm.prompts_v2 import SYSTEM_PROMPT, format_m2_user_prompt
    from src.llm.runner_v2 import compute_m1_diagnostics, prompt_sha256
    from src.llm.schemas import CANDIDATES
    from src.llm.validator import EQUAL_WEIGHTS

    cid = _call_id(r)
    b = briefings_by_key.get((str(r["portfolio"]), str(r["decision_date"])))
    if not b or not b.get("data_block"):
        raise ValueError(f"missing briefing for {cid}")
    w = r.get("weights")
    fallback_final = not w and r.get("status") == "imputed"
    if fallback_final:
        w = dict(EQUAL_WEIGHTS)
    if not w or set(w) != set(CANDIDATES):
        raise ValueError(f"missing or invalid final weights for {cid}")
    vals = [float(w[k]) for k in CANDIDATES]
    if any(not math.isfinite(v) or v < 0 for v in vals) or not math.isclose(sum(vals), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"final weights are not normalized for {cid}")
    eff, _, _ = compute_m1_diagnostics(b, w)
    lines = ["FINAL WEIGHTS OF THIS ITEM (normalized):"]
    if fallback_final:
        lines.append("- NOTE: These are fallback equal weights.")
    lines.append("- Weights: " + json.dumps({k: round(float(w[k]), 4) for k in CANDIDATES}, separators=(",", ":")))
    lines.append(f"- Effective_N={eff:.2f} (1.0=single, 9.0=equal)")

    if r.get("system") == "M2":
        m1_cid = (
            f"{r.get('experiment', 'e1')}|{r['model_key']}|M1|"
            f"{r.get('condition', '')}|{r['portfolio']}|{r['decision_date']}"
        )
        m1 = records_by_id.get(m1_cid)
        if m1 is None:
            raise ValueError(f"missing proposal record for {cid}")
        for field in ("experiment", "model_key", "condition", "portfolio", "decision_date"):
            if m1.get(field) != r.get(field):
                raise ValueError(f"proposal record does not match {cid} on {field}")
        if m1.get("system") != "M1":
            raise ValueError(f"wrong proposal record type for {cid}")
        # Same handoff rules as src.llm.runner_v2.run_briefings.
        imputed = m1.get("status") == "imputed"
        w1 = m1.get("weights") or dict(EQUAL_WEIGHTS)
        reg1 = m1.get("regime") or (m1.get("parsed_json") or {}).get("regime") or "normal"
        rat1 = (m1.get("rationale") or (m1.get("parsed_json") or {}).get("rationale")
                or "M1 imputed to equal-weight B6.")
        e1, v1, x1 = compute_m1_diagnostics(b, w1)
        prompt = format_m2_user_prompt(
            b["data_block"], w1, reg1, rat1, e1, v1, float(b["b6_var95_bps"]), x1, m1_imputed=imputed
        )
        if prompt_sha256(SYSTEM_PROMPT, prompt) != r.get("prompt_sha256"):
            raise ValueError(f"reconstructed critic prompt hash mismatch for {cid}")
        # Extract from the verified prompt, before the rationale (which is free text).
        tail = prompt[len(b["data_block"]):]
        wm = re.search(r"\nPROPOSED WEIGHTS FROM STEP-1 MANAGER \(M1\):\n- Weights: (\{[^\n]*\})\n- Regime: ", tail)
        dm = re.search(r'\n- Diagnostics: Effective_N=([0-9.]+) \(1\.0=single, 9\.0=equal\) \| ', tail)
        if not wm or not dm:
            raise ValueError(f"could not extract proposal weights for {cid}")
        lines += [
            "",
            "PROPOSAL REVIEWED BY THIS CRITIC (as shown to this critic):",
            f"- Weights: {wm.group(1)}",
            f"- Effective_N={dm.group(1)} (1.0=single, 9.0=equal)",
        ]
        if imputed:
            lines.append("- NOTE: The reviewed proposal was a fallback equal-weight allocation.")
    elif r.get("system") != "M1":
        raise ValueError(f"unsupported record type for {cid}")
    return "\n".join(lines)


_LEAK_PATTERNS = {
    "model": re.compile(r"\b(?:qwen\w*|granite\w*|phi(?:-?\d\w*)?|alibaba|microsoft|ibm|openai|llama\w*)\b", re.I),
    "system": re.compile(r"\b(?:M[12]|TOP1|MEM_PROBE|ID_PROBE)\b|step-1 manager", re.I),
    "date": re.compile(r"(?<![\w.\-])(?:19|20)\d{2}(?:[-/]\d{1,2}(?:[-/]\d{1,2})?|-W\d{2})?(?!\w|\.\d)"),
    "named date": re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+(?:\d{1,2},?\s+)?(?:19|20)\d{2}\b", re.I),
    "portfolio": re.compile(r"\bP[1-8]\b|\bportfolio\s*\d+\b", re.I),
    "identifier": re.compile(r"\be[1-6]\||post_named|pre_named|prompt_sha256|[0-9a-f]{32,}|/workspace/|\b(?:kaggle|colab)\b", re.I),
}


def scan_blinding_leaks(
    rows: list[dict[str, Any]],
    key_rows: list[dict[str, Any]] | None = None,
    briefings_by_key: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Scan every sheet field for model, system, portfolio, date and run identifiers."""
    extra: set[str] = set()
    for k in key_rows or []:
        for f in ("call_id", "model_key", "decision_date"):
            if k.get(f):
                extra.add(str(k[f]))
    for b in (briefings_by_key or {}).values():
        block = str(b.get("data_block") or "")
        first = block.splitlines()[0] if block else ""
        if first.startswith("PORTFOLIO:"):
            head = first.split("|")[0]
            extra.update(re.findall(r"\b[A-Z]{2,}(?:-[A-Z]+)?\b", head.split("(", 1)[-1]))
            inner = re.search(r"\((.*)\)", head)
            if inner:
                extra.add(inner.group(1).split(":")[0].strip())
    extra -= {"ETFs", "ETF", "PORTFOLIO", ""}
    extra_res = [
        (s, re.compile(r"(?<![A-Za-z0-9])" + re.escape(s) + r"(?![A-Za-z0-9])"))
        for s in sorted(extra)
    ]
    found: list[dict[str, str]] = []
    for row in rows:
        for field, value in row.items():
            text = str(value or "")
            for kind, pat in _LEAK_PATTERNS.items():
                for m in pat.finditer(text):
                    # Opaque item identifiers are hexadecimal and are not run identifiers.
                    if field == "item_id" and re.fullmatch(r"E3-[0-9a-f]{10}", text):
                        continue
                    found.append({"item_id": str(row.get("item_id", "")), "field": str(field), "kind": kind, "match": m.group(0)})
            for s, pat in extra_res:
                if pat.search(text):
                    found.append({"item_id": str(row.get("item_id", "")), "field": str(field), "kind": "exact identifier", "match": s})
    return found


def _redact_round2_text(text: str) -> str:
    """Remove system labels from rated text only in round 2."""
    def repl(m: re.Match) -> str:
        word = "the reviewed proposal" if m.group(0).upper() == "M1" else "the critic"
        start = m.start() == 0 or text[:m.start()].rstrip().endswith((".", "!", "?", "\n"))
        return word[0].upper() + word[1:] if start else word
    return re.sub(r"\bM[12]\b", repl, text)


def verify_round2_order(round1_rows: list[dict[str, str]], round2_rows: list[dict[str, str]]) -> None:
    if len(round1_rows) != len(round2_rows):
        raise ValueError("round-2 sheet has a different number of rows")
    ids = [r["item_id"] for r in round2_rows]
    if len(set(ids)) != len(ids):
        raise ValueError("round-2 sheet contains duplicate item_ids")
    for i, (a, b) in enumerate(zip(round1_rows, round2_rows)):
        if list(b) != SHEET_FIELDS or list(a) != SHEET_FIELDS:
            raise ValueError(f"unexpected columns at row {i + 1}")
        for f in ("item_id", "case_label", "rationale_text", "critique_text"):
            expected = _redact_round2_text(a[f]) if f in ("rationale_text", "critique_text") else a[f]
            if expected != b[f]:
                raise ValueError(f"round-2 mismatch in {f} at row {i + 1}")
        if not b["briefing_context"].startswith(a["briefing_context"] + "\n\nFINAL WEIGHTS OF THIS ITEM (normalized):"):
            raise ValueError(f"round-2 context does not preserve original context at row {i + 1}")


def build_blinded_sheets_round2(
    e1_records: list[dict[str, Any]],
    blinded_dir: Path,
    key_dir: Path,
    n_total: int = 60,
    seed: int = GROUNDING_SEED,
    briefings_by_key: dict[tuple[str, str], dict[str, Any]] | None = None,
    round1_paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Write round-2 sheets under new filenames, leaving round-1 sheets untouched."""
    blinded_dir, key_dir = Path(blinded_dir), Path(key_dir)
    if blinded_dir.resolve() == key_dir.resolve():
        raise ValueError("key_dir must be separate from blinded_dir")
    if not briefings_by_key:
        raise ValueError("round 2 requires briefings")
    e1_records = list(e1_records)
    records_by_id = _index_records(e1_records)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        info = build_blinded_sheets(
            e1_records, tmp / "blinded", tmp / "key", n_total=n_total, seed=seed,
            briefings_by_key=briefings_by_key,
        )
        key_rows = _read_csv(tmp / "key" / "unblinding_key.csv")
        context: dict[str, str] = {}
        n_prompts = 0
        for k in key_rows:
            r = records_by_id[k["call_id"]]
            context[k["item_id"]] = round2_weight_context(r, records_by_id, briefings_by_key)
            n_prompts += int(r["system"] == "M2")
        sheets: dict[str, list[dict[str, str]]] = {}
        for rater in ("rater_A", "rater_B"):
            original = _read_csv(tmp / "blinded" / f"{rater}.csv")
            rows = [dict(
                x,
                briefing_context=x["briefing_context"] + "\n\n" + context[x["item_id"]],
                rationale_text=_redact_round2_text(x["rationale_text"]),
                critique_text=_redact_round2_text(x["critique_text"]),
            ) for x in original]
            verify_round2_order(original, rows)
            if round1_paths and rater in round1_paths:
                verify_round2_order(_read_csv(Path(round1_paths[rater])), rows)
            leaks = scan_blinding_leaks(rows, key_rows, briefings_by_key)
            if leaks:
                raise ValueError(f"blinding leak scan failed for {rater}: {len(leaks)} finding(s); first: {leaks[0]}")
            sheets[rater] = rows

        key_path = key_dir / "unblinding_key.csv"
        key_bytes = (tmp / "key" / "unblinding_key.csv").read_bytes()
        if key_path.exists() and key_path.read_bytes() != key_bytes:
            raise ValueError("existing unblinding key differs from round-2 key; refusing to overwrite it")
        blinded_dir.mkdir(parents=True, exist_ok=True)
        key_dir.mkdir(parents=True, exist_ok=True)
        key_path.write_bytes(key_bytes)
        for rater, rows in sheets.items():
            out = blinded_dir / f"{rater}_v2.csv"
            _write_csv(out, SHEET_FIELDS, rows)
            verify_round2_order(_read_csv(tmp / "blinded" / f"{rater}.csv"), _read_csv(out))
    info.update({
        "round": 2,
        "blinded_dir": str(blinded_dir),
        "key_dir": str(key_dir),
        "m2_prompt_hashes_verified": n_prompts,
        "leak_findings": 0,
    })
    return info


def cohens_kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    labels = sorted(set(a) | set(b))
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    if pe == 1.0:
        return 1.0 if po == 1.0 else None
    return (po - pe) / (1.0 - pe)


def agreement_from_ratings(path_a: Path, path_b: Path) -> dict[str, Any]:
    def rd(p: Path) -> dict[str, str]:
        with Path(p).open() as f:
            return {r["item_id"]: r["grounding_label"].strip() for r in csv.DictReader(f) if r.get("grounding_label", "").strip()}
    la, lb = rd(path_a), rd(path_b)
    ids = sorted(set(la) & set(lb))
    k = cohens_kappa([la[i] for i in ids], [lb[i] for i in ids])
    return {"n_paired": len(ids), "cohens_kappa": None if k is None else round(k, 4),
            "disclosure": "non-independent dual-AI audit"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e1", nargs="+", required=True, help="One or more E1 JSONL files, directories, or glob patterns")
    ap.add_argument("--briefings-dir", type=Path, default=None, help="Optional dir with briefings_e1.jsonl to attach redacted context")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=GROUNDING_SEED)
    ap.add_argument("--ratings-a", type=Path, default=None)
    ap.add_argument("--ratings-b", type=Path, default=None)
    ap.add_argument("--round2", action="store_true", help="Write rater_A_v2.csv and rater_B_v2.csv with blinded weights")
    ap.add_argument("--round1-a", type=Path, default=None, help="Existing round-1 rater A sheet to verify against (round 2 only)")
    ap.add_argument("--round1-b", type=Path, default=None, help="Existing round-1 rater B sheet to verify against (round 2 only)")
    a = ap.parse_args()
    if (a.round1_a or a.round1_b) and not a.round2:
        ap.error("--round1-a and --round1-b require --round2")
    bmap: dict[tuple[str, str], dict[str, Any]] = {}
    if a.briefings_dir is not None:
        for bname in ("briefings_e1.jsonl", "briefings_pilot.jsonl"):
            bp = a.briefings_dir / bname
            if bp.exists():
                for r in load_jsonl_inputs(bp):
                    bmap.setdefault((str(r["portfolio"]), str(r["decision_date"])), r)
    if a.round2:
        refs = {name: path for name, path in (("rater_A", a.round1_a), ("rater_B", a.round1_b)) if path is not None}
        info = build_blinded_sheets_round2(
            load_jsonl_inputs(a.e1), a.out_dir / "audit_blinded", a.out_dir / "audit_key",
            n_total=a.n, seed=a.seed, briefings_by_key=bmap or None, round1_paths=refs,
        )
    else:
        info = build_blinded_sheets(
            load_jsonl_inputs(a.e1), a.out_dir / "audit_blinded", a.out_dir / "audit_key",
            n_total=a.n, seed=a.seed, briefings_by_key=bmap or None,
        )
    if a.ratings_a and a.ratings_b:
        info["agreement"] = agreement_from_ratings(a.ratings_a, a.ratings_b)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
