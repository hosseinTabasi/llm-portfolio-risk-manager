#!/usr/bin/env python3
"""Build the optional exploratory E6 FOMC variant locally. Does not upload or launch."""
from __future__ import annotations

import html
import json
import re
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runners" / "kaggle"
sys.path.insert(0, str(BASE))
import controller
from package import build_bundle
from worker import build_plan, verify_bundle, write_json

SOURCE = BASE / "bundle"  # built by: python runners/kaggle/package.py
OUT = ROOT / "audit" / "fomc_v2"
CORPUS = ROOT / "data/raw/fomc"
CALENDAR = OUT / "fed_calendar"
MODELS = ["qwen3-8b", "granite-3.3-8b", "phi-4-mini"]
EXPECTED_SOURCE = "b5ed0b578fb230ad9d500e557d4691716df91a19c5d3b5bf126e6e841e0661c6"
POLICY_TITLE = "Federal Reserve issues FOMC statement"
DECISION_RE = re.compile(
    r"\bdecided to (?:maintain|lower|raise|keep) the target range for the federal funds rate\b",
    re.I,
)
BOILER_RE = re.compile(
    r"^The Federal Open Market Committee approved the following statement for release by a .+ vote:$",
    re.I,
)


def load(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def decode_html(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    try:
        text = text.encode("latin-1").decode("utf-8")
    except UnicodeError:
        pass
    return text


def page_title(text: str) -> str:
    m = re.search(r"<title>(.*?)</title>", text, re.S | re.I)
    return re.sub(r"\s+", " ", html.unescape(m.group(1))).strip() if m else ""


def release_date_from_name(name: str) -> date:
    m = re.fullmatch(r"monetary(\d{8})a\.htm", name)
    if not m:
        raise ValueError(name)
    s = m.group(1)
    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def visible_lines(text: str) -> list[str]:
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"<script.*?</script>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", "\n", text)
    text = html.unescape(text)
    lines = [re.sub(r"\s+", " ", l).strip() for l in text.splitlines()]
    return [l for l in lines if l and l != "Share"]


def statement_body(text: str) -> str:
    lines = visible_lines(text)
    start = next(i for i, l in enumerate(lines) if l.startswith("For release"))
    body = []
    for l in lines[start + 1 :]:
        if (
            l.startswith("Voting for")
            or l.startswith("Voting against")
            or l.startswith("For media inquiries")
            or l.startswith("Implementation Note")
            or l.startswith("Last Update")
        ):
            break
        if BOILER_RE.match(l):
            continue
        body.append(l)
    joined = " ".join(body)
    joined = joined.replace("\u00a0", " ").replace("\u202f", " ").replace("\u2011", "-")
    return re.sub(r"\s+", " ", joined).strip()


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    return [p.strip() for p in parts if p.strip()]


def words(text: str) -> list[str]:
    return text.split()


def extract_100(body: str) -> tuple[str, str]:
    sentences = split_sentences(body)
    decision = next((s for s in sentences if DECISION_RE.search(s)), None)
    if decision is None:
        raise RuntimeError("No federal funds target-range decision sentence")
    chosen = [decision]
    count = len(words(decision))
    if count > 100:
        raise RuntimeError("Decision sentence exceeds 100 words")
    for s in sentences:
        if s == decision:
            continue
        sw = words(s)
        if count + len(sw) <= 100:
            chosen.append(s)
            count += len(sw)
            continue
        remain = 100 - count
        if remain:
            chosen.append(" ".join(sw[:remain]))
            count += remain
        break
    extract = " ".join(chosen)
    if len(words(extract)) > 100:
        raise RuntimeError("Extract exceeds 100 words")
    if not DECISION_RE.search(extract):
        raise RuntimeError("Extract lost the decision sentence")
    if not extract.startswith(decision):
        raise RuntimeError("Decision sentence is not first")
    return extract, decision


def calendar_policy_dates() -> list[str]:
    text = decode_html(CALENDAR / "fomccalendars.htm")
    found = sorted(set(re.findall(r"/newsevents/pressreleases/monetary(20(?:25|26)\d{4})a\.htm", text)))
    # The calendar also links the Aug 22, 2025 longer-run goals notation vote as monetary20250822a.htm.
    return found


def corpus_policy():
    rows = []
    for p in sorted(CORPUS.glob("monetary*.htm")):
        text = decode_html(p)
        title = page_title(text)
        if POLICY_TITLE not in title:
            continue
        if not re.fullmatch(r"monetary\d{8}a\.htm", p.name):
            continue
        rows.append({
            "file": p.name,
            "path": p,
            "release_date": release_date_from_name(p.name),
            "title": title,
            "url": "https://www.federalreserve.gov/newsevents/pressreleases/" + p.name,
            "text": text,
        })
    return rows


def fomc_block(release: date, age: int, extract: str) -> str:
    return (
        "\n\nFOMC CONTEXT\n"
        "Most recent FOMC statement released strictly before this decision date.\n"
        f"Release date: {release.isoformat()}\n"
        f"Age in days: {age}\n"
        f"{extract}"
    )


def plan(bundle: Path, run: str, experiments: str, shards: int, models: str | None):
    argv = [
        "--run-id", run, "--experiments", experiments,
        "--shards", str(shards), "--batch-size", "16",
    ]
    if models:
        argv += ["--models", models]
    args = controller.parser().parse_args(argv)
    return build_plan(bundle, controller.desired_config(args, bundle))


def main():
    src = verify_bundle(SOURCE, EXPECTED_SOURCE)
    e1 = load(SOURCE / src["briefings"]["e1"])
    dates = sorted({r["decision_date"] for r in e1})
    assert len(dates) == 85, len(dates)
    idx = np.linspace(0, len(dates) - 1, 16, dtype=int)
    chosen_dates = [dates[int(i)] for i in idx]
    assert len(set(chosen_dates)) == 16

    policy = corpus_policy()
    cal = calendar_policy_dates()
    corpus_recent = sorted(
        r["release_date"].strftime("%Y%m%d")
        for r in policy
        if r["release_date"].year in (2025, 2026)
    )
    missing = [d for d in cal if d not in corpus_recent and d != "20250822"]
    # 20250822 is linked from the calendar but is the longer-run goals notation vote, not a policy statement.
    extra_nonpolicy = []
    for p in sorted(CORPUS.glob("monetary202[56]*.htm")):
        title = page_title(decode_html(p))
        if POLICY_TITLE not in title:
            extra_nonpolicy.append({"file": p.name, "title": title})
    coverage = {
        "corpus_files": len(list(CORPUS.glob("*"))),
        "policy_statements_in_corpus": len(policy),
        "calendar_2025_2026_statement_links": cal,
        "corpus_2025_2026_policy_dates": corpus_recent,
        "missing_policy_statements": missing,
        "excluded_non_policy": extra_nonpolicy,
        "fetched_gaps": [],
        "complete": not missing,
    }
    if missing:
        write_json(OUT / "coverage.json", coverage)
        raise SystemExit("FOMC coverage incomplete: " + ", ".join(missing))

    by_date = {}
    for r in e1:
        by_date.setdefault(r["decision_date"], {})[r["portfolio"]] = r

    selected = []
    manifest_rows = []
    extracts = {}
    for d in chosen_dates:
        tw = date.fromisoformat(d)
        prior = [r for r in policy if r["release_date"] < tw]
        if not prior:
            raise RuntimeError(f"No prior FOMC statement for {d}")
        stmt = max(prior, key=lambda r: r["release_date"])
        age = (tw - stmt["release_date"]).days
        assert age > 0
        body = statement_body(stmt["text"])
        extract, decision = extract_100(body)
        extracts[stmt["file"]] = {
            "source_file": stmt["file"],
            "source_url": stmt["url"],
            "release_date": stmt["release_date"].isoformat(),
            "decision_sentence": decision,
            "extract": extract,
            "word_count": len(words(extract)),
            "contains_decision": bool(DECISION_RE.search(extract)),
            "decision_is_first": extract.startswith(decision),
        }
        block = fomc_block(stmt["release_date"], age, extract)
        for portfolio in ("P2", "P6"):
            base = by_date[d][portfolio]
            rec = dict(base)
            rec["experiment"] = "e6"
            rec["condition"] = "fomc"
            rec["data_block"] = base["data_block"] + block
            assert rec["seed"] == base["seed"]
            assert rec["data_block"].startswith(base["data_block"])
            assert rec["systems"] == ["M1", "M2"]
            selected.append(rec)
        manifest_rows.append({
            "decision_date": d,
            "source_url": stmt["url"],
            "source_file": stmt["file"],
            "release_date": stmt["release_date"].isoformat(),
            "age_days": age,
            "extract": extract,
            "extract_word_count": len(words(extract)),
            "decision_sentence": decision,
            "contains_decision": True,
        })

    assert len(selected) == 32
    stage = OUT / "input"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "data/processed").mkdir(parents=True)
    for rel in src["files"]:
        if rel.startswith("src/"):
            dest = stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE / rel, dest)
    (stage / "data/processed/briefings_e6.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected)
    )
    bundle = OUT / "bundle"
    manifest = build_bundle(stage, bundle, dataset_slug="agentic-risk-v2-e6-fomc-1")

    units = plan(bundle, "e6-fomc-1", "e6", 1, ",".join(MODELS))
    default_units = plan(bundle, "e6-fomc-1", "e6", 1, None)
    call_ids = []
    per_model = {}
    for model in MODELS:
        rows = [u for u in units.values() if u["model"] == model]
        expected = [cid for u in rows for cid in u["expected"]]
        assert len(expected) == 64, (model, len(expected))
        assert all("|fomc|" in cid and cid.startswith("e6|") for cid in expected)
        assert all(u["conditions"] == "" for u in rows)
        per_model[model] = {"calls": len(expected), "conditions_filter": ""}
        call_ids.extend(expected)
    assert len(call_ids) == 192
    assert len(set(call_ids)) == 192
    default_models = sorted({u["model"] for u in default_units.values()})

    e1_ids = set()
    for r in e1:
        for model in MODELS:
            for system in r["systems"]:
                e1_ids.add(f"e1|{model}|{system}|{r['condition']}|{r['portfolio']}|{r['decision_date']}")
    assert not (set(call_ids) & e1_ids)

    # Seeds match the paired E1 cells.
    e1_seed = {(r["portfolio"], r["decision_date"]): r["seed"] for r in e1}
    for r in selected:
        assert r["seed"] == e1_seed[(r["portfolio"], r["decision_date"])]

    write_json(OUT / "coverage.json", coverage)
    write_json(OUT / "extracts.json", list(extracts.values()))
    (OUT / "extracts.txt").write_text(
        "\n\n".join(
            f"{row['decision_date']} | {row['source_file']} | release {row['release_date']} | age {row['age_days']} days | words {row['extract_word_count']}\n{row['extract']}"
            for row in manifest_rows
        )
        + "\n"
    )
    command = (
        ".venv/bin/python -u runners/kaggle/controller.py "
        f"--run-id e6-fomc-1 --experiments e6 --models {','.join(MODELS)} "
        f"--shards 1 --batch-size 16 --bundle runners/kaggle/diagnostics/e6-fomc-1/bundle --runs-dir runners/kaggle/runs "
        "--execute --approved-test-launch"
    )
    report = {
        "run_id": "e6-fomc-1",
        "dataset": "hosseintabasi/agentic-risk-v2-e6-fomc-1",
        "bundle_id": manifest["bundle_id"],
        "source_bundle_id": src["bundle_id"],
        "experiment": "e6",
        "condition": "fomc",
        "models": MODELS,
        "default_models_if_models_omitted": default_models,
        "portfolios": ["P2", "P6"],
        "systems": ["M1", "M2"],
        "decision_dates": chosen_dates,
        "date_indices": [int(i) for i in idx],
        "date_rule": "np.linspace(0, 84, 16, dtype=int) over the 85 sorted E1 decision dates",
        "records": len(selected),
        "total_calls": len(call_ids),
        "batch_size": 16,
        "shards": 1,
        "seed": "Copied unchanged from the paired E1 record for the same portfolio and decision date.",
        "block_placement": "Appended to the end of the exact E1 data_block, after a blank line. M1 and M2 both receive data_block, so both see the block.",
        "extract_rule": (
            "Decode the saved federalreserve.gov HTML, drop site chrome, the release timestamp, "
            "the vote-release preamble, and everything from the voting paragraphs onward. "
            "Join remaining body lines so HTML line breaks do not split sentences. "
            "Put the sentence containing the federal funds target-range decision first, then fill "
            "with the opening sentences of the statement body, skipping that decision sentence, "
            "up to 100 whitespace-separated words. If the next sentence would pass 100 words, "
            "take only its leading words so the extract reaches 100 words."
        ),
        "coverage": coverage,
        "per_model": per_model,
        "manifest": manifest_rows,
        "command": command,
        "call_id_example": sorted(call_ids)[0],
    }
    write_json(OUT / "manifest.json", report)
    print(json.dumps({k: report[k] for k in (
        "bundle_id", "decision_dates", "total_calls", "default_models_if_models_omitted", "command"
    )}, indent=2))
    print("coverage complete", coverage["complete"], "missing", missing)
    print("unique statements", len(extracts))


if __name__ == "__main__":
    main()
