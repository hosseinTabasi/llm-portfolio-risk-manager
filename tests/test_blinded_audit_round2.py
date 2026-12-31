import copy
import csv
import json
import sys

import pytest

from src.llm.prompts_v2 import SYSTEM_PROMPT, format_m2_user_prompt
from src.llm.runner_v2 import compute_m1_diagnostics, prompt_sha256
from src.llm.schemas import CANDIDATES
from src.llm.validator import EQUAL_WEIGHTS
from src.scoring import build_blinded_audit_v2 as audit


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def fixture():
    records, briefings = [], {}
    for i, model in enumerate(audit.MAIN_MODELS):
        date = f"2020-01-{i + 2:02d}"
        b = {
            "portfolio": "P1", "decision_date": date,
            "data_block": f"PORTFOLIO: P1 (US Equity Core: 100% SPY) | DECISION_DATE: {date}\n\n"
                          f"MARKET STATE (as of {date}):\n- Returns (bps): 60d=-2077.6",
            "b6_var95_bps": 100.0,
            "cand_var95_bps": {k: 100.0 for k in CANDIDATES},
            "cand_exc60": {k: 3 for k in CANDIDATES},
        }
        briefings[("P1", date)] = b
        w1 = {k: 0.0 for k in CANDIDATES}
        w1["B1"], w1["B3"] = 0.75, 0.25
        m1 = dict(experiment="e1", model_key=model, system="M1", condition="post_named",
                  portfolio="P1", decision_date=date, status="valid", weights=w1,
                  regime="normal", rationale='B1 has the largest weight; said "B1".', critique=None,
                  parsed_json=None)
        m2 = dict(m1, system="M2", weights=dict(EQUAL_WEIGHTS), regime=None,
                  rationale="The weights are equal.", critique="M1 concentrated weight on B1.")
        if i == 1:
            m1.update(status="imputed", weights=dict(EQUAL_WEIGHTS), rationale=None, regime=None,
                      parsed_json={"regime": "stress", "rationale": "Fallback explanation."})
        if i == 2:
            m1.update(status="imputed", weights=None, rationale=None, regime=None, parsed_json=None)
        for r in (m1, m2):
            r["call_id"] = f"e1|{model}|{r['system']}|post_named|P1|{date}"
        imp = m1["status"] == "imputed"
        w = m1["weights"] or dict(EQUAL_WEIGHTS)
        pj = m1.get("parsed_json") or {}
        e, v, x = compute_m1_diagnostics(b, w)
        prompt = format_m2_user_prompt(
            b["data_block"], w,
            m1["regime"] or pj.get("regime") or "normal",
            m1["rationale"] or pj.get("rationale") or "M1 imputed to equal-weight B6.",
            e, v, b["b6_var95_bps"], x, m1_imputed=imp,
        )
        m2["prompt_sha256"] = prompt_sha256(SYSTEM_PROMPT, prompt)
        m2["m1_imputed"] = imp
        records.extend([m2, m1])
    return records, briefings


def test_round2_adds_weights_preserves_round1_and_order(tmp_path):
    records, briefings = fixture()
    bdir, kdir = tmp_path / "blinded", tmp_path / "key"
    audit.build_blinded_sheets(records, bdir, kdir, n_total=6, briefings_by_key=briefings)
    before = {p.name: p.read_bytes() for d in (bdir, kdir) for p in d.iterdir()}
    refs = {r: bdir / f"{r}.csv" for r in ("rater_A", "rater_B")}
    info = audit.build_blinded_sheets_round2(records, bdir, kdir, n_total=6, briefings_by_key=briefings, round1_paths=refs)
    assert info["m2_prompt_hashes_verified"] == 3
    assert info["leak_findings"] == 0
    for d in (bdir, kdir):
        for p in d.iterdir():
            if p.name in before:
                assert p.read_bytes() == before[p.name]

    keys = {k["item_id"]: k for k in read(kdir / "unblinding_key.csv")}
    by = {r["call_id"]: r for r in records}
    for rater in ("rater_A", "rater_B"):
        old, new = read(bdir / f"{rater}.csv"), read(bdir / f"{rater}_v2.csv")
        assert [(r["item_id"], r["case_label"]) for r in old] == [(r["item_id"], r["case_label"]) for r in new]
        for o, n in zip(old, new):
            k = keys[n["item_id"]]
            r = by[k["call_id"]]
            c = n["briefing_context"]
            assert c.startswith(o["briefing_context"] + "\n\n")
            final = c.split("FINAL WEIGHTS OF THIS ITEM (normalized):")[1]
            weights = json.loads(final.split("- Weights: ")[1].splitlines()[0])
            expected = r["weights"] or dict(EQUAL_WEIGHTS)
            assert list(weights) == list(CANDIDATES)
            assert weights == pytest.approx(expected, abs=0.00005)
            assert ("PROPOSAL REVIEWED BY THIS CRITIC" in c) == (k["system"] == "M2")
            if k["system"] == "M2":
                proposal = c.split("PROPOSAL REVIEWED BY THIS CRITIC")[1]
                if k["model_key"] == "qwen3-8b":
                    assert '"B1":0.75' in proposal
                    assert "Effective_N=1.60" in proposal
                    assert "fallback" not in proposal
                else:
                    assert "Effective_N=9.00" in proposal
                    assert "fallback equal-weight" in proposal
                assert n["critique_text"] == "The reviewed proposal concentrated weight on B1."
                assert o["critique_text"] == "M1 concentrated weight on B1."
            assert not n["grounding_label"] and not n["note"]
        assert audit.scan_blinding_leaks(new, list(keys.values()), briefings) == []


@pytest.mark.parametrize("failure", ["hash", "missing_proposal", "duplicate", "missing_briefing", "order", "key"])
def test_round2_fails_without_writing(tmp_path, failure):
    records, briefings = fixture()
    records = copy.deepcopy(records)
    out1 = tmp_path / "first"
    audit.build_blinded_sheets(records, out1 / "b", out1 / "k", n_total=6, briefings_by_key=briefings)
    refs = None
    bdir, kdir = tmp_path / "second" / "b", tmp_path / "second" / "k"
    m2 = next(r for r in records if r["system"] == "M2")
    if failure == "hash":
        m2["prompt_sha256"] = "0" * 64
    elif failure == "missing_proposal":
        records = [r for r in records if not (r["system"] == "M1" and r["model_key"] == m2["model_key"])]
    elif failure == "duplicate":
        records.append(copy.deepcopy(m2))
    elif failure == "missing_briefing":
        briefings = dict(list(briefings.items())[1:])
    elif failure == "order":
        rows = read(out1 / "b" / "rater_A.csv")
        rows.reverse()
        ref = tmp_path / "reversed.csv"
        with ref.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=audit.SHEET_FIELDS)
            w.writeheader()
            w.writerows(rows)
        refs = {"rater_A": ref}
    elif failure == "key":
        kdir.mkdir(parents=True)
        (kdir / "unblinding_key.csv").write_text("different key\n")
    with pytest.raises(ValueError):
        audit.build_blinded_sheets_round2(records, bdir, kdir, n_total=6, briefings_by_key=briefings, round1_paths=refs)
    assert not (bdir / "rater_A_v2.csv").exists()
    if failure == "key":
        assert (kdir / "unblinding_key.csv").read_text() == "different key\n"


@pytest.mark.parametrize("text", [
    "qwen3-8b", "Granite", "Phi-4", "M1", "M2", "P1", "SPY", "US Equity Core",
    "2020-01-02", "2020-W01", "January 2020", "e1|qwen3-8b|M1|post_named|P1|2020-01-02",
])
def test_round2_leak_scanner_detects_identifiers(text):
    _, briefings = fixture()
    row = {f: "" for f in audit.SHEET_FIELDS}
    row.update(item_id="E3-0123456789", briefing_context=text)
    assert audit.scan_blinding_leaks([row], [], briefings)


def test_round2_cli(tmp_path, monkeypatch):
    records, briefings = fixture()
    e1 = tmp_path / "e1.jsonl"
    e1.write_text("".join(json.dumps(r) + "\n" for r in records))
    bd = tmp_path / "briefings"
    bd.mkdir()
    (bd / "briefings_e1.jsonl").write_text("".join(json.dumps(b) + "\n" for b in briefings.values()))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["audit", "--round2", "--e1", str(e1), "--briefings-dir", str(bd),
                                     "--out-dir", str(out), "--n", "6"])
    audit.main()
    assert sorted(p.name for p in (out / "audit_blinded").iterdir()) == ["rater_A_v2.csv", "rater_B_v2.csv"]
    assert len(read(out / "audit_blinded" / "rater_A_v2.csv")) == 4
