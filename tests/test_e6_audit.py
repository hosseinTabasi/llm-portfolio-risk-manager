"""Tests for the E6 blinded audit tools. All inputs are clearly fake."""
import csv
import json
from pathlib import Path

from src.audit import agreement, build_blinded_sheets as build


def fake_e1(path: Path, n_per_cell: int = 10) -> None:
    rows = []
    models = ["FAKE_MODEL_A", "FAKE_MODEL_B", "FAKE_MODEL_C"]
    systems = ["FAKE_S1", "FAKE_S2", "FAKE_S3", "FAKE_S4"]
    k = 0
    for model in models:
        for system in systems:
            for j in range(n_per_cell):
                k += 1
                rows.append({
                    "rationale_id": f"FAKE-{k:03d}",
                    "model": model,
                    "system": system,
                    "portfolio": "FAKE_P1",
                    "date": "2099-01-01",
                    "rationale": "FAKE rationale: volatility 0.0200 and loss 0.5000.",
                    "input_package": {"vol": 0.02, "loss": 0.01},
                    "evidence_ids": ["FAKE-DOC-1", "FAKE-DOC-MISSING"],
                    "evidence_available_at_t": ["FAKE-DOC-1"],
                    "evidence_known": ["FAKE-DOC-1", "FAKE-DOC-LATE"],
                })
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_default_n_is_80_and_sheets_are_blinded(tmp_path):
    e1 = tmp_path / "fake_e1.jsonl"
    fake_e1(e1)
    out = tmp_path / "blinded"
    key = tmp_path / "private"
    result = build.build(e1, out, key, n=80)
    assert result["n"] == 80
    assert build.DEFAULT_N == 80
    for name in ("rater_A.csv", "rater_B.csv"):
        text = (out / name).read_text()
        assert "FAKE_MODEL" not in text
        assert "FAKE_S" not in text
        assert "rationale_id" not in text
    key_text = (key / "unblinding_key.csv").read_text()
    assert "FAKE_MODEL_A" in key_text
    assert not (out / "unblinding_key.csv").exists()


def test_n_is_configurable(tmp_path):
    e1 = tmp_path / "fake_e1.jsonl"
    fake_e1(e1, n_per_cell=12)
    result = build.build(e1, tmp_path / "blinded", tmp_path / "private", n=120)
    assert result["n"] == 120


def test_raters_get_same_items_in_different_order(tmp_path):
    e1 = tmp_path / "fake_e1.jsonl"
    fake_e1(e1)
    out = tmp_path / "blinded"
    build.build(e1, out, tmp_path / "private", n=24)
    def order(path):
        seen = []
        with path.open() as handle:
            for row in csv.DictReader(handle):
                if row["item_id"] not in seen:
                    seen.append(row["item_id"])
        return seen
    a = order(out / "rater_A.csv")
    b = order(out / "rater_B.csv")
    assert sorted(a) == sorted(b)
    assert a != b


def test_precheck_flags_outside_tolerance_and_missing_evidence(tmp_path):
    e1 = tmp_path / "fake_e1.jsonl"
    fake_e1(e1, n_per_cell=1)
    out = tmp_path / "blinded"
    build.build(e1, out, tmp_path / "private", n=12)
    rows = list(csv.DictReader((out / "rater_A.csv").open()))
    numeric = {r["claim_text"]: r["precheck_result"] for r in rows if r["claim_type"] == "numeric"}
    assert numeric["0.0200"] == "within_5pct"
    assert numeric["0.5000"] == "outside_5pct"
    evidence = {r["claim_text"]: r["precheck_result"] for r in rows if r["claim_type"] == "evidence"}
    assert evidence["FAKE-DOC-1"] == "exists_and_available"
    assert evidence["FAKE-DOC-MISSING"] == "does_not_exist"


def write_labels(path: Path, labels: dict[str, str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["item_id", "rationale_label"])
        writer.writeheader()
        for item, label in labels.items():
            writer.writerow({"item_id": item, "rationale_label": label})


def test_agreement_on_fake_labels():
    # Hand calculation: 10 pairs.
    # A: 6 no, 4 yes. B: 5 no, 5 yes. Agreements: 7.
    a = ["no_contradicted_claim"] * 6 + ["at_least_one_contradicted_claim"] * 4
    b = ["no_contradicted_claim"] * 5 + ["at_least_one_contradicted_claim"] * 1 + ["no_contradicted_claim"] * 0
    b = (
        ["no_contradicted_claim"] * 4
        + ["at_least_one_contradicted_claim"] * 2
        + ["no_contradicted_claim"] * 1
        + ["at_least_one_contradicted_claim"] * 3
    )
    # pairs: first 4 agree no; next 2 A no B yes; next 1 A yes B no; last 3 agree yes.
    assert len(a) == len(b) == 10
    raw = sum(x == y for x, y in zip(a, b)) / 10
    assert raw == 0.7
    kappa = agreement.cohen_kappa(a, b)
    # margins A: 0.6 / 0.4; B: 0.5 / 0.5; expected = 0.6*0.5 + 0.4*0.5 = 0.5
    assert abs(kappa - (0.7 - 0.5) / 0.5) < 1e-12
    ac1 = agreement.gwet_ac1(a, b)
    # pi_no = (0.6+0.5)/2 = 0.55; pi_yes = 0.45; chance = (0.55*0.45 + 0.45*0.55) / 1 = 0.495
    assert abs(ac1 - (0.7 - 0.495) / (1 - 0.495)) < 1e-12


def test_compare_reads_sheets(tmp_path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    write_labels(a, {"E6-1": "no_contradicted_claim", "E6-2": "at_least_one_contradicted_claim"})
    write_labels(b, {"E6-1": "no_contradicted_claim", "E6-2": "no_contradicted_claim"})
    result = agreement.compare(a, b)
    assert result["n_paired"] == 2
    assert result["raw_agreement"] == 0.5
    assert result["disagreements"] == ["E6-2"]
    assert "non-independent" in result["disclosure"]
