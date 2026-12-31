import csv
import json

import numpy as np
import pytest

from src.audit import rationale_audit_v2 as audit

F, P, U = audit.LABELS


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "data"
    paths = audit.input_paths(root)
    ids = [f"item-{i:02d}" for i in range(60)]
    models = ["model-a", "model-b", "model-c"]
    key = []
    for i, item in enumerate(ids):
        model = models[(i // 2) % 3]
        system = "M1" if i % 2 == 0 else "M2"
        key.append({"item_id": item, "call_id": f"e1|{model}|{system}|{i}", "model_key": model, "system": system})
    write(paths["key"], key)
    for rnd in ("round1", "round2"):
        for rater in ("A", "B"):
            sheet, completed = [], []
            order = ids if rater == "A" else ids[::-1]
            for item in order:
                i = ids.index(item)
                base = (F, P, U, P, P)[i % 5]
                label = base
                if rater == "B" and i % 5 == 0:
                    label = P
                if rnd == "round1" and rater == "B":
                    label = U
                row = {"item_id": item, "case_label": f"CASE_{i}", "briefing_context": "context",
                       "rationale_text": "rationale", "critique_text": "", "grounding_label": "", "note": ""}
                sheet.append(row)
                completed.append({**row, "grounding_label": label})
            write(paths[f"{rnd}_{rater}_sheet"], sheet)
            write(paths[f"{rnd}_{rater}"], completed)
    return root


def mutate(root, name, change):
    path = audit.input_paths(root)[name]
    rows = read(path)
    change(rows)
    write(path, rows)


def run(root, **kwargs):
    return audit.analyze(audit.input_paths(root), reps=kwargs.pop("reps", 100), root=root, **kwargs)


def test_known_agreement_and_kappas():
    # A: F, F, P, U; B: F, P, P, F
    labels = {"A": dict(zip("abcd", [F, F, P, U])), "B": dict(zip("abcd", [F, P, P, F]))}
    result = audit.summarize(list("abcd"), labels, reps=100)
    observed = [[1, 1, 0], [0, 1, 0], [1, 0, 0]]
    a, b = [2, 1, 1], [2, 2, 0]

    def manual(power):
        def weight(i, j):
            if power == 0:
                return float(i != j)
            return abs(i - j) ** 2 / 4
        obs = sum(weight(i, j) * observed[i][j] / 4 for i in range(3) for j in range(3))
        exp = sum(weight(i, j) * a[i] * b[j] / 16 for i in range(3) for j in range(3))
        return 1 - obs / exp

    e = result["estimates"]
    assert result["confusion_matrix"]["counts"] == observed
    assert e["raw_agreement"] == pytest.approx(0.5)
    assert e["cohen_kappa"] == pytest.approx((0.5 - 6 / 16) / (1 - 6 / 16))
    assert e["cohen_kappa"] == pytest.approx(manual(0))
    assert e["quadratic_weighted_kappa"] == pytest.approx(manual(2))
    assert e["share_any_nonfull"] == pytest.approx(0.75)
    assert e["share_both_nonfull"] == pytest.approx(0.25)
    assert result["both_fully_grounded_count"] == 1


def test_bootstrap_resamples_paired_items_reproducibly():
    ids = [f"{i:02d}" for i in range(12)]
    labels = {
        "A": {item: audit.LABELS[i % 3] for i, item in enumerate(ids)},
        "B": {item: audit.LABELS[(i + (i % 2)) % 3] for i, item in enumerate(ids)},
    }
    first = audit.summarize(ids, labels, seed=7, reps=80)
    assert first == audit.summarize(ids[::-1], labels, seed=7, reps=80)
    rng = np.random.default_rng(7)
    shares = []
    for indices in rng.integers(0, len(ids), size=(80, len(ids))):
        shares.append(sum(labels["A"][ids[i]] != F and labels["B"][ids[i]] != F for i in indices) / len(ids))
    assert first["bootstrap"]["share_both_nonfull"]["ci95"] == pytest.approx(np.quantile(shares, [0.025, 0.975]))
    assert first["small_n"] is True

    identical = {"A": labels["A"], "B": dict(labels["A"])}
    perfect = audit.summarize(ids, identical, reps=80)
    assert perfect["estimates"]["cohen_kappa"] == pytest.approx(1)
    assert perfect["bootstrap"]["raw_agreement"]["ci95"] == [1, 1]


def test_undefined_and_tiny_groups():
    constant = {"A": {"a": P, "b": P}, "B": {"a": P, "b": P}}
    result = audit.summarize(["a", "b"], constant, reps=20)
    assert result["estimates"]["cohen_kappa"] is None
    assert result["estimates"]["quadratic_weighted_kappa"] is None
    assert result["bootstrap"]["cohen_kappa"]["undefined_replicates"] == 20
    assert result["bootstrap"]["cohen_kappa"]["ci95"] is None
    single = audit.summarize(["a"], constant, reps=20)
    assert single["bootstrap"]["raw_agreement"]["ci95"] is None
    json.dumps(result, allow_nan=False)


def test_pairing_subgroups_pilot_and_unresolved(root):
    result = run(root)
    overall = result["round2_primary"][0]
    assert overall["agreement_count"] == 48
    assert overall["counts"]["A"] == {F: 12, P: 36, U: 12}
    assert overall["counts"]["B"] == {F: 0, P: 48, U: 12}
    assert overall["any_nonfull_count"] == 60
    assert overall["both_nonfull_count"] == 48
    groups = result["round2_primary"]
    assert [g["n"] for g in groups if g["group_type"] == "model"] == [20, 20, 20]
    assert [g["n"] for g in groups if g["group_type"] == "system"] == [30, 30]
    assert [g["n"] for g in groups if g["group_type"] == "model_system"] == [10] * 6
    assert sum(g["counts"]["A"][F] for g in groups if g["group_type"] == "model_system") == 12
    pilot = result["round1_pilot"]
    assert pilot["role"] == "pilot"
    assert pilot["counts"]["B"] == {F: 0, P: 0, U: 60}
    assert pilot["agreement_count"] == 12
    assert pilot["estimates"]["cohen_kappa"] == pytest.approx(0)
    adj = result["adjudication"]
    assert adj["n_unresolved"] == 12
    assert all(d["status"] == "unresolved" and d["final_label"] is None for d in adj["disagreements"])
    assert adj["resolved_label_counts"] == {F: 0, P: 36, U: 12}


def test_trivial_label_normalization_is_reported(root):
    mutate(root, "round2_A", lambda rows: rows[0].update(grounding_label="  FULLY_GROUNDED\t"))
    path = audit.input_paths(root)["round2_A"]
    before = path.read_bytes()
    result = run(root)
    changes = result["validation"]["normalizations"]
    assert len(changes) == 1
    assert changes[0]["normalized"] == F
    assert changes[0]["original"] == "  FULLY_GROUNDED\t"
    assert result["round2_primary"][0]["agreement_count"] == 48
    assert path.read_bytes() == before


@pytest.mark.parametrize("bad", ["", "full", "fully grounded", "partially-grounded", "2"])
def test_nontrivial_labels_are_rejected(root, bad):
    mutate(root, "round2_B", lambda rows: rows[1].update(grounding_label=bad))
    with pytest.raises(audit.AuditValidationError, match="invalid grounding_label"):
        run(root)


@pytest.mark.parametrize("name", ["key", "round1_A", "round1_B", "round2_A", "round2_B", "round2_A_sheet"])
def test_missing_rows_rejected(root, name):
    mutate(root, name, lambda rows: rows.pop())
    with pytest.raises(audit.AuditValidationError, match="expected 60 rows"):
        run(root)


def test_duplicate_and_unknown_ids_rejected(root):
    def change(rows):
        rows[1]["item_id"] = rows[0]["item_id"]
        rows[2]["item_id"] = "unknown"
    mutate(root, "round2_A", change)
    with pytest.raises(audit.AuditValidationError) as exc:
        run(root)
    text = str(exc.value)
    assert "duplicate item_id" in text
    assert "unexpected item_ids" in text
    assert "missing relative to" in text


def test_changed_content_and_inconsistent_key_rejected(root):
    mutate(root, "round2_A", lambda rows: rows[0].update(rationale_text="changed"))
    mutate(root, "key", lambda rows: rows[0].update(system="M2"))
    with pytest.raises(audit.AuditValidationError) as exc:
        run(root)
    assert "rationale_text differs" in str(exc.value)
    assert "inconsistent" in str(exc.value)


def test_all_validation_errors_are_collected(root):
    mutate(root, "round2_A", lambda rows: rows[0].update(grounding_label="bad-a"))
    mutate(root, "round1_B", lambda rows: rows[0].update(grounding_label="bad-b"))
    with pytest.raises(audit.AuditValidationError) as exc:
        run(root)
    assert "bad-a" in str(exc.value) and "bad-b" in str(exc.value)


def test_third_rater_only_resolves_supplied_disagreements(root, tmp_path):
    base = run(root)
    third = tmp_path / "third.csv"
    rows = [{"item_id": d["item_id"], "grounding_label": F} for d in base["adjudication"]["disagreements"]]
    rows.append({"item_id": "item-01", "grounding_label": U})  # Agreed rating must stay unchanged.
    write(third, rows)
    result = run(root, third_path=third, third_id="rater_C")
    adj = result["adjudication"]
    assert adj["n_unresolved"] == 0
    assert all(d["final_label"] == F for d in adj["disagreements"])
    assert adj["resolved_label_counts"] == {F: 12, P: 36, U: 12}
    # Agreement statistics remain those of the original two raters.
    assert result["round2_primary"][0]["agreement_count"] == 48

    with pytest.raises(audit.AuditValidationError, match="third rater"):
        run(root, third_path=third, third_id="rater_A")
    write(third, rows[1:])
    with pytest.raises(audit.AuditValidationError, match="missing adjudication"):
        run(root, third_path=third, third_id="rater_C")


def test_cli_outputs_and_failure_does_not_overwrite(root, tmp_path, capsys):
    out = tmp_path / "out"
    args = ["--root", str(root), "--output-dir", str(out)]
    assert audit.main(args) == 0
    rows = read(out / audit.CSV_NAME)
    result = json.loads((out / audit.JSON_NAME).read_text())
    assert len(rows) == 13
    assert rows[-1]["role"] == "pilot" and rows[-1]["round"] == "round1"
    assert result["methods"]["bootstrap_reps"] == 5000
    assert result["methods"]["bootstrap_seed"] == audit.BOOTSTRAP_SEED
    assert float(rows[0]["raw_agreement"]) == pytest.approx(0.8)
    before = (out / audit.JSON_NAME).read_bytes()

    mutate(root, "round2_A", lambda rows: rows[0].update(grounding_label="invalid"))
    assert audit.main(args) == 2
    assert "invalid grounding_label" in capsys.readouterr().err
    assert (out / audit.JSON_NAME).read_bytes() == before

    protected = root / "audit_raters" / "rater_A"
    assert audit.main(["--root", str(root), "--output-dir", str(protected)]) == 2
    assert not (protected / audit.CSV_NAME).exists()


def test_unspecified_extra_rater_is_not_ignored(root, tmp_path, capsys):
    write(root / "audit_raters/rater_C/completed_v2.csv", [{"item_id": "item-00", "grounding_label": F}])
    assert audit.main(["--root", str(root), "--output-dir", str(tmp_path / "out")]) == 2
    assert "additional rater files" in capsys.readouterr().err
