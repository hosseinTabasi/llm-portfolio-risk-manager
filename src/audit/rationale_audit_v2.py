"""Official E3 rationale-grounding audit: round 2 (primary) and round 1 (pilot).

Run from the project directory:
    python -m src.audit.rationale_audit_v2
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from src.audit.agreement import cohen_kappa

LABELS = ("fully_grounded", "partially_grounded", "unsupported")
INDEX = {label: i for i, label in enumerate(LABELS)}
EXPECTED_N = 60
BOOTSTRAP_SEED = 20261231
BOOTSTRAP_REPS = 5000
SMALL_N = 30
MIN_CI_N = 2
DISCLOSURE = (
    "AI-rated and non-independent dual-AI-rater audit. Not a human audit. "
    "Not used to validate an LLM judge."
)
CONTENT_FIELDS = ("case_label", "briefing_context", "rationale_text", "critique_text")
PROJECT = Path(__file__).resolve().parents[2]
CSV_NAME = "T6b_rationale_audit.csv"
JSON_NAME = "T6b_rationale_audit.json"


class AuditValidationError(ValueError):
    def __init__(self, errors: list[str], normalizations: list[dict] | None = None):
        self.errors = errors
        self.normalizations = normalizations or []
        super().__init__("Audit validation failed:\n" + "\n".join(f"- {e}" for e in errors))


def read_table(path: Path, required: tuple[str, ...], errors: list[str]) -> list[dict]:
    if not path.is_file():
        errors.append(f"{path}: file not found")
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing = [f for f in required if f not in fields]
        if missing or len(fields) != len(set(fields)):
            errors.append(
                f"{path}: missing columns {missing}" if missing else f"{path}: duplicate column names"
            )
            return []
        rows = []
        for number, row in enumerate(reader, start=1):
            if None in row or any(v is None for v in row.values()):
                errors.append(f"{path}: data row {number} has a malformed CSV row")
            rows.append(row)
        return rows


def index_rows(
    rows: list[dict], path: Path, errors: list[str], expected: int | None = EXPECTED_N
) -> dict[str, dict]:
    if expected is not None and len(rows) != expected:
        errors.append(f"{path}: expected {expected} rows, found {len(rows)}")
    result: dict[str, dict] = {}
    for number, row in enumerate(rows, start=1):
        item = row.get("item_id")
        if not item:
            errors.append(f"{path}: data row {number} has no item_id")
        elif item in result:
            errors.append(f"{path}: duplicate item_id {item}")
        else:
            result[item] = row
    return result


def compare_ids(actual: dict, expected: dict, path: Path, reference: str, errors: list[str]) -> None:
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing:
        errors.append(f"{path}: item_ids missing relative to {reference}: {missing}")
    if extra:
        errors.append(f"{path}: unexpected item_ids relative to {reference}: {extra}")


def normalize_label(
    value: str | None, path: Path, item: str, errors: list[str], normalizations: list[dict]
) -> str | None:
    normalized = value.strip().lower() if isinstance(value, str) else None
    if normalized not in LABELS:
        errors.append(f"{path}: {item}: invalid grounding_label {value!r}; expected one of {list(LABELS)}")
        return None
    if normalized != value:
        normalizations.append(
            {"file": str(path), "item_id": item, "original": value, "normalized": normalized}
        )
    return normalized


def input_paths(root: Path) -> dict[str, Path]:
    paths = {"key": root / "audit_blinded_e1/audit_key/unblinding_key.csv"}
    for rnd, suffix in (("round1", ""), ("round2", "_v2")):
        for rater in ("A", "B"):
            folder = root / "audit_raters" / f"rater_{rater}"
            paths[f"{rnd}_{rater}"] = folder / f"completed{suffix}.csv"
            paths[f"{rnd}_{rater}_sheet"] = folder / f"rater_{rater}{suffix}.csv"
    return paths


def validate(paths: dict[str, Path], expected: int = EXPECTED_N):
    errors: list[str] = []
    normalizations: list[dict] = []
    summary: dict[str, dict] = {}

    def load(name: str, required: tuple[str, ...]):
        path = paths[name]
        rows = read_table(path, required, errors)
        summary[name] = {"rows": len(rows)}
        return index_rows(rows, path, errors, expected)

    key = load("key", ("item_id", "model_key", "system"))
    calls = Counter()
    for item, row in key.items():
        if not row.get("model_key") or not row.get("system"):
            errors.append(f"{paths['key']}: {item}: missing model_key or system")
        if "call_id" in row:
            calls[row["call_id"]] += 1
            parts = (row["call_id"] or "").split("|")
            if len(parts) < 3 or parts[1] != row.get("model_key") or parts[2] != row.get("system"):
                errors.append(f"{paths['key']}: {item}: call_id inconsistent with model_key/system")
    for call, count in calls.items():
        if count > 1:
            errors.append(f"{paths['key']}: duplicate call_id {call}")

    labels: dict[str, dict[str, dict[str, str]]] = {"round1": {}, "round2": {}}
    for rnd in ("round1", "round2"):
        for rater in ("A", "B"):
            name = f"{rnd}_{rater}"
            sheet_name = name + "_sheet"
            sheet = load(sheet_name, ("item_id",))
            completed = load(name, ("item_id", "grounding_label"))
            compare_ids(sheet, key, paths[sheet_name], "unblinding key", errors)
            compare_ids(completed, key, paths[name], "unblinding key", errors)
            compare_ids(completed, sheet, paths[name], "its original rater sheet", errors)
            labels[rnd][rater] = {}
            for item, row in completed.items():
                label = normalize_label(
                    row.get("grounding_label"), paths[name], item, errors, normalizations
                )
                if label is not None:
                    labels[rnd][rater][item] = label
                if item in sheet:
                    for field in CONTENT_FIELDS:
                        if field in sheet[item] and row.get(field) != sheet[item][field]:
                            errors.append(
                                f"{paths[name]}: {item}: {field} differs from its original rater sheet"
                            )
    if errors:
        raise AuditValidationError(errors, normalizations)
    return key, labels, {"valid": True, "files": summary, "normalizations": normalizations, "errors": []}


_I = np.arange(3)
_IDENTITY_PENALTY = (_I[:, None] != _I[None, :]).astype(float)
_QUADRATIC = ((_I[:, None] - _I[None, :]) / 2.0) ** 2

METRICS = (
    "raw_agreement",
    "cohen_kappa",
    "quadratic_weighted_kappa",
    "share_any_nonfull",
    "share_both_nonfull",
)


def _statistics(a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    """Compute paired statistics for arrays of shape (replicates, items)."""
    reps, n = a.shape
    base = (np.arange(reps) * 9)[:, None]
    conf = np.bincount((base + a * 3 + b).ravel(), minlength=reps * 9).reshape(reps, 3, 3) / n
    expected = conf.sum(axis=2)[:, :, None] * conf.sum(axis=1)[:, None, :]

    def kappa(weights):
        denominator = (expected * weights).sum(axis=(1, 2))
        numerator = (conf * weights).sum(axis=(1, 2))
        out = np.full(reps, np.nan)
        valid = denominator > 1e-12
        out[valid] = 1.0 - numerator[valid] / denominator[valid]
        return out

    return {
        "raw_agreement": np.mean(a == b, axis=1),
        "cohen_kappa": kappa(_IDENTITY_PENALTY),
        "quadratic_weighted_kappa": kappa(_QUADRATIC),
        "share_any_nonfull": np.mean((a != 0) | (b != 0), axis=1),
        "share_both_nonfull": np.mean((a != 0) & (b != 0), axis=1),
    }


def _number(value) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def counts(values) -> dict[str, int]:
    counter = Counter(values)
    return {label: int(counter[label]) for label in LABELS}


def summarize(
    ids: list[str],
    labels: dict[str, dict[str, str]],
    seed: int = BOOTSTRAP_SEED,
    reps: int = BOOTSTRAP_REPS,
) -> dict:
    ids = sorted(ids)
    n = len(ids)
    if n == 0:
        raise ValueError("cannot summarize an empty group")
    la = [labels["A"][i] for i in ids]
    lb = [labels["B"][i] for i in ids]
    a = np.array([INDEX[x] for x in la], dtype=int)
    b = np.array([INDEX[x] for x in lb], dtype=int)
    estimates = {k: _number(v[0]) for k, v in _statistics(a[None, :], b[None, :]).items()}
    if estimates["cohen_kappa"] is not None:
        legacy = cohen_kappa(la, lb)
        if legacy is None or not np.isclose(legacy, estimates["cohen_kappa"], atol=1e-12):
            raise RuntimeError("Cohen's kappa disagrees with src.audit.agreement")

    notes = []
    intervals = {}
    if n >= MIN_CI_N:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(reps, n))
        boot = _statistics(a[idx], b[idx])
        for metric in METRICS:
            values = boot[metric][np.isfinite(boot[metric])]
            valid = int(len(values))
            ci = None
            if estimates[metric] is not None and valid:
                low, high = np.quantile(values, [0.025, 0.975], method="linear")
                ci = [float(low), float(high)]
            intervals[metric] = {"ci95": ci, "valid_replicates": valid, "undefined_replicates": reps - valid}
            if valid < reps:
                notes.append(f"{metric}: {reps - valid}/{reps} bootstrap replicates undefined and excluded")
    else:
        notes.append("No bootstrap CI: fewer than 2 items")
        intervals = {m: {"ci95": None, "valid_replicates": 0, "undefined_replicates": 0} for m in METRICS}
    for metric in ("cohen_kappa", "quadratic_weighted_kappa"):
        if estimates[metric] is None:
            notes.append(f"{metric} is undefined because expected disagreement is zero")
    if n < SMALL_N:
        notes.append(
            f"Small sample (n={n}); descriptive only, bootstrap CIs are unstable and may understate uncertainty"
        )
    for metric in ("raw_agreement", "share_any_nonfull", "share_both_nonfull"):
        if estimates[metric] in (0.0, 1.0):
            notes.append(f"{metric} is at a boundary; its percentile bootstrap CI may be degenerate")

    matrix = [[0] * 3 for _ in range(3)]
    for x, y in zip(a, b):
        matrix[int(x)][int(y)] += 1
    return {
        "n": n,
        "small_n": n < SMALL_N,
        "counts": {"A": counts(la), "B": counts(lb)},
        "agreement_count": int(np.sum(a == b)),
        "any_nonfull_count": int(np.sum((a != 0) | (b != 0))),
        "both_nonfull_count": int(np.sum((a != 0) & (b != 0))),
        "both_fully_grounded_count": int(np.sum((a == 0) & (b == 0))),
        "estimates": estimates,
        "bootstrap": intervals,
        "confusion_matrix": {"rows": "rater_A", "columns": "rater_B", "labels": list(LABELS), "counts": matrix},
        "notes": notes,
    }


def adjudicate(
    ids: list[str],
    labels: dict[str, dict[str, str]],
    key: dict[str, dict],
    third_path: Path | None = None,
    third_id: str | None = None,
) -> tuple[dict, list[dict]]:
    disagreements = [i for i in sorted(ids) if labels["A"][i] != labels["B"][i]]
    third: dict[str, str] = {}
    errors: list[str] = []
    normalizations: list[dict] = []
    if third_path is not None:
        forbidden = {"rater_a", "rater_b", "a", "b"}
        if not third_id or not third_id.strip() or third_id.strip().lower() in forbidden:
            errors.append("third rater must be identified and must be neither rater")
        rows = read_table(third_path, ("item_id", "grounding_label"), errors)
        indexed = index_rows(rows, third_path, errors, expected=None)
        for item in disagreements:
            if item not in indexed:
                errors.append(f"{third_path}: missing adjudication for disagreement {item}")
        for item, row in indexed.items():
            if item not in key:
                errors.append(f"{third_path}: unexpected item_id {item}")
            label = normalize_label(row.get("grounding_label"), third_path, item, errors, normalizations)
            if label is not None:
                third[item] = label
    if errors:
        raise AuditValidationError(errors, normalizations)

    entries = []
    for item in disagreements:
        entries.append({
            "item_id": item,
            "model_key": key[item]["model_key"],
            "system": key[item]["system"],
            "rater_A": labels["A"][item],
            "rater_B": labels["B"][item],
            "status": "adjudicated_by_third_rater" if third_path is not None else "unresolved",
            "final_label": third[item] if third_path is not None else None,
        })
    final = []
    for item in sorted(ids):
        if labels["A"][item] == labels["B"][item]:
            final.append(labels["A"][item])
        elif third_path is not None:
            final.append(third[item])
    unresolved = len(disagreements) if third_path is None else 0
    return {
        "rule": (
            "audit/rater_instructions.md: identical labels are final; a third rater adjudicates "
            "disagreements; without a third rater disagreements remain unresolved"
        ),
        "third_rater": third_id if third_path is not None else None,
        "n_agreed": len(ids) - len(disagreements),
        "n_disagreements": len(disagreements),
        "n_unresolved": unresolved,
        "resolved_label_counts": counts(final),
        "disagreements": entries,
    }, normalizations


def analyze(
    paths: dict[str, Path],
    seed: int = BOOTSTRAP_SEED,
    reps: int = BOOTSTRAP_REPS,
    third_path: Path | None = None,
    third_id: str | None = None,
    expected: int = EXPECTED_N,
    root: Path | None = None,
) -> dict:
    if reps < 1:
        raise ValueError("bootstrap repetitions must be positive")
    key, labels, validation = validate(paths, expected)
    ids = sorted(key)
    primary = labels["round2"]
    groups = []

    def add(kind: str, model: str, system: str, subset: list[str]):
        groups.append({
            "round": "round2",
            "role": "primary",
            "group_type": kind,
            "model": model,
            "system": system,
            **summarize(subset, primary, seed=seed, reps=reps),
        })

    add("overall", "all", "all", ids)
    models = sorted({key[i]["model_key"] for i in ids})
    systems = sorted({key[i]["system"] for i in ids})
    for model in models:
        add("model", model, "all", [i for i in ids if key[i]["model_key"] == model])
    for system in systems:
        add("system", "all", system, [i for i in ids if key[i]["system"] == system])
    for model in models:
        for system in systems:
            subset = [i for i in ids if key[i]["model_key"] == model and key[i]["system"] == system]
            if subset:
                add("model_system", model, system, subset)

    adjudication, third_norm = adjudicate(ids, primary, key, third_path, third_id)
    pilot_adjudication, _ = adjudicate(ids, labels["round1"], key)
    validation["normalizations"].extend(third_norm)

    pa = [labels["round1"]["A"][i] for i in ids]
    pb = [labels["round1"]["B"][i] for i in ids]
    agree = sum(x == y for x, y in zip(pa, pb))
    ca, cb = Counter(pa), Counter(pb)
    n = len(ids)
    chance = sum(ca[l] * cb[l] for l in LABELS) / (n * n)
    matrix = [[sum(x == l1 and y == l2 for x, y in zip(pa, pb)) for l2 in LABELS] for l1 in LABELS]
    pilot = {
        "round": "round1",
        "role": "pilot",
        "group_type": "overall",
        "model": "all",
        "system": "all",
        "n": n,
        "counts": {"A": counts(pa), "B": counts(pb)},
        "agreement_count": agree,
        "estimates": {
            "raw_agreement": agree / n,
            "cohen_kappa": cohen_kappa(pa, pb) if chance < 1 else None,
        },
        "confusion_matrix": {"rows": "rater_A", "columns": "rater_B", "labels": list(LABELS), "counts": matrix},
        "reason_superseded": (
            "Pilot contexts did not show weights. Round 2 added weights and is the primary audit; "
            "pilot results are retained only for disclosure."
        ),
        "adjudication": pilot_adjudication,
    }

    def display(path: Path) -> str:
        if root is not None:
            try:
                return str(path.resolve().relative_to(root.resolve()))
            except ValueError:
                pass
        return str(path)

    provenance = {}
    all_paths = dict(paths)
    if third_path is not None:
        all_paths["third_rater"] = third_path
    for name, path in all_paths.items():
        provenance[name] = {"path": display(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    for entry in validation["normalizations"]:
        entry["file"] = display(Path(entry["file"]))

    return {
        "primary_round": "round2",
        "labels_ordinal": list(LABELS),
        "disclosure": DISCLOSURE,
        "validation": validation,
        "inputs": provenance,
        "methods": {
            "pairing": "Ratings joined by item_id; rows sorted by item_id before resampling.",
            "quadratic_weights": "Disagreement weight = (i-j)^2 / 4, with labels coded 0, 1, 2.",
            "bootstrap_seed": seed,
            "bootstrap_reps": reps,
            "ci_method": (
                "Two-sided 95% percentile bootstrap with linear quantiles. Items are resampled with "
                "replacement, keeping both raters' labels paired. Each unblinded subgroup is resampled "
                "within that subgroup using a fresh numpy.random.default_rng initialized to the same seed."
            ),
            "undefined_kappa": (
                "Kappa is null when expected disagreement is zero. Undefined bootstrap replicates are "
                "excluded for that metric and counted."
            ),
            "small_n": f"Groups with fewer than {SMALL_N} items are flagged as small; CIs require at least {MIN_CI_N} items.",
            "nonfull": "A non-full label is partially_grounded or unsupported.",
            "limitations": (
                "Item-level bootstrap treats audited items as independent and does not account for possible "
                "dependence between items from the same decision date. Subgroup analyses are descriptive."
            ),
            "scale": "All shares and agreement rates are reported on a 0-1 scale.",
        },
        "round2_primary": groups,
        "round1_pilot": pilot,
        "adjudication": adjudication,
    }


def write_outputs(result: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / CSV_NAME
    json_path = output_dir / JSON_NAME
    fields = ["round", "role", "group_type", "model", "system", "n", "small_n"]
    fields += [f"{r}_{label}" for r in ("A", "B") for label in LABELS]
    fields += ["agreement_count", "any_nonfull_count", "both_nonfull_count", "both_fully_grounded_count"]
    for metric in METRICS:
        fields += [metric, f"{metric}_ci95_low", f"{metric}_ci95_high"]
    fields += ["bootstrap_seed", "bootstrap_reps", "notes"]

    methods = result["methods"]
    rows = []
    pilot = result["round1_pilot"]
    for group in [*result["round2_primary"], pilot]:
        is_pilot = group["role"] == "pilot"
        row = {f: group.get(f, "") for f in ("round", "role", "group_type", "model", "system", "n", "small_n")}
        for r in ("A", "B"):
            for label in LABELS:
                row[f"{r}_{label}"] = group["counts"][r][label]
        for f in ("agreement_count", "any_nonfull_count", "both_nonfull_count", "both_fully_grounded_count"):
            row[f] = group.get(f, "")
        for metric in METRICS:
            estimate = group["estimates"].get(metric)
            row[metric] = "" if estimate is None else estimate
            ci = group.get("bootstrap", {}).get(metric, {}).get("ci95")
            row[f"{metric}_ci95_low"] = "" if ci is None else ci[0]
            row[f"{metric}_ci95_high"] = "" if ci is None else ci[1]
        row["bootstrap_seed"] = "" if is_pilot else methods["bootstrap_seed"]
        row["bootstrap_reps"] = "" if is_pilot else methods["bootstrap_reps"]
        row["notes"] = pilot["reason_superseded"] if is_pilot else "; ".join(group["notes"])
        rows.append(row)

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return csv_path, json_path


def check_output_dir(output_dir: Path, root: Path, paths: dict[str, Path], third: Path | None) -> None:
    resolved = output_dir.resolve()
    protected = [root / "audit_raters", root / "audit_blinded_e1"]
    protected += [PROJECT / p for p in ("src/llm", "src/models", "data/processed")]
    for folder in protected:
        folder = folder.resolve()
        if resolved == folder or folder in resolved.parents:
            raise ValueError(f"refusing to write audit results into protected directory {folder}")
    inputs = {p.resolve() for p in paths.values()}
    if third is not None:
        inputs.add(third.resolve())
    for name in (CSV_NAME, JSON_NAME):
        if (resolved / name).resolve() in inputs:
            raise ValueError("output would overwrite an input file")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=PROJECT / "audit" / "rationale_audit", help="Directory containing audit_raters and audit_blinded_e1")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "results/tables")
    parser.add_argument("--third-rater", type=Path, help="Optional CSV with third-rater adjudication for round 2")
    parser.add_argument("--third-rater-id", help="Identity of the optional third rater")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    paths = input_paths(args.root)
    try:
        if args.third_rater_id and args.third_rater is None:
            raise ValueError("--third-rater-id requires --third-rater")
        if args.third_rater is not None and args.third_rater.resolve() in {p.resolve() for p in paths.values()}:
            raise ValueError("third-rater file must be separate from the A/B files and the key")
        if args.third_rater is None:
            extra = sorted(
                p for p in (args.root / "audit_raters").glob("rater_*")
                if p.is_dir() and p.name not in ("rater_A", "rater_B") and (p / "completed_v2.csv").exists()
            )
            if extra:
                raise ValueError(f"additional rater files found: {[str(p) for p in extra]}; specify --third-rater explicitly")
        check_output_dir(args.output_dir, args.root, paths, args.third_rater)
        if args.validate_only:
            _, _, validation = validate(paths)
            print(json.dumps(validation, indent=2))
            return 0
        result = analyze(paths, third_path=args.third_rater, third_id=args.third_rater_id, root=args.root)
        csv_path, json_path = write_outputs(result, args.output_dir)
    except (AuditValidationError, ValueError) as exc:
        print(str(exc), file=os.sys.stderr)
        if isinstance(exc, AuditValidationError):
            for entry in exc.normalizations:
                print(f"Normalized label (not applied to output): {entry}", file=os.sys.stderr)
        return 2
    print(f"Validation passed. Trivial label normalizations: {len(result['validation']['normalizations'])}")
    for entry in result["validation"]["normalizations"]:
        print(json.dumps(entry))
    overall = result["round2_primary"][0]
    print(json.dumps({"round2_overall": {k: overall[k] for k in ("n", "counts", "agreement_count", "estimates", "bootstrap")},
                      "round1_pilot": {k: result["round1_pilot"][k] for k in ("counts", "agreement_count", "estimates")},
                      "unresolved_round2": result["adjudication"]["n_unresolved"]}, indent=2))
    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
