#!/usr/bin/env python3
"""Create a development-only validation bundle without writing to project/."""
import copy
import json
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
PROJECT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(PROJECT)]

from package import build_bundle
from src.llm import briefings_v2 as b

out = HERE / "validation"
stage = out / "input_project"
if stage.exists():
    shutil.rmtree(stage)
(stage / "data/processed").mkdir(parents=True)

# Package current source first, including its transitive dependencies.
full = build_bundle(PROJECT, HERE / "bundle")
for rel in full["files"]:
    if rel.startswith("src/"):
        dest = stage / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / "bundle" / rel, dest)

pilot = [json.loads(l) for l in (PROJECT / "data/processed/briefings_pilot.jsonl").read_text().splitlines() if l.strip()]
# Eight unchanged development briefings, distributed over dates and portfolios.
indices = [0, 5, 10, 15, 20, 25, 30, 39]
selected = [copy.deepcopy(pilot[i]) for i in indices]

ctx = b.BriefingContext()
base = selected[0]
pid, d = base["portfolio"], base["decision_date"]
f = ctx.build_features(pid, d)
named = ctx.format_data_block(pid, d, f)

# Preserve the formatting of the existing pilot briefings when constructing variants.
original_lines = base["data_block"].splitlines()
generated_lines = named.splitlines()
assert len(original_lines) == len(generated_lines)

def preserve_format(text):
    lines = text.splitlines()
    assert len(lines) == len(generated_lines)
    result = []
    for old, gen, new in zip(original_lines, generated_lines, lines):
        if new == gen:
            result.append(old)
        elif old.startswith("CANDIDATE RISK MODELS") or old.startswith("Model"):
            result.append(old)
        elif "|" in old and "|" in new and old.split("|")[0].strip().startswith("B"):
            cols = old.split("|")
            vals = new.split("|")
            result.append("|".join(
                cols[j] if vals[j].strip() == gen.split("|")[j].strip()
                else vals[j].rjust(len(cols[j]) - 1) + " "
                for j in range(len(cols))
            ))
        else:
            result.append(new)
    return "\n".join(result)


def make(exp, cond, data=None, systems=None, temp=0.0, feats=None, extra=None):
    r = copy.deepcopy(base)
    r.update(experiment=exp, condition=cond, systems=systems or ["M1", "M2"], temperature=temp)
    r["seed"] = b.derived_seed(f"{exp}|{cond}|{pid}|{d}|dev-check")
    if data is not None:
        r["data_block"] = data
    if feats is not None:
        r["b6_var95_bps"] = feats["b6_var95_bps"]
        r["cand_var95_bps"] = {k: feats["candidates"][k]["var95_bps"] for k in r["cand_var95_bps"]}
        r["cand_exc60"] = {k: feats["candidates"][k]["exc60"] for k in r["cand_exc60"]}
    if extra:
        r.update(extra)
    return r


anon = preserve_format(ctx.format_data_block(pid, d, f, anonymize=True, week_label="WEEK_01"))
e2 = [
    make("e2", "dev_anon", anon),
    make("e2", "probe_dev_mem", systems=["MEM_PROBE"], extra={"p_desc": b.PORTFOLIO_DESCRIPTIONS[pid]}),
    make("e2", "probe_anon_id", anon, systems=["ID_PROBE"]),
]
anon = preserve_format(ctx.format_data_block(pid, d, f, anonymize=True, week_label="WEEK_01"))
stress, header = b.apply_stress_perturbation(f, "PT1")
e4 = [
    make("e4", "R2", temp=0.7),
    make("e4", "PT1", preserve_format(ctx.format_data_block(pid, d, stress)), feats=stress),
]
e6 = [
    make("e6", "top1", systems=["TOP1"]),
    make("e6", "qwen3_4b"),
]

for exp, rows in {"pilot": selected, "e2": e2, "e4": e4, "e6": e6}.items():
    for r in rows:
        assert "2020-01-02" <= r["decision_date"] <= "2022-05-31"
    (stage / "data/processed" / f"briefings_{exp}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )

m = build_bundle(stage, out / "bundle", dataset_slug="agentic-risk-v2-dev-validation")
print(json.dumps({"bundle_id": m["bundle_id"], "files": len(m["files"]), "counts": m["counts"]}, indent=2))
