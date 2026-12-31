"""Synchronous per-round batched agent harness for S1, S2, S3, and S4."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from src.agents.backends import LLMBackend, LLMRequest
from src.agents.prompts import (
    EncodingMode,
    build_repair_prompt,
    build_s1_prompt,
    build_s2_prompt,
    build_s3_role_prompt,
    build_s4_prompt,
)
from src.agents.schema import NUMERIC_FORECAST_FIELDS, ForecastRecord
from src.agents.tools import ToolCache, ToolExecutor
from src.agents.validate_output import extract_json_object, validate_forecast
from src.data.pit_access import PITDataset


@dataclass
class CellSpec:
    run_id: str
    experiment: str
    method: str  # S1, S2, S3, S4
    portfolio: str
    forecast_date: str
    window: str
    condition: str = "named"
    repeat: int = 1


def _populate_record(
    spec: CellSpec,
    backend: LLMBackend,
    encoding: EncodingMode,
    prompt_hash: str,
    prompt_version: str,
    raw_text: str,
    val_res,
    status: str,
    n_calls: int,
    in_tok: int,
    out_tok: int,
    lat_s: float,
    leakage_attempt: bool,
) -> ForecastRecord:
    rec = ForecastRecord(
        run_id=spec.run_id,
        experiment=spec.experiment,
        method=spec.method,
        model_key=backend.info.model_key,
        model_id_returned=backend.info.model_id_returned,
        portfolio=spec.portfolio,
        forecast_date=spec.forecast_date,
        window=spec.window,
        condition=spec.condition,
        repeat=spec.repeat,
        prompt_version=prompt_version,
        prompt_hash=prompt_hash,
        status=status,
        flags=list(val_res.flags) if val_res else [],
        n_calls=n_calls,
        input_tokens=in_tok,
        output_tokens=out_tok,
        latency_s=round(lat_s, 4),
        gpu_type=backend.info.gpu_type,
        attention_backend=backend.info.attention_backend,
        engine=backend.info.engine,
        encoding=encoding,
        leakage_attempt=leakage_attempt,
    )
    if val_res and val_res.valid and val_res.parsed:
        for k in NUMERIC_FORECAST_FIELDS:
            setattr(rec, k, float(val_res.parsed[k]))
        rec.top_risk_contributors = val_res.parsed.get("top_risk_contributors")
        rec.rationale = val_res.parsed.get("rationale")
        rec.evidence_ids = val_res.parsed.get("evidence_ids")
        rec.s4_raw_multipliers = val_res.s4_raw_multipliers
    return rec


def run_batch_cells(
    cells: list[CellSpec],
    dataset: PITDataset,
    backend: LLMBackend,
    *,
    anchors_b6: dict[tuple[str, str], dict[str, float]] | None = None,
    precomputed_baselines: dict[tuple[str, str, str], dict[str, float]] | None = None,
    tool_cache: ToolCache | None = None,
    encoding: EncodingMode = "bps",
    concise_rationale: bool = True,
    max_tool_rounds: int = 5,
    max_new_tokens: int = 512,
    seed: int = 20261230,
) -> list[ForecastRecord]:
    """Run a homogeneous or mixed batch of S1-S4 cells using synchronous per-round batching."""
    anchors_b6 = anchors_b6 or {}
    cache = tool_cache if tool_cache is not None else ToolCache()
    results: list[ForecastRecord] = []

    by_method: dict[str, list[CellSpec]] = {}
    for c in cells:
        by_method.setdefault(c.method, []).append(c)

    # --- S1: single batched round + batched repair ---
    if "S1" in by_method:
        s1_cells = by_method["S1"]
        built = [
            build_s1_prompt(dataset.view(c.forecast_date, anonymized=(c.condition == "anon")), c.portfolio, encoding, concise_rationale)
            for c in s1_cells
        ]
        reqs = [
            LLMRequest(
                messages=[{"role": "system", "content": bp.system}, {"role": "user", "content": bp.user}],
                max_new_tokens=max_new_tokens, seed=seed,
                meta={"method": "S1", "portfolio": c.portfolio, "cell_id": f"{c.portfolio}|{c.forecast_date}|{c.repeat}"},
            )
            for c, bp in zip(s1_cells, built)
        ]
        resps = backend.generate_batch(reqs)
        need_repair = []
        states = []
        for idx, (c, bp, resp) in enumerate(zip(s1_cells, built, resps)):
            anchor = anchors_b6.get((c.portfolio, c.forecast_date))
            vr = validate_forecast(resp.text, is_s4=False, anchor=anchor)
            states.append([c, bp, resp.text, vr, 1, resp.input_tokens, resp.output_tokens, resp.latency_s, False, "valid" if vr.valid else "technical_failure"])
            if not vr.valid:
                need_repair.append(idx)
        if need_repair:
            rep_reqs = [
                LLMRequest(
                    messages=reqs[i].messages + [
                        {"role": "assistant", "content": states[i][2]},
                        {"role": "user", "content": build_repair_prompt(states[i][2], states[i][3].reasons, is_s4=False)},
                    ],
                    max_new_tokens=max_new_tokens, seed=seed,
                    meta={"method": "S1", "portfolio": s1_cells[i].portfolio, "is_repair": True},
                )
                for i in need_repair
            ]
            rep_resps = backend.generate_batch(rep_reqs)
            for i, rresp in zip(need_repair, rep_resps):
                c = s1_cells[i]
                vr = validate_forecast(rresp.text, is_s4=False, anchor=anchors_b6.get((c.portfolio, c.forecast_date)))
                states[i][2] = rresp.text
                states[i][3] = vr
                states[i][4] += 1
                states[i][5] += rresp.input_tokens
                states[i][6] += rresp.output_tokens
                states[i][7] += rresp.latency_s
                states[i][9] = "repaired" if vr.valid else "technical_failure"
        for st in states:
            results.append(_populate_record(st[0], backend, encoding, st[1].prompt_hash, st[1].prompt_version, st[2], st[3], st[9], st[4], st[5], st[6], st[7], st[8]))

    # --- S2 and S4: synchronous per-round tool loop + batched repair ---
    for m in ("S2", "S4"):
        if m not in by_method:
            continue
        m_cells = by_method[m]
        is_s4 = (m == "S4")
        views = [dataset.view(c.forecast_date, anonymized=(c.condition == "anon")) for c in m_cells]
        execs = [ToolExecutor(v, cache=cache, precomputed_baselines=precomputed_baselines) for v in views]
        built = []
        for c, v in zip(m_cells, views):
            if is_s4:
                anc = anchors_b6.get((c.portfolio, c.forecast_date)) or {
                    "var_1d_95": 0.015, "var_1d_99": 0.025, "var_1d_975": 0.020,
                    "var_10d_95": 0.048, "var_10d_99": 0.075, "var_10d_975": 0.062,
                    "es_1d_975": 0.027, "es_10d_975": 0.085, "vol_10d": 0.032, "p_drawdown_10d": 0.20,
                }
                built.append(build_s4_prompt(v, c.portfolio, anc, encoding, concise_rationale, max_tool_rounds))
            else:
                built.append(build_s2_prompt(v, c.portfolio, encoding, concise_rationale, max_tool_rounds))

        convs = [[{"role": "system", "content": bp.system}, {"role": "user", "content": bp.user}] for bp in built]
        active = list(range(len(m_cells)))
        final_texts = [""] * len(m_cells)
        n_calls = [0] * len(m_cells)
        in_toks = [0] * len(m_cells)
        out_toks = [0] * len(m_cells)
        lats = [0.0] * len(m_cells)

        for r_idx in range(max_tool_rounds + 1):
            if not active:
                break
            reqs = [
                LLMRequest(
                    messages=convs[i], max_new_tokens=max_new_tokens, seed=seed,
                    meta={"method": m, "portfolio": m_cells[i].portfolio, "round": r_idx, "cell_id": f"{m_cells[i].portfolio}|{m_cells[i].forecast_date}|{m_cells[i].repeat}"},
                )
                for i in active
            ]
            resps = backend.generate_batch(reqs)
            next_active = []
            for i, resp in zip(active, resps):
                n_calls[i] += 1
                in_toks[i] += resp.input_tokens
                out_toks[i] += resp.output_tokens
                lats[i] += resp.latency_s
                obj, err = extract_json_object(resp.text)
                if err is None and isinstance(obj, dict) and "tool" in obj and r_idx < max_tool_rounds:
                    tname = str(obj["tool"])
                    targs = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else {}
                    t_out = execs[i].execute(tname, targs)
                    convs[i].append({"role": "assistant", "content": resp.text})
                    convs[i].append({"role": "user", "content": f"Tool result ({tname}): {t_out}"})
                    next_active.append(i)
                else:
                    final_texts[i] = resp.text
            active = next_active

        vrs = []
        need_repair = []
        for i, c in enumerate(m_cells):
            anc = anchors_b6.get((c.portfolio, c.forecast_date))
            vr = validate_forecast(final_texts[i], is_s4=is_s4, anchor=anc)
            vrs.append(vr)
            if not vr.valid:
                need_repair.append(i)
        statuses = ["valid" if vr.valid else "technical_failure" for vr in vrs]

        if need_repair:
            rep_reqs = [
                LLMRequest(
                    messages=convs[i] + [
                        {"role": "assistant", "content": final_texts[i]},
                        {"role": "user", "content": build_repair_prompt(final_texts[i], vrs[i].reasons, is_s4=is_s4)},
                    ],
                    max_new_tokens=max_new_tokens, seed=seed,
                    meta={"method": m, "portfolio": m_cells[i].portfolio, "is_repair": True},
                )
                for i in need_repair
            ]
            rep_resps = backend.generate_batch(rep_reqs)
            for i, rresp in zip(need_repair, rep_resps):
                n_calls[i] += 1
                in_toks[i] += rresp.input_tokens
                out_toks[i] += rresp.output_tokens
                lats[i] += rresp.latency_s
                vr = validate_forecast(rresp.text, is_s4=is_s4, anchor=anchors_b6.get((m_cells[i].portfolio, m_cells[i].forecast_date)))
                final_texts[i] = rresp.text
                vrs[i] = vr
                statuses[i] = "repaired" if vr.valid else "technical_failure"

        for i, c in enumerate(m_cells):
            results.append(_populate_record(
                c, backend, encoding, built[i].prompt_hash, built[i].prompt_version,
                final_texts[i], vrs[i], statuses[i], n_calls[i], in_toks[i], out_toks[i], lats[i],
                execs[i].leakage_attempt or bool(views[i].leakage_attempts),
            ))

    # --- S3: 4 synchronous batched role rounds + batched repair ---
    if "S3" in by_method:
        s3_cells = by_method["S3"]
        views = [dataset.view(c.forecast_date, anonymized=(c.condition == "anon")) for c in s3_cells]
        n = len(s3_cells)
        n_calls = [0] * n
        in_toks = [0] * n
        out_toks = [0] * n
        lats = [0.0] * n
        drafts = [""] * n
        critics = [""] * n
        revs = [""] * n
        aggs = [""] * n
        hashes = [""] * n
        versions = [""] * n

        def _run_role(role: str, prev_drafts: list[str], prev_critics: list[str]) -> list[str]:
            reqs = []
            for i, (c, v) in enumerate(zip(s3_cells, views)):
                b_out = None
                if role == "analyst":
                    anc = anchors_b6.get((c.portfolio, c.forecast_date))
                    b_out = {"B6": anc} if anc else {}
                bp = build_s3_role_prompt(
                    role, v, c.portfolio,
                    baseline_outputs=b_out,
                    analyst_draft=prev_drafts[i],
                    critic_comments=prev_critics[i],
                    encoding=encoding,
                    concise_rationale=concise_rationale,
                )
                if role == "analyst":
                    hashes[i] = bp.prompt_hash
                    versions[i] = bp.prompt_version
                reqs.append(LLMRequest(
                    messages=[{"role": "system", "content": bp.system}, {"role": "user", "content": bp.user}],
                    max_new_tokens=max_new_tokens, seed=seed,
                    meta={"method": "S3", "role": role, "portfolio": c.portfolio, "cell_id": f"{c.portfolio}|{c.forecast_date}|{c.repeat}"},
                ))
            resps = backend.generate_batch(reqs)
            texts = []
            for i, r in enumerate(resps):
                n_calls[i] += 1
                in_toks[i] += r.input_tokens
                out_toks[i] += r.output_tokens
                lats[i] += r.latency_s
                texts.append(r.text)
            return texts

        drafts = _run_role("analyst", drafts, critics)
        critics = _run_role("critic", drafts, critics)
        revs = _run_role("revision", drafts, critics)
        aggs = _run_role("aggregator", revs, critics)

        vrs = [validate_forecast(aggs[i], is_s4=False, anchor=anchors_b6.get((s3_cells[i].portfolio, s3_cells[i].forecast_date))) for i in range(n)]
        statuses = ["valid" if vr.valid else "technical_failure" for vr in vrs]
        need_repair = [i for i, vr in enumerate(vrs) if not vr.valid]
        if need_repair:
            rep_reqs = [
                LLMRequest(
                    messages=[
                        {"role": "system", "content": "Output only valid JSON."},
                        {"role": "user", "content": build_repair_prompt(aggs[i], vrs[i].reasons, is_s4=False)},
                    ],
                    max_new_tokens=max_new_tokens, seed=seed,
                    meta={"method": "S3", "role": "aggregator", "portfolio": s3_cells[i].portfolio, "is_repair": True},
                )
                for i in need_repair
            ]
            rep_resps = backend.generate_batch(rep_reqs)
            for i, rresp in zip(need_repair, rep_resps):
                n_calls[i] += 1
                in_toks[i] += rresp.input_tokens
                out_toks[i] += rresp.output_tokens
                lats[i] += rresp.latency_s
                vr = validate_forecast(rresp.text, is_s4=False, anchor=anchors_b6.get((s3_cells[i].portfolio, s3_cells[i].forecast_date)))
                aggs[i] = rresp.text
                vrs[i] = vr
                statuses[i] = "repaired" if vr.valid else "technical_failure"

        for i, c in enumerate(s3_cells):
            results.append(_populate_record(
                c, backend, encoding, hashes[i], versions[i],
                aggs[i], vrs[i], statuses[i], n_calls[i], in_toks[i], out_toks[i], lats[i],
                bool(views[i].leakage_attempts),
            ))

    return results
