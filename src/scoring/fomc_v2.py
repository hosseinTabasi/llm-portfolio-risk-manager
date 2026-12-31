"""Exploratory D-046 E6 FOMC comparison against the same E1 cells. Descriptive only."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from src.models.combiners_b8_b9 import CANDIDATES
from src.scoring.metrics import pinball_loss
from src.scoring.protocol_extras_v2 import _cell_key, _e1_call_id, _w_arr

MAIN_MODELS = ("qwen3-8b", "granite-3.3-8b", "phi-4-mini")


def _weights(r: dict[str, Any]) -> np.ndarray:
    w = r.get("weights") or r.get("weights_final")
    if not w and r.get("status") == "imputed":
        w = {c: 1.0 / len(CANDIDATES) for c in CANDIDATES}
    a = _w_arr(w)
    if a is None or not np.all(np.isfinite(a)):
        raise ValueError(f"Missing or invalid weights for {r.get('call_id', _cell_key(r))}")
    return a


def score_fomc(
    *,
    fomc_records: list[dict[str, Any]],
    e1_by_lab: dict[str, list[dict[str, Any]]],
    baselines: pd.DataFrame,
    targets: pd.DataFrame,
    scales: dict[str, float],
    noise_e1: list[dict[str, Any]] | None = None,
    noise_records: list[dict[str, Any]] | None = None,
    strict: bool = True,
) -> list[dict[str, Any]]:
    """Paired FOMC minus E1, restricted to each cell's own weekly holding period."""
    base = {(m, s, str(r["portfolio"]), str(r["decision_date"])): r
            for lab, recs in e1_by_lab.items()
            for m, s in [(lab.rsplit("_", 1)[0], lab.rsplit("_", 1)[1])]
            for r in recs}
    # Weekly boundaries come from the full E1 calendar of that portfolio, not the 16 sampled FOMC dates.
    calendar: dict[str, set[str]] = defaultdict(set)
    for (_, _, p, d) in base:
        calendar[p].add(d)
    cal = {p: sorted(ds) for p, ds in calendar.items()}

    e1_noise = [r for r in (noise_e1 or []) if r.get("system") in ("M1", "M2")]
    by_id = {_e1_call_id(r): r for r in e1_noise}
    by_key = {_cell_key(r): r for r in e1_noise}
    noise: dict[tuple[str, str], list[float]] = defaultdict(list)
    for rr in noise_records or []:
        if rr.get("system") is not None and rr.get("system") not in ("M1", "M2"):
            continue
        b = by_id.get(str(rr.get("e1_call_id") or rr.get("call_id") or ""))
        if b is None:
            b = by_key.get(_cell_key(rr))
        if b is not None:
            a1, a2 = _w_arr(b.get("weights")), _w_arr(rr.get("weights"))
            if a1 is not None and a2 is not None:
                noise[(str(b["model_key"]), str(b["system"]))].append(float(np.abs(a1 - a2).sum()))

    c = baselines[baselines["model"].isin(CANDIDATES)].copy()
    c["forecast_date"] = c["forecast_date"].astype(str)
    t = targets.copy()
    if "forecast_date" not in t.columns:
        t["forecast_date"] = pd.to_datetime(t["date"]).dt.strftime("%Y-%m-%d")
    t["forecast_date"] = t["forecast_date"].astype(str)
    ports = sorted({str(r["portfolio"]) for r in fomc_records})
    mats: dict[str, tuple[list[str], np.ndarray, np.ndarray]] = {}
    for p in ports:
        pv = c[c["portfolio"] == p].pivot(index="forecast_date", columns="model", values="var_1d_95")[CANDIDATES]
        loss = t[t["portfolio"] == p].set_index("forecast_date")["loss_1d"].reindex(pv.index)
        keep = pv.notna().all(axis=1) & loss.notna()
        if strict and not bool(keep.all()):
            # Evaluation-window targets must exist for every origin date in the FOMC portfolios.
            raise ValueError(f"FOMC: missing forecast or loss on {int((~keep).sum())} day(s) for {p}")
        pv, loss = pv.loc[keep].sort_index(), loss.loc[keep]
        mats[p] = (list(pv.index.astype(str)), pv.to_numpy(float), loss.reindex(pv.index).to_numpy(float))

    data: dict[tuple[str, str], dict[str, Any]] = defaultdict(lambda: {"diff": [], "fomc": [], "e1": [], "l1": [], "imp": 0, "imp_e1": 0})
    seen = set()
    for r in fomc_records:
        exp = str(r.get("experiment", "")).lower()
        m, s, p, d = str(r.get("model_key")), str(r.get("system")), str(r.get("portfolio")), str(r.get("decision_date"))
        k = (m, s, p, d)
        if exp != "e6" or r.get("condition") != "fomc" or m not in MAIN_MODELS or s not in ("M1", "M2") or p not in ("P2", "P6"):
            raise ValueError(f"Unexpected --fomc record: {r.get('call_id', k)}")
        if k in seen:
            raise ValueError(f"Duplicate FOMC cell: {k}")
        seen.add(k)
        b = base.get(k)
        if b is None:
            raise ValueError(f"FOMC cell has no matching E1 cell: {k}")
        if r.get("seed") is not None and b.get("seed") is not None and int(r["seed"]) != int(b["seed"]):
            raise ValueError(f"FOMC seed differs from E1 for {k}")
        ds = cal[p]
        i = ds.index(d)
        end = ds[i + 1] if i + 1 < len(ds) else "9999-12-31"
        dates, V, L = mats[p]
        lo = bisect_left(dates, d)
        hi = bisect_left(dates, end)
        if hi <= lo:
            raise ValueError(f"FOMC cell has no evaluation days in its holding week: {k}")
        wf, wb = _weights(r), _weights(b)
        scale = max(float(scales[p]), 1e-12)
        lf = pinball_loss(L[lo:hi], V[lo:hi] @ wf, 0.95) / scale
        lb = pinball_loss(L[lo:hi], V[lo:hi] @ wb, 0.95) / scale
        g = data[(m, s)]
        g["diff"].extend((lf - lb).tolist())
        g["fomc"].extend(lf.tolist())
        g["e1"].extend(lb.tolist())
        g["l1"].append(float(np.abs(wf - wb).sum()))
        g["imp"] += int(r.get("status") == "imputed")
        g["imp_e1"] += int(b.get("status") == "imputed")

    rows: list[dict[str, Any]] = []

    def rnd(v: float) -> float:
        return round(float(v), 4)

    for s in ("M1", "M2"):
        groups = [(m, [m]) for m in MAIN_MODELS if (m, s) in data]
        present = [m for m, _ in groups]
        if present:
            groups.append(("Pooled", present))
        for label, ms in groups:
            gs = [data[(m, s)] for m in ms]
            dd = np.concatenate([np.asarray(g["diff"], float) for g in gs])
            ff = np.concatenate([np.asarray(g["fomc"], float) for g in gs])
            bb = np.concatenate([np.asarray(g["e1"], float) for g in gs])
            ll = np.concatenate([np.asarray(g["l1"], float) for g in gs])
            nf = np.asarray([v for m in ms for v in noise.get((m, s), [])], float)
            row: dict[str, Any] = {
                "check": f"E6_FOMC_exploratory_{label}_{s}_vs_E1",
                "diff_pct": rnd(100.0 * dd.mean()),
                "ci_low": None, "ci_high": None, "p_value": None, "bh_fdr_q": None,
                "verdict_uncorrected": "exploratory_descriptive",
                "note": ("EXPLORATORY; FOMC minus same E1 cells; 1d 95% pinball / dev B6 mean; "
                         "each cell's own week [t_w, t_w+1) only; negative = FOMC better; "
                         "L1 = plain sum|dw|; noise floor = temp-0 reorder, same model and system; excluded from F3"),
                "fomc_model": label,
                "fomc_system": s,
                "fomc_n_cells": int(len(ll)),
                "fomc_n_cell_days": int(len(dd)),
                "fomc_loss_norm": round(float(ff.mean()), 5),
                "fomc_e1_loss_norm": round(float(bb.mean()), 5),
                "fomc_imputed_cells": int(sum(g["imp"] for g in gs)),
                "fomc_e1_imputed_cells": int(sum(g["imp_e1"] for g in gs)),
                "fomc_median_l1": rnd(np.median(ll)),
                "fomc_mean_l1": rnd(np.mean(ll)),
                "fomc_share_l1_lt_010_pct": round(100.0 * float(np.mean(ll < 0.10)), 2),
                "noise_floor_n": int(len(nf)) if len(nf) else None,
                "noise_floor_median_l1": rnd(np.median(nf)) if len(nf) else None,
                "noise_floor_mean_l1": rnd(np.mean(nf)) if len(nf) else None,
                "noise_floor_share_l1_lt_010_pct": round(100.0 * float(np.mean(nf < 0.10)), 2) if len(nf) else None,
                "fomc_median_l1_halved": rnd(0.5 * np.median(ll)),
                "fomc_mean_l1_halved": rnd(0.5 * np.mean(ll)),
                "noise_floor_median_l1_halved": rnd(0.5 * np.median(nf)) if len(nf) else None,
                "noise_floor_mean_l1_halved": rnd(0.5 * np.mean(nf)) if len(nf) else None,
            }
            rows.append(row)
    return rows
