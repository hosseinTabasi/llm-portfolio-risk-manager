"""Day 5 convex combination & zero-cost benchmark builder (Spec v2 Sections 4.4, 5.0, 5.6).

Strictly follows uniform origin-date convention:
- forecast_date is origin date t (predicting t+1 for 1d, t+1..t+10 for 10d).
- Weekly weights decided at t_w apply to origin dates t_w .. t_{w+1} - 1.
- Linear combination for VaR, ES, and p_drawdown_10d; variance pooling sqrt(sum w_k * vol_k^2) for vol_10d.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.models.baselines import derived_seed
from src.models.combiners_b8_b9 import (
    ALL_TARGET_COLS,
    CANDIDATES,
    LINEAR_COLS,
    update_b9_hedge_weights,
)
from src.scoring.metrics import pinball_loss

EQUAL_W_ARR = np.full(len(CANDIDATES), 1.0 / len(CANDIDATES), dtype=float)
EQUAL_W_DICT = {k: 1.0 / len(CANDIDATES) for k in CANDIDATES}
VALID_STATUSES = frozenset({"valid", "valid_normalized", "valid_renormalized"})


def combine_candidate_rows(
    cand_df: pd.DataFrame,
    weights_by_port_date: dict[tuple[str, str], dict[str, float]],
    model_label: str,
    meta_by_port_date: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Apply daily (portfolio, forecast_date) weight dicts to 9 candidate models in cand_df.

    Returns one combined row per (portfolio, forecast_date) present in weights_by_port_date,
    preserving decision_date and status metadata when provided.
    """
    sub = cand_df[cand_df["model"].isin(CANDIDATES)].copy()
    sub["forecast_date"] = sub["forecast_date"].astype(str)
    pivots: dict[str, pd.DataFrame] = {}
    for col in ALL_TARGET_COLS:
        pivots[col] = sub.pivot(index=["portfolio", "forecast_date"], columns="model", values=col)[CANDIDATES]

    win_map = {}
    if "window" in sub.columns:
        win_map = sub.drop_duplicates(["portfolio", "forecast_date"]).set_index(["portfolio", "forecast_date"])["window"].to_dict()

    idx = pivots[ALL_TARGET_COLS[0]].index
    keys = [k for k in idx if k in weights_by_port_date]
    cols = ["forecast_date", "portfolio", "model", "window", "decision_date", "status", *ALL_TARGET_COLS]
    if not keys:
        return pd.DataFrame(columns=cols)

    W = np.array([[float(weights_by_port_date[k][c]) for c in CANDIDATES] for k in keys], dtype=float)
    W = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)

    meta = meta_by_port_date or {}
    out_data: dict[str, Any] = {
        "portfolio": [k[0] for k in keys],
        "forecast_date": [k[1] for k in keys],
        "model": [model_label] * len(keys),
        "window": [win_map.get(k, "") for k in keys],
        "decision_date": [meta.get(k, {}).get("decision_date", "") for k in keys],
        "status": [meta.get(k, {}).get("status", "valid") for k in keys],
    }
    for col in LINEAR_COLS:
        mat = pivots[col].loc[keys].to_numpy(dtype=float)
        out_data[col] = np.sum(W * mat, axis=1)

    vol_mat = pivots["vol_10d"].loc[keys].to_numpy(dtype=float)
    out_data["vol_10d"] = np.sqrt(np.maximum(np.sum(W * (vol_mat ** 2), axis=1), 0.0))

    return pd.DataFrame(out_data)[cols]


def expand_weekly_weights_to_daily(
    weekly_records: list[dict[str, Any]],
    all_origin_dates: list[str],
    hold_step: int = 1,
    valid_only: bool = False,
    sensitivity_band: tuple[float, float] | None = None,
    return_meta: bool = False,
) -> Any:
    """Expand weekly decision weights to daily (portfolio, forecast_date) map.

    Args:
        weekly_records: Raw call log dicts (portfolio, decision_date, weights, status, raw_sum).
        all_origin_dates: Sorted list of trading dates in the evaluation window.
        hold_step: 1=weekly (default), 2=biweekly, 4=monthly (E6 robustness).
        valid_only: If True, exclude imputed cells WITHOUT carrying prior weeks' weights forward.
        sensitivity_band: Optional (low, high) e.g. (0.8, 1.2) — per the protocol, replace any cell whose
            raw_sum falls outside [low, high] with equal-weight B6.
        return_meta: If True, return (daily_weights, daily_meta).
    """
    by_port: dict[str, list[dict[str, Any]]] = {}
    for r in weekly_records:
        by_port.setdefault(r["portfolio"], []).append(r)

    daily_map: dict[tuple[str, str], dict[str, float]] = {}
    daily_meta: dict[tuple[str, str], dict[str, Any]] = {}
    sorted_dates = sorted(set(str(d) for d in all_origin_dates))
    for pid, recs in by_port.items():
        # Deduplicate by decision_date (keep last if repeated) and sort chronologically BEFORE computing intervals
        dedup = {str(x["decision_date"]): x for x in recs}
        recs_sorted = [dedup[d] for d in sorted(dedup)]
        if hold_step > 1:
            recs_sorted = recs_sorted[::hold_step]
        dec_dates = [str(x["decision_date"]) for x in recs_sorted]
        for i, rec in enumerate(recs_sorted):
            d_start = dec_dates[i]
            d_end = dec_dates[i + 1] if i + 1 < len(dec_dates) else "9999-12-31"
            eff_status = rec.get("status", "valid")
            if valid_only and eff_status not in VALID_STATUSES:
                # Explicitly omit this week's days [d_start, d_end) instead of stretching week i-1 over them
                continue
            w = rec.get("weights") or rec.get("weights_final") or EQUAL_W_DICT
            raw_s = rec.get("raw_sum")
            if sensitivity_band is not None and (raw_s is None or raw_s < sensitivity_band[0] or raw_s > sensitivity_band[1]):
                if valid_only:
                    # Sensitivity valid-only series excludes out-of-band cells; keep the week's boundaries.
                    continue
                w = EQUAL_W_DICT
                eff_status = "sensitivity_b6"
            for d in sorted_dates:
                if d_start <= d < d_end:
                    daily_map[(pid, d)] = {c: float(w[c]) for c in CANDIDATES}
                    daily_meta[(pid, d)] = {"decision_date": d_start, "status": eff_status}
    if return_meta:
        return daily_map, daily_meta
    return daily_map


def build_b9_smooth_forecasts(
    cand_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    weekly_decision_dates: list[str],
    dev_b6_mean_ql95_by_port: dict[str, float],
    eta: float = 1.0,
    gamma: float = 0.02,
    model_label: str = "B9_smooth",
) -> tuple[pd.DataFrame, dict[str, list[dict[str, Any]]]]:
    """Zero-GPU E6 robustness combiner: smooth Hedge B9_smooth(eta=1.0, gamma=0.02) (D-039)."""
    sub = cand_df[cand_df["model"].isin(CANDIDATES)].copy()
    sub["forecast_date"] = sub["forecast_date"].astype(str)
    tgt = targets_df.copy()
    if "forecast_date" not in tgt.columns:
        tgt["forecast_date"] = pd.to_datetime(tgt["date"]).dt.strftime("%Y-%m-%d")
    merged = sub.merge(
        tgt[["forecast_date", "portfolio", "loss_1d"]],
        on=["forecast_date", "portfolio"],
        how="inner",
    )
    merged["ql95"] = pinball_loss(merged["loss_1d"].to_numpy(dtype=float), merged["var_1d_95"].to_numpy(dtype=float), 0.95)

    all_dates = sorted(sub["forecast_date"].unique().tolist())
    decs = sorted(set(str(d) for d in weekly_decision_dates))
    ports = sorted(sub["portfolio"].unique().tolist())

    daily_weights: dict[tuple[str, str], dict[str, float]] = {}
    daily_meta: dict[tuple[str, str], dict[str, Any]] = {}
    weight_history: dict[str, list[dict[str, Any]]] = {p: [] for p in ports}

    for pid in ports:
        p_ql = merged[merged["portfolio"] == pid].pivot(index="forecast_date", columns="model", values="ql95")[CANDIDATES].sort_index()
        w = EQUAL_W_ARR.copy()
        dev_scale = float(dev_b6_mean_ql95_by_port[pid])
        prev_dec = None
        for i, d_w in enumerate(decs):
            if prev_dec is not None:
                wk_slice = p_ql.loc[(p_ql.index >= prev_dec) & (p_ql.index < d_w)]
                if len(wk_slice) > 0:
                    wk_mean = np.nanmean(wk_slice.to_numpy(dtype=float), axis=0)
                    if np.all(np.isfinite(wk_mean)):
                        w = update_b9_hedge_weights(w, wk_mean, dev_scale, eta=eta, gamma=gamma)
            w_dict = {c: float(w[j]) for j, c in enumerate(CANDIDATES)}
            weight_history[pid].append({"portfolio": pid, "decision_date": d_w, "weights": w_dict})
            d_next = decs[i + 1] if i + 1 < len(decs) else "9999-12-31"
            for d in all_dates:
                if d_w <= d < d_next:
                    daily_weights[(pid, d)] = w_dict
                    daily_meta[(pid, d)] = {"decision_date": d_w, "status": "valid"}
            prev_dec = d_w

    fc = combine_candidate_rows(cand_df, daily_weights, model_label=model_label, meta_by_port_date=daily_meta)
    return fc, weight_history


def solve_oracle_static_weights(
    cand_df: pd.DataFrame,
    targets_df: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    """Spec 5.0(3b): Ex-post optimal static convex combination per portfolio via SLSQP."""
    sub = cand_df[cand_df["model"].isin(CANDIDATES)].copy()
    sub["forecast_date"] = sub["forecast_date"].astype(str)
    tgt = targets_df.copy()
    if "forecast_date" not in tgt.columns:
        tgt["forecast_date"] = pd.to_datetime(tgt["date"]).dt.strftime("%Y-%m-%d")

    out_w: dict[str, dict[str, float]] = {}
    for pid, g in sub.groupby("portfolio"):
        piv = g.pivot(index="forecast_date", columns="model", values="var_1d_95")[CANDIDATES].dropna()
        t_sub = tgt[tgt["portfolio"] == pid].set_index("forecast_date")["loss_1d"].reindex(piv.index).dropna()
        common = piv.index.intersection(t_sub.index)
        if len(common) < 5:
            out_w[pid] = dict(EQUAL_W_DICT)
            continue
        V = piv.loc[common].to_numpy(dtype=float)
        L = t_sub.loc[common].to_numpy(dtype=float)

        def obj(w: np.ndarray) -> float:
            q = V @ w
            return float(np.mean(pinball_loss(L, q, 0.95)))

        # Start from both equal weights and best single candidate; keep best feasible solution
        best_single = int(np.argmin([obj(np.eye(len(CANDIDATES))[j]) for j in range(len(CANDIDATES))]))
        starts = [EQUAL_W_ARR.copy(), np.eye(len(CANDIDATES))[best_single]]
        best_w = EQUAL_W_ARR.copy()
        best_val = obj(best_w)
        for x0 in starts:
            val0 = obj(x0)
            if val0 < best_val:
                best_val, best_w = val0, x0.copy()
            res = minimize(
                obj,
                x0=x0,
                method="SLSQP",
                bounds=[(0.0, 1.0)] * len(CANDIDATES),
                constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
                options={"maxiter": 300, "ftol": 1e-10},
            )
            if res.x is not None and np.all(np.isfinite(res.x)):
                w_cand = np.clip(res.x, 0.0, 1.0)
                s_cand = float(np.sum(w_cand))
                if s_cand > 1e-12:
                    w_cand = w_cand / s_cand
                    v_cand = obj(w_cand)
                    if v_cand < best_val:
                        best_val, best_w = v_cand, w_cand
        out_w[pid] = {c: float(best_w[j]) for j, c in enumerate(CANDIDATES)}
    return out_w


def build_zero_cost_benchmarks(
    cand_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    llm_weekly_records: list[dict[str, Any]],
    all_origin_dates: list[str],
    dev_b6_mean_ql95_by_port: dict[str, float] | None = None,
    n_perm: int = 500,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Build Spec 5.0 zero-cost reference benchmarks:
    - P_SHUF: 500-permutation weekly shuffle of LLM weights per (model, system, portfolio)
    - P_DIR: 500-draw weekly i.i.d. Dirichlet(1,...,1) weights
    - ORACLE_WK: ex-post best single model each week
    - ORACLE_STATIC: ex-post optimal static convex combination via SLSQP

    Returns dict with forecast DataFrames ('P_SHUF', 'P_DIR', 'ORACLE_WK', 'ORACLE_STATIC')
    plus 'mc_summary' holding the 500-draw mean and 95% MC intervals of scale-normalized daily loss.
    """
    sub = cand_df[cand_df["model"].isin(CANDIDATES)].copy()
    sub["forecast_date"] = sub["forecast_date"].astype(str)
    tgt = targets_df.copy()
    if "forecast_date" not in tgt.columns:
        tgt["forecast_date"] = pd.to_datetime(tgt["date"]).dt.strftime("%Y-%m-%d")

    sorted_dates = sorted(set(str(d) for d in all_origin_dates))
    by_port: dict[str, list[dict[str, Any]]] = {}
    for r in llm_weekly_records:
        by_port.setdefault(r["portfolio"], []).append(r)

    port_var_mats: dict[str, tuple[list[str], np.ndarray, np.ndarray, float]] = {}
    for pid in sorted(by_port):
        piv = sub[sub["portfolio"] == pid].pivot(index="forecast_date", columns="model", values="var_1d_95")[CANDIDATES].reindex(sorted_dates).dropna()
        t_s = tgt[tgt["portfolio"] == pid].set_index("forecast_date")["loss_1d"].reindex(piv.index).dropna()
        common = piv.index.intersection(t_s.index).tolist()
        if common:
            scale = float((dev_b6_mean_ql95_by_port or {}).get(pid, 1.0))
            port_var_mats[pid] = (
                common,
                piv.loc[common].to_numpy(dtype=float),
                t_s.loc[common].to_numpy(dtype=float),
                max(scale, 1e-12),
            )

    # Group weekly records by (model, system, portfolio): P_SHUF permutes each group's own
    # weekly weight vectors (protocol 5.0; seed label "placebo_shuf|model|sys|pid|rep").
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in llm_weekly_records:
        gk = (str(r.get("model_key", "NA")), str(r.get("system", "NA")), str(r["portfolio"]))
        groups.setdefault(gk, []).append(r)

    group_week: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray, list[str]]] = {}
    for gk, recs in groups.items():
        pid = gk[2]
        if pid not in port_var_mats:
            continue
        recs_s = sorted(recs, key=lambda x: str(x["decision_date"]))
        decs = [str(r["decision_date"]) for r in recs_s]
        W_mat = np.array([[float((r.get("weights") or r.get("weights_final") or EQUAL_W_DICT)[c]) for c in CANDIDATES] for r in recs_s], dtype=float)
        W_mat = W_mat / np.maximum(W_mat.sum(axis=1, keepdims=True), 1e-12)
        dates_p = port_var_mats[pid][0]
        w_idx = np.zeros(len(dates_p), dtype=int)
        for i, d0 in enumerate(decs):
            d1 = decs[i + 1] if i + 1 < len(decs) else "9999-12-31"
            for j, d in enumerate(dates_p):
                if d0 <= d < d1:
                    w_idx[j] = i
        group_week[gk] = (w_idx, W_mat, decs)

    # Portfolio decision-week grid for P_DIR (seed label "placebo_dir|pid|week|rep"; independent of model/system)
    port_decs: dict[str, tuple[np.ndarray, list[str]]] = {}
    rep0_gk_by_port: dict[str, tuple[str, str, str]] = {}
    for pid in sorted(port_var_mats):
        gks = sorted(g for g in group_week if g[2] == pid)
        if not gks:
            continue
        rep0_gk_by_port[pid] = gks[0]
        decs = group_week[gks[0]][2]
        dates_p = port_var_mats[pid][0]
        w_idx = np.zeros(len(dates_p), dtype=int)
        for i, d0 in enumerate(decs):
            d1 = decs[i + 1] if i + 1 < len(decs) else "9999-12-31"
            for j, d in enumerate(dates_p):
                if d0 <= d < d1:
                    w_idx[j] = i
        port_decs[pid] = (w_idx, decs)

    n_reps = max(int(n_perm), 1)
    shuf_rep_means = np.zeros(n_reps, dtype=float)
    dir_rep_means = np.zeros(n_reps, dtype=float)
    shuf_group_means: dict[tuple[str, str], list[list[float]]] = {}
    first_shuf_recs: list[dict[str, Any]] = []
    first_dir_recs: list[dict[str, Any]] = []
    seed_labels_used: dict[str, str] = {}

    for rep in range(n_reps):
        shuf_losses = []
        for gk in sorted(group_week):
            model, sys_name, pid = gk
            dates_p, V, L, scale = port_var_mats[pid]
            w_idx, W_mat, decs = group_week[gk]
            label = f"placebo_shuf|{model}|{sys_name}|{pid}|{rep}"
            if rep == 0:
                seed_labels_used.setdefault("P_SHUF_example", label)
            rng_s = np.random.default_rng(derived_seed(label))
            perm = rng_s.permutation(W_mat.shape[0])
            q_shuf = np.sum(V * W_mat[perm[w_idx]], axis=1)
            gl = pinball_loss(L, q_shuf, 0.95) / scale
            shuf_losses.append(gl)
            if rep == 0:
                shuf_group_means.setdefault((model, sys_name), []).append([])
                if gk == rep0_gk_by_port.get(pid):
                    recs_s = sorted(groups[gk], key=lambda x: str(x["decision_date"]))
                    for i_w, r in enumerate(recs_s):
                        first_shuf_recs.append({**r, "weights": {c: float(W_mat[perm[i_w], j]) for j, c in enumerate(CANDIDATES)}})
        if shuf_losses:
            shuf_rep_means[rep] = float(np.mean(np.concatenate(shuf_losses)))

        dir_losses = []
        for pid in sorted(port_decs):
            dates_p, V, L, scale = port_var_mats[pid]
            w_idx, decs = port_decs[pid]
            W_dir = np.zeros((len(decs), len(CANDIDATES)), dtype=float)
            for i_w, wk in enumerate(decs):
                label = f"placebo_dir|{pid}|{wk}|{rep}"
                if rep == 0 and i_w == 0:
                    seed_labels_used.setdefault("P_DIR_example", label)
                W_dir[i_w] = np.random.default_rng(derived_seed(label)).dirichlet(np.ones(len(CANDIDATES)))
            q_dir = np.sum(V * W_dir[w_idx], axis=1)
            dir_losses.append(pinball_loss(L, q_dir, 0.95) / scale)
            if rep == 0:
                gk0 = rep0_gk_by_port[pid]
                recs_s = sorted(groups[gk0], key=lambda x: str(x["decision_date"]))
                for i_w, r in enumerate(recs_s):
                    first_dir_recs.append({**r, "portfolio": pid, "weights": {c: float(W_dir[i_w, j]) for j, c in enumerate(CANDIDATES)}})
        if dir_losses:
            dir_rep_means[rep] = float(np.mean(np.concatenate(dir_losses)))

    shuf_map, shuf_meta = expand_weekly_weights_to_daily(first_shuf_recs, sorted_dates, return_meta=True)
    p_shuf = combine_candidate_rows(cand_df, shuf_map, model_label="P_SHUF", meta_by_port_date=shuf_meta)

    dir_map, dir_meta = expand_weekly_weights_to_daily(first_dir_recs, sorted_dates, return_meta=True)
    p_dir = combine_candidate_rows(cand_df, dir_map, model_label="P_DIR", meta_by_port_date=dir_meta)

    # ORACLE_WK: ex-post best single model each week (deduplicated per portfolio x decision_date)
    merged = sub.merge(tgt[["forecast_date", "portfolio", "loss_1d"]], on=["forecast_date", "portfolio"], how="inner")
    merged["ql95"] = pinball_loss(merged["loss_1d"].to_numpy(dtype=float), merged["var_1d_95"].to_numpy(dtype=float), 0.95)
    oracle_recs = []
    for pid, recs in by_port.items():
        unique_decs = sorted({str(r["decision_date"]) for r in recs})
        p_ql = merged[merged["portfolio"] == pid].pivot(index="forecast_date", columns="model", values="ql95")[CANDIDATES].sort_index()
        for i, d0 in enumerate(unique_decs):
            d1 = unique_decs[i + 1] if i + 1 < len(unique_decs) else "9999-12-31"
            sl = p_ql.loc[(p_ql.index >= d0) & (p_ql.index < d1)]
            if len(sl) > 0:
                best_k = str(sl.mean(axis=0).idxmin())
                w = {c: (1.0 if c == best_k else 0.0) for c in CANDIDATES}
            else:
                w = dict(EQUAL_W_DICT)
            oracle_recs.append({"portfolio": pid, "decision_date": d0, "status": "valid", "weights": w})
    ow_map, ow_meta = expand_weekly_weights_to_daily(oracle_recs, sorted_dates, return_meta=True)
    p_oracle_wk = combine_candidate_rows(cand_df, ow_map, model_label="ORACLE_WK", meta_by_port_date=ow_meta)

    # ORACLE_STATIC: ex-post optimal static convex combination via SLSQP
    static_w = solve_oracle_static_weights(sub, tgt)
    static_map: dict[tuple[str, str], dict[str, float]] = {}
    static_meta: dict[tuple[str, str], dict[str, Any]] = {}
    for pid in by_port:
        w_p = static_w.get(pid, EQUAL_W_DICT)
        for d in sorted_dates:
            static_map[(pid, d)] = w_p
            static_meta[(pid, d)] = {"decision_date": sorted_dates[0], "status": "valid"}
    p_oracle_static = combine_candidate_rows(cand_df, static_map, model_label="ORACLE_STATIC", meta_by_port_date=static_meta)

    return {
        "P_SHUF": p_shuf,
        "P_DIR": p_dir,
        "ORACLE_WK": p_oracle_wk,
        "ORACLE_STATIC": p_oracle_static,
        "oracle_static_weights": static_w,
        "mc_summary": {
            "n_perm": n_reps,
            "seed_labels": {
                "P_SHUF": "placebo_shuf|model|sys|pid|rep",
                "P_DIR": "placebo_dir|pid|week|rep (week = decision_date)",
                "master_seed": "20261230",
                **seed_labels_used,
            },
            "P_SHUF_groups": sorted(f"{m}|{sy}" for (m, sy) in shuf_group_means),
            "P_SHUF_rep_means": [round(float(x), 6) for x in shuf_rep_means],
            "P_DIR_rep_means": [round(float(x), 6) for x in dir_rep_means],
            "P_SHUF_norm_mean": round(float(np.mean(shuf_rep_means)), 5),
            "P_SHUF_norm_ci95": [round(float(np.quantile(shuf_rep_means, 0.025)), 5), round(float(np.quantile(shuf_rep_means, 0.975)), 5)],
            "P_DIR_norm_mean": round(float(np.mean(dir_rep_means)), 5),
            "P_DIR_norm_ci95": [round(float(np.quantile(dir_rep_means, 0.025)), 5), round(float(np.quantile(dir_rep_means, 0.975)), 5)],
        },
    }
