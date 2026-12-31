"""Protocol-v2 analysis helpers added on branch scoring-v2 (post-freeze scoring completion).

Covers: analysis lock, multi-file Kaggle JSONL loading, pooled daily panel with exact 1/(M*P) weights
and cell-matched valid-only differentials, bootstrap p-values, sensitivity "verified" rule,
E3 M2 revise / no-change revisions, probe thresholds, 10d vol metrics, TOP1 conversion, and
D-044/D-045 temperature-0 reorder noise-floor diagnostic (plain L1 primary + halved secondary).
"""
from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.models.combiners_b8_b9 import CANDIDATES, DEV_END, PRE_START
from src.scoring.metrics import pinball_loss, qlike_loss

REPO_ROOT = Path(__file__).resolve().parents[2]
UNLOCK_ENV = "SCORING_UNLOCK_TEST"
UNLOCK_TOKEN = "protocol-v2-frozen-analysis-unlocked"


class AnalysisLockError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- multi-file JSONL loader
def resolve_jsonl_paths(spec: Path | str | Sequence[Path | str] | None) -> list[Path]:
    """Resolve a single path, comma-separated paths, glob pattern, directory, or sequence of paths to sorted JSONL files."""
    if spec is None:
        return []
    raw_items: list[str] = []
    if isinstance(spec, (Path, str)):
        raw_items = [p.strip() for p in str(spec).split(",") if p.strip()]
    else:
        for item in spec:
            raw_items.extend(p.strip() for p in str(item).split(",") if p.strip())

    found: list[Path] = []
    seen: set[Path] = set()
    for item in raw_items:
        p = Path(item)
        if any(ch in item for ch in ("*", "?", "[")):
            matches = sorted(Path(m) for m in glob.glob(item))
        elif p.is_dir():
            matches = sorted(p.glob("*.jsonl"))
        elif p.exists():
            matches = [p]
        else:
            matches = []
        for m in matches:
            rm = m.resolve()
            if rm not in seen and m.is_file():
                seen.add(rm)
                found.append(m)
    return found


def load_jsonl_inputs(spec: Path | str | Sequence[Path | str] | None) -> list[dict[str, Any]]:
    """Load JSONL records from a single file, directory, glob pattern, or list of files."""
    records: list[dict[str, Any]] = []
    for p in resolve_jsonl_paths(spec):
        for line in p.read_text().splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


# ----------------------------------------------------------------------------- lock
def window_touches_test(start: str, end: str) -> bool:
    """True if [start, end] overlaps any pre-cutoff or post-cutoff date (>= PRE_START and > DEV_END)."""
    return str(end) > DEV_END and str(start) <= "9999-12-31" and str(end) >= PRE_START


def assert_scoring_allowed(
    windows: list[tuple[str, str]],
    out_dir: Path,
    unlocked: bool = False,
    input_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Analysis lock (PROTOCOL_v2 Sec. 6).

    Scoring any pre-cutoff/post-cutoff window requires an explicit unlock (CLI flag AND env token).
    Unlocked runs must also write outside the repository. Mock/dev runs (all windows <= DEV_END)
    are always allowed but must write outside the repository.
    """
    out_res = Path(out_dir).resolve()
    inside_repo = out_res == REPO_ROOT or REPO_ROOT in out_res.parents
    touches = any(window_touches_test(a, b) for a, b in windows)
    env_ok = os.environ.get(UNLOCK_ENV) == UNLOCK_TOKEN
    if touches and not (unlocked and env_ok):
        raise AnalysisLockError(
            "ANALYSIS LOCK: refusing to score test-window (pre/post-cutoff) data. "
            f"Unlock requires --unlock-test-scoring AND {UNLOCK_ENV}={UNLOCK_TOKEN}."
        )
    if inside_repo:
        raise AnalysisLockError(f"Refusing to write scoring outputs inside the repository: {out_res}")
    return {"touches_test_window": touches, "unlocked": bool(unlocked and env_ok), "out_dir": str(out_res)}


def assert_records_within_dev(records: list[dict[str, Any]], label: str) -> None:
    bad = sorted({str(r.get("decision_date")) for r in records if str(r.get("decision_date")) > DEV_END})
    if bad:
        raise AnalysisLockError(f"Mock/dev run: {label} contains post-dev decision dates {bad[:3]}...")


# ----------------------------------------------------------------------------- panels
def normalized_cell_losses(
    fc_df: pd.DataFrame, targets_df: pd.DataFrame, scales: dict[str, float]
) -> pd.DataFrame:
    if len(fc_df) == 0:
        return pd.DataFrame(columns=["forecast_date", "portfolio", "norm"])
    f = fc_df.copy()
    f["forecast_date"] = f["forecast_date"].astype(str)
    t = targets_df.copy()
    if "forecast_date" not in t.columns:
        t["forecast_date"] = pd.to_datetime(t["date"]).dt.strftime("%Y-%m-%d")
    m = f.merge(t[["forecast_date", "portfolio", "loss_1d"]], on=["forecast_date", "portfolio"], how="inner")
    if len(m) == 0:
        return pd.DataFrame(columns=["forecast_date", "portfolio", "norm"])
    ql = pinball_loss(m["loss_1d"].to_numpy(dtype=float), m["var_1d_95"].to_numpy(dtype=float), 0.95)
    m["norm"] = ql / np.maximum(m["portfolio"].map(scales).to_numpy(dtype=float), 1e-12)
    return m[["forecast_date", "portfolio", "norm"]]


def pooled_llm_panel(
    cell_by_model: dict[str, pd.DataFrame], portfolios: list[str] | None = None
) -> pd.Series:
    """Exact protocol pooling: d_t = 1/(M*P) sum_m sum_p norm_{m,p,t}.

    Implemented as: per model, mean over the P portfolios; then mean over the M models.
    """
    per_model = []
    for m, cells in cell_by_model.items():
        if len(cells) == 0:
            continue
        c = cells if portfolios is None else cells[cells["portfolio"].isin(portfolios)]
        if len(c):
            per_model.append(c.groupby("forecast_date")["norm"].mean())
    if not per_model:
        return pd.Series(dtype=float)
    return pd.concat(per_model, axis=1).mean(axis=1).sort_index()


def pooled_diff_vs_b6(
    cell_by_model: dict[str, pd.DataFrame],
    b6_cells: pd.DataFrame,
    portfolios: list[str] | None = None,
) -> pd.Series:
    """Exact cell-matched daily differential vs B6:
        d_t = mean_{(m,p) available on day t} (norm_{m,p,t} - norm_{B6,p,t}).

    When all M*P cells are present, this equals pooled_llm_panel - baseline_panel(b6_cells) identically.
    When valid_only=True omits imputed (m, p) weeks, each valid LLM cell is matched strictly against
    the SAME portfolio's B6 cell on the SAME day (avoiding cross-portfolio subset bias).
    """
    b6 = b6_cells if portfolios is None else b6_cells[b6_cells["portfolio"].isin(portfolios)]
    b6_sub = b6[["forecast_date", "portfolio", "norm"]].rename(columns={"norm": "norm_b6"})
    parts = []
    for m, cells in cell_by_model.items():
        if len(cells) == 0:
            continue
        c = cells if portfolios is None else cells[cells["portfolio"].isin(portfolios)]
        merged = c.merge(b6_sub, on=["forecast_date", "portfolio"], how="inner")
        if len(merged):
            merged["diff"] = merged["norm"] - merged["norm_b6"]
            parts.append(merged[["forecast_date", "diff"]])
    if not parts:
        return pd.Series(dtype=float)
    all_diffs = pd.concat(parts, ignore_index=True)
    return all_diffs.groupby("forecast_date")["diff"].mean().sort_index()


def baseline_panel(cells: pd.DataFrame, portfolios: list[str] | None = None) -> pd.Series:
    if len(cells) == 0:
        return pd.Series(dtype=float)
    c = cells if portfolios is None else cells[cells["portfolio"].isin(portfolios)]
    if len(c) == 0:
        return pd.Series(dtype=float)
    return c.groupby("forecast_date")["norm"].mean().sort_index()


def diff(a: pd.Series, b: pd.Series) -> np.ndarray:
    cm = a.index.intersection(b.index)
    return (a.loc[cm] - b.loc[cm]).to_numpy(dtype=float)


def boot_p_two_sided(boot_stats: np.ndarray) -> float:
    """Two-sided percentile bootstrap p-value testing H0: theta = 0 from uncentered bootstrap draws."""
    b = np.asarray(boot_stats, dtype=float)
    b = b[np.isfinite(b)]
    if len(b) == 0:
        return float("nan")
    p = 2.0 * min(float(np.mean(b <= 0.0)), float(np.mean(b >= 0.0)))
    return float(min(1.0, max(p, 1.0 / (len(b) + 1))))


def mbb_indices(T: int, block_len: int, n_boot: int, seed: int) -> np.ndarray:
    bl = min(max(int(block_len), 1), T)
    nb = int(math.ceil(T / bl))
    rng = np.random.default_rng(seed)
    st = rng.integers(0, max(1, T - bl + 1), size=(n_boot, nb))
    return (st[:, :, None] + np.arange(bl)[None, None, :]).reshape(n_boot, -1)[:, :T]


def did_with_ci(
    a_left_1: np.ndarray,
    a_left_2: np.ndarray | None,
    a_right_1: np.ndarray,
    a_right_2: np.ndarray | None,
    block_len: int = 15,
    n_boot: int = 5000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Generic DiD. If second arrays given, within-window paired difference (left_1 - left_2) etc.
    Windows are disjoint in time, so the two windows are resampled independently with 15d MBB.
    """
    L1 = np.asarray(a_left_1, float)
    R1 = np.asarray(a_right_1, float)
    if a_left_2 is not None:
        n = min(len(L1), len(a_left_2))
        L = L1[:n] - np.asarray(a_left_2, float)[:n]
    else:
        L = L1
    if a_right_2 is not None:
        n = min(len(R1), len(a_right_2))
        R = R1[:n] - np.asarray(a_right_2, float)[:n]
    else:
        R = R1
    L = L[np.isfinite(L)]
    R = R[np.isfinite(R)]
    if len(L) < 3 or len(R) < 3:
        return {"estimate": None, "ci_low": None, "ci_high": None, "p_boot": None}
    est = float(np.mean(L) - np.mean(R))
    il = mbb_indices(len(L), block_len, n_boot, seed)
    ir = mbb_indices(len(R), block_len, n_boot, seed + 1)
    bs = L[il].mean(axis=1) - R[ir].mean(axis=1)
    return {
        "estimate": round(est, 6),
        "ci_low": round(float(np.quantile(bs, 0.025)), 6),
        "ci_high": round(float(np.quantile(bs, 0.975)), 6),
        "p_boot": round(boot_p_two_sided(bs), 6),
    }


def paired_mean_ci(d: np.ndarray, block_len: int = 15, n_boot: int = 5000, seed: int = 20261231) -> dict[str, Any]:
    a = np.asarray(d, float)
    a = a[np.isfinite(a)]
    if len(a) < 3:
        return {"estimate": None, "ci_low": None, "ci_high": None, "p_boot": None}
    est = float(np.mean(a))
    ix = mbb_indices(len(a), block_len, n_boot, seed)
    bs = a[ix].mean(axis=1)
    return {
        "estimate": round(est, 6),
        "ci_low": round(float(np.quantile(bs, 0.025)), 6),
        "ci_high": round(float(np.quantile(bs, 0.975)), 6),
        "p_boot": round(boot_p_two_sided(bs), 6),
    }


# ----------------------------------------------------------------------------- sensitivity
def sensitivity_verified(
    primary: dict[str, dict[str, Any]],
    sens: dict[str, dict[str, Any]],
    f2_primary_reject: bool,
    f2_sens_reject: bool,
    tol_pp: float = 1.0,
) -> dict[str, Any]:
    """Pre-specified sensitivity verification rule (D-043):
    - F1 verified for a system (pooled M1 or pooled M2) iff its own F1 verdict is unchanged AND
      its own pooled % diff vs B6 shifts by < 1.0 pp.
    - F2 verified iff the F2 rejection decision is unchanged AND both M1 and M2 shifts are < 1.0 pp.
    """
    out: dict[str, Any] = {}
    shifts = {}
    for s in ("M1", "M2"):
        sh = abs(float(sens[s]["pct_diff_vs_b6"]) - float(primary[s]["pct_diff_vs_b6"]))
        shifts[s] = sh
        same = sens[s]["verdict"] == primary[s]["verdict"]
        out[f"F1_{s}"] = {
            "primary_verdict": primary[s]["verdict"],
            "sensitivity_verdict": sens[s]["verdict"],
            "primary_pct_diff_vs_b6": primary[s]["pct_diff_vs_b6"],
            "sensitivity_pct_diff_vs_b6": sens[s]["pct_diff_vs_b6"],
            "abs_shift_pp": round(sh, 4),
            "verified": bool(same and sh < tol_pp),
        }
    out["F2"] = {
        "primary_reject": bool(f2_primary_reject),
        "sensitivity_reject": bool(f2_sens_reject),
        "abs_shift_M1_pp": round(shifts["M1"], 4),
        "abs_shift_M2_pp": round(shifts["M2"], 4),
        "verified": bool((f2_primary_reject == f2_sens_reject) and shifts["M1"] < tol_pp and shifts["M2"] < tol_pp),
    }
    return out


# ----------------------------------------------------------------------------- E3
def _w_arr(w: dict[str, float] | None) -> np.ndarray | None:
    if not w:
        return None
    a = np.array([float(w.get(c, 0.0)) for c in CANDIDATES], dtype=float)
    s = a.sum()
    return a / s if s > 0 else None


def m2_revision_stats(m1_records: list[dict[str, Any]], m2_records: list[dict[str, Any]], tol: float = 1e-9) -> dict[str, Any]:
    m1 = {(str(r.get("model_key", "")), r["portfolio"], str(r["decision_date"])): r for r in m1_records}
    n = len(m2_records)
    revise = 0
    revise_nochange = 0
    keep_changed = 0
    l1s = []
    for r in m2_records:
        a = m1.get((str(r.get("model_key", "")), r["portfolio"], str(r["decision_date"])))
        w2 = _w_arr(r.get("weights"))
        w1 = _w_arr(a.get("weights")) if a else None
        l1 = float(np.sum(np.abs(w2 - w1))) if (w1 is not None and w2 is not None) else float("nan")
        if np.isfinite(l1):
            l1s.append(l1)
        if r.get("action") == "revise":
            revise += 1
            if np.isfinite(l1) and l1 <= tol:
                revise_nochange += 1
        elif r.get("action") == "keep" and np.isfinite(l1) and l1 > tol:
            keep_changed += 1
    return {
        "n_m2": n,
        "m2_revise_rate_pct": round(100.0 * revise / n, 2) if n else None,
        "m2_revise_nochange_n": revise_nochange,
        "m2_revise_nochange_pct_of_revisions": round(100.0 * revise_nochange / revise, 2) if revise else None,
        "m2_keep_but_changed_n": keep_changed,
        "m2_mean_l1_vs_m1": round(float(np.mean(l1s)), 4) if l1s else None,
    }


# ----------------------------------------------------------------------------- probes
def probe_threshold_label(pct: float | None) -> str:
    if pct is None or not np.isfinite(pct):
        return "n/a"
    if pct < 10.0:
        return "near_chance(<10%)"
    if pct > 25.0:
        return "residual_fingerprinting_flag(>25%)"
    return "intermediate[10%,25%]"


# ----------------------------------------------------------------------------- vol metrics
def vol_metrics(fc_df: pd.DataFrame, targets_df: pd.DataFrame) -> dict[str, Any]:
    t = targets_df.copy()
    if "forecast_date" not in t.columns:
        t["forecast_date"] = pd.to_datetime(t["date"]).dt.strftime("%Y-%m-%d")
    rv_col = "rv10_sum" if "rv10_sum" in t.columns else ("rv_10d" if "rv_10d" in t.columns else None)
    if rv_col is None:
        return {}
    f = fc_df.copy()
    f["forecast_date"] = f["forecast_date"].astype(str)
    m = f.merge(t[["forecast_date", "portfolio", rv_col]], on=["forecast_date", "portfolio"], how="inner").dropna(subset=[rv_col, "vol_10d"])
    if len(m) == 0:
        return {}
    rv = np.maximum(m[rv_col].to_numpy(float), 1e-12)
    sh = np.maximum(m["vol_10d"].to_numpy(float), 1e-8)
    return {
        "qlike_10d": round(float(np.mean(qlike_loss(rv, sh))), 5),
        "vol_mse_10d": round(float(np.mean((np.sqrt(rv) - sh) ** 2)), 8),
    }


def top1_to_weights(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in records:
        sel = r.get("selected_model") or (r.get("parsed_json") or {}).get("selected_model")
        if sel in CANDIDATES:
            w = {c: (1.0 if c == sel else 0.0) for c in CANDIDATES}
            out.append({**r, "weights": w, "status": r.get("status", "valid")})
        elif r.get("weights"):
            out.append(r)
        else:
            out.append({**r, "weights": {c: 1.0 / 9.0 for c in CANDIDATES}, "status": "imputed"})
    return out


# ----------------------------------------------------------------------------- temperature-0 reorder noise floor (D-044, D-045)
def _e1_call_id(r: dict[str, Any]) -> str:
    return str(r.get("call_id") or f"{r.get('experiment', 'e1')}|{r['model_key']}|{r['system']}|{r.get('condition', '')}|{r['portfolio']}|{r['decision_date']}")


def _cell_key(r: dict[str, Any]) -> tuple[str, str, str, str]:
    return (str(r.get("model_key", "")), str(r.get("system", "")), str(r.get("portfolio", "")), str(r.get("decision_date", "")))


def noise_floor_diagnostic(
    e1_records: list[dict[str, Any]],
    repeat_records: list[dict[str, Any]],
    models: tuple[str, ...] = ("qwen3-8b", "granite-3.3-8b", "phi-4-mini"),
) -> dict[str, Any]:
    """Secondary diagnostic (D-044, D-045): rerun of the 36 E4 cells at temperature 0 with identical E1 prompts and
    seeds (M1 and M2, 3 models = 216 calls) in a different call order. Compares each repeat with its E1 record.

    Repeat records carry the E1 call_id in 'e1_call_id' or 'call_id' (with fallback matching by
    (model_key, system, portfolio, decision_date) for ordinary e4-noise-1/results/e1_*.jsonl outputs).
    Primary L1 = sum_k |w_repeat,k - w_E1,k| (plain L1, matching dev-check parity and E4/PT3 per D-045);
    halved L1 = 0.5 * sum_k |w_repeat,k - w_E1,k| is co-reported as secondary columns.
    """
    e1_m12 = [r for r in e1_records if r.get("system") in ("M1", "M2")]
    e1_by_id = {_e1_call_id(r): r for r in e1_m12}
    e1_by_key = {_cell_key(r): r for r in e1_m12}
    rows: list[dict[str, Any]] = []
    unmatched = 0
    for rr in repeat_records:
        if rr.get("system") is not None and rr.get("system") not in ("M1", "M2"):
            continue
        ref_id = str(rr.get("e1_call_id") or rr.get("call_id") or "")
        base = e1_by_id.get(ref_id) or e1_by_key.get(_cell_key(rr))
        if base is None or not rr.get("weights") or not base.get("weights"):
            unmatched += 1
            continue
        a = _w_arr(base["weights"])
        b = _w_arr(rr["weights"])
        if a is None or b is None:
            unmatched += 1
            continue
        l1_plain = float(np.sum(np.abs(a - b)))
        rows.append({
            "model": str(base["model_key"]),
            "system": str(base["system"]),
            "l1": l1_plain,
            "l1_halved": 0.5 * l1_plain,
        })

    def summ(sel: list[dict[str, Any]]) -> dict[str, Any]:
        v = np.array([x["l1"] for x in sel], dtype=float)
        vh = np.array([x["l1_halved"] for x in sel], dtype=float)
        if len(v) == 0:
            return {
                "n": 0, "median_l1": None, "mean_l1": None, "share_l1_lt_010_pct": None,
                "median_l1_halved": None, "mean_l1_halved": None, "share_l1_lt_010_pct_halved": None,
            }
        return {
            "n": int(len(v)),
            "median_l1": round(float(np.median(v)), 4),
            "mean_l1": round(float(np.mean(v)), 4),
            "share_l1_lt_010_pct": round(100.0 * float(np.mean(v < 0.10)), 2),
            "median_l1_halved": round(float(np.median(vh)), 4),
            "mean_l1_halved": round(float(np.mean(vh)), 4),
            "share_l1_lt_010_pct_halved": round(100.0 * float(np.mean(vh < 0.10)), 2),
        }

    per_model = {m: summ([x for x in rows if x["model"] == m]) for m in models}
    per_model_system = {f"{m}|{s}": summ([x for x in rows if x["model"] == m and x["system"] == s]) for m in models for s in ("M1", "M2")}
    return {
        "n_repeat_records": len(repeat_records),
        "n_matched": len(rows),
        "n_unmatched": unmatched,
        "expected_calls": 216,
        "l1_definition": "sum_k |w_repeat - w_E1| (plain L1 per D-045; halved 0.5*sum|dw| co-reported)",
        "per_model": per_model,
        "per_model_system": per_model_system,
        "overall": summ(rows),
        "note": "Secondary diagnostic; noise floor for interpreting PT1-PT4 (especially PT3). No effect on primary results.",
    }
