"""Publication-ready vector PDF figure generators for Spec v2 (F1-F6)."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

from src.models.combiners_b8_b9 import CANDIDATES

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "pdf.fonttype": 42,
})


def plot_f1_architecture(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 2.8))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 2.8)
    ax.axis("off")

    boxes = [
        (0.2, 0.7, 1.8, 1.4, "#E8F1FA", "#1F4E79", "1. Weekly PIT Briefing\n(<= t_w close)\nPortfolio stats,\nFRED/ALFRED macro,\n9-model trailing QL/Exc"),
        (2.35, 0.7, 1.75, 1.4, "#FFF4E5", "#B45309", "2. M1 Proposer\n(Single LLM)\nOutputs regime,\nrationale & weights\nL1 norm on [0.25, 4.0]"),
        (4.45, 0.7, 1.85, 1.4, "#FCE8E6", "#991B1B", "3. M2 Critic Agent\n(No B8/B9 Leakage)\nAudits Effective_N,\nVaR95 vs B6, Exc60;\nkeep or revise"),
        (6.65, 0.7, 1.65, 1.4, "#E6F4EA", "#137333", "4. Convex Combo\n(Hold t_w..t_{w+1}-1)\nLinear VaR/ES/p_dd\nVariance-pooled\n10d volatility"),
        (8.65, 0.7, 1.65, 1.4, "#F3E8FD", "#5B21B6", "5. Daily Evaluation\n(Post-Cutoff 404d)\nPinball, FZ0, QLIKE,\nBSS, HLN-DM, TOST,\nIUT, MCS, Overlays"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.6, color="#111827")

    for x0, x1 in [(2.05, 2.30), (4.15, 4.40), (6.35, 6.60), (8.35, 8.60)]:
        ax.annotate("", xy=(x1, 1.4), xytext=(x0, 1.4), arrowprops=dict(arrowstyle="->", color="#374151", lw=1.5))

    ax.set_title("Figure 1: Weekly Point-in-Time LLM Portfolio Risk-Manager Pipeline (Spec v2)", fontsize=10.5, fontweight="bold", pad=6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def plot_f2_forest_vs_b6(t3_df: pd.DataFrame, out_path: Path) -> None:
    sub = t3_df[t3_df["diff_vs_b6_pct"].notna()].copy()
    sub = sub[sub["method"] != "B6"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, max(3.5, 0.35 * len(sub) + 1.2)))
    ax.axvspan(-5.0, 5.0, color="#E5E7EB", alpha=0.6, label="+/-5% TOST equivalence band")
    ax.axvline(0.0, color="#111827", linestyle="--", linewidth=1.0)

    y_pos = np.arange(len(sub))
    x = sub["diff_vs_b6_pct"].to_numpy(dtype=float)
    lo = sub["ci_low"].astype(float).fillna(pd.Series(x, index=sub.index)).to_numpy(dtype=float)
    hi = sub["ci_high"].astype(float).fillna(pd.Series(x, index=sub.index)).to_numpy(dtype=float)
    xerr = np.vstack([np.maximum(0.0, x - lo), np.maximum(0.0, hi - x)])

    colors = ["#1D4ED8" if "M2" in str(m) else ("#059669" if "M1" in str(m) else "#6B7280") for m in sub["method"]]
    for i in range(len(sub)):
        ax.errorbar(x[i], y_pos[i], xerr=[[xerr[0, i]], [xerr[1, i]]], fmt="o", color=colors[i], capsize=3, markersize=5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["method"].tolist(), fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Daily 1d 95% VaR Pinball Loss Difference vs. B6 (%) [Negative = Better]")
    ax.set_title("Figure 2: Post-Cutoff Accuracy vs. Equal-Weight B6 (95% MBB CI & +/-5% TOST Band)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def plot_f3_leakage_bars(t5_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    if len(t5_df) == 0:
        ax.text(0.5, 0.5, "No E2 leakage records available", ha="center", va="center")
    else:
        labels = [f"{r['model']}\n{r['system']}" for _, r in t5_df.iterrows()]
        x = np.arange(len(labels))
        w = 0.2
        for j, (col, lbl, colr) in enumerate([
            ("A_pre_named", "Pre-Cutoff Named", "#1D4ED8"),
            ("A_pre_anon", "Pre-Cutoff Anon", "#60A5FA"),
            ("A_post_named", "Post-Cutoff Named", "#059669"),
            ("A_post_anon", "Post-Cutoff Anon", "#6EE7B7"),
        ]):
            vals = t5_df[col].fillna(0.0).to_numpy(dtype=float)
            ax.bar(x + (j - 1.5) * w, vals, width=w, label=lbl, color=colr)
        ax.axhline(0.0, color="#111827", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Advantage vs. B6 (% Dev B6 Loss, + = Better)")
        ax.legend(ncol=2, frameon=True)
    ax.set_title("Figure 3: E2 Temporal & Entity Leakage Control (Pre/Post x Named/Anon)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def plot_f4_weight_and_reliability(
    weekly_shares_by_method: dict[str, dict[str, float]],
    reliability_probs: np.ndarray,
    reliability_outcomes: np.ndarray,
    out_path: Path,
) -> None:
    """Legacy summary bar + reliability helper kept for backwards compatibility."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    methods = list(weekly_shares_by_method.keys())
    if methods:
        x = np.arange(len(methods))
        bottom = np.zeros(len(methods))
        cmap = plt.get_cmap("tab10")
        for j, c in enumerate(CANDIDATES):
            vals = np.array([weekly_shares_by_method[m].get(c, 0.0) for m in methods], dtype=float)
            ax1.bar(x, vals, bottom=bottom, label=c, color=cmap(j % 10), width=0.55)
            bottom += vals
        ax1.set_xticks(x)
        ax1.set_xticklabels(methods, fontsize=8, rotation=15)
        ax1.set_ylim(0, 1.02)
        ax1.set_ylabel("Mean Model Weight Share")
        ax1.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    ax1.set_title("Mean Candidate Weight Allocation")
    _draw_reliability(ax2, {"Pooled M2 (10-bin)": (reliability_probs, reliability_outcomes)})
    fig.suptitle("Figure 4: Weight Dynamics & 10-Day Drawdown Calibration (E3)", fontsize=10.5, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def _draw_reliability(
    ax: Any,
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    styles = [
        ("#1D4ED8", "o-", 1.7),
        ("#059669", "s--", 1.3),
        ("#6B7280", "^:", 1.2),
        ("#DC2626", "d-.", 1.2),
    ]
    max_val = 0.35
    for idx, (label, (probs, outcomes)) in enumerate(curves.items()):
        p = np.asarray(probs, dtype=float)
        y = np.asarray(outcomes, dtype=float)
        if len(p) < 10:
            continue
        edges = np.quantile(p, np.linspace(0, 1, 11))
        bx, by = [], []
        for i in range(10):
            mask = (p >= edges[i]) & (p <= edges[i + 1] if i == 9 else p < edges[i + 1])
            if np.any(mask):
                bx.append(float(np.mean(p[mask])))
                by.append(float(np.mean(y[mask])))
        if bx:
            max_val = max(max_val, max(bx), max(by))
            col, fmt, lw = styles[idx % len(styles)]
            ax.plot(bx, by, fmt, color=col, lw=lw, markersize=4.5, label=label)
    lim = min(1.0, max(0.50, round(max_val * 1.15, 2)))
    ax.plot([0, lim], [0, lim], "k--", lw=1.0, label="Perfect calibration")
    ax.set_xlim(0.0, lim)
    ax.set_ylim(0.0, lim)
    ax.set_xlabel("Predicted 10-Day Drawdown Probability")
    ax.set_ylabel("Realized Frequency")
    ax.set_title("10-Day Drawdown Reliability (10-Bin)")
    ax.legend(loc="upper left", frameon=True, fontsize=7.5)
    ax.grid(linestyle=":", alpha=0.5)


def plot_f4_evolution_and_reliability(
    weekly_by_method: dict[str, pd.DataFrame],
    reliability_probs: np.ndarray,
    reliability_outcomes: np.ndarray,
    out_path: Path,
    extra_reliability: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> None:
    """Spec 5.3 / 11.1 Figure 4: dual-panel layout.
    Left column: vertically stacked weekly model-weight area charts for M1, M2, B9 sharing x-axis and legend.
    Right column: 10-bin 10-day drawdown reliability diagram.
    """
    methods = [m for m in weekly_by_method if len(weekly_by_method[m])]
    n_left = max(len(methods), 1)
    fig = plt.figure(figsize=(10.5, 4.8))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.25)
    left_gs = outer[0].subgridspec(n_left, 1, hspace=0.28)
    cmap = plt.get_cmap("tab10")
    colors = [cmap(k % 10) for k in range(len(CANDIDATES))]

    handles, labels = None, None
    for j, m in enumerate(methods):
        ax = fig.add_subplot(left_gs[j, 0])
        df = weekly_by_method[m].sort_index()
        x = np.arange(len(df))
        ax.stackplot(x, *[df[c].to_numpy(float) for c in CANDIDATES], labels=CANDIDATES, colors=colors)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlim(0, max(len(df) - 1, 1))
        ax.set_ylabel("Share", fontsize=8)
        ax.set_title(f"{m} — Weekly Candidate Weights", fontsize=8.8, pad=2)
        if j == 0:
            handles, labels = ax.get_legend_handles_labels()
        if j < len(methods) - 1:
            ax.set_xticklabels([])
        else:
            step = max(1, len(df) // 6)
            ticks = list(range(0, len(df), step))
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(df.index[t])[:7] for t in ticks], fontsize=7.5)
            ax.set_xlabel("Decision Week (YYYY-MM)")

    if not methods:
        ax = fig.add_subplot(left_gs[0, 0])
        ax.text(0.5, 0.5, "No weekly weight history available", ha="center", va="center")

    ax2 = fig.add_subplot(outer[1])
    rel_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {"Pooled M2": (reliability_probs, reliability_outcomes)}
    if extra_reliability:
        for k, v in extra_reliability.items():
            rel_curves[k] = v
    _draw_reliability(ax2, rel_curves)

    if handles and labels:
        fig.legend(handles, labels, ncol=9, loc="lower center", bbox_to_anchor=(0.36, 0.01), fontsize=7, frameon=True)
    fig.suptitle("Figure 4: Weekly Weight Evolution (M1, M2, B9) & 10-Day Drawdown Reliability (E3)", fontsize=10.5, fontweight="bold", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.89, bottom=0.14)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def plot_f5_stress_responses(t7_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    if len(t7_df) == 0:
        ax.text(0.5, 0.5, "No E4 stress records available", ha="center", va="center")
    else:
        labels = [f"{r['model']}\n{r['system']}" for _, r in t7_df.iterrows()]
        x = np.arange(len(labels))
        w = 0.2
        for j, (col, lbl, colr) in enumerate([
            ("pt1_pass_pct", "PT1 Vol Shock", "#DC2626"),
            ("pt2_pass_pct", "PT2 Corr/Credit", "#D97706"),
            ("pt3_invariance_pct", "PT3 Neutral Inv.", "#059669"),
            ("pt4_flag_pct", "PT4 Contradict Flag", "#7C3AED"),
        ]):
            vals = t7_df[col].fillna(0.0).to_numpy(dtype=float)
            ax.bar(x + (j - 1.5) * w, vals, width=w, label=lbl, color=colr)
        ax.axhline(50.0, color="#374151", linestyle="--", lw=0.9, label="50% chance")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Pass / Invariance / Flag Rate (%)")
        ax.legend(ncol=3, loc="upper right", fontsize=7.5, frameon=True)
    ax.set_title("Figure 5: E4 Controlled Stress-Testing Responses (PT1-PT4)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def plot_f6_regimes_and_overlays(
    regime_rows: list[dict[str, Any]],
    equity_curves: dict[str, pd.Series],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    if regime_rows:
        df_r = pd.DataFrame(regime_rows)
        x = np.arange(len(df_r))
        w = 0.35
        ax1.bar(x - w / 2, df_r["mean_high_pct"].fillna(0.0), width=w, label="High-Vol Regime", color="#DC2626")
        ax1.bar(x + w / 2, df_r["mean_low_pct"].fillna(0.0), width=w, label="Low-Vol Regime", color="#2563EB")
        ax1.axhline(0.0, color="#111827", lw=0.9)
        ax1.set_xticks(x)
        ax1.set_xticklabels(df_r["method"].tolist(), fontsize=7.5, rotation=20)
        ax1.set_ylabel("Pinball Diff vs. B6 (%) [Neg = Better]")
        ax1.legend(frameon=True)
    ax1.set_title("High-Vol vs. Low-Vol Regime Accuracy")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    for name, s in equity_curves.items():
        if len(s) > 1:
            ax2.plot(np.arange(len(s)), s.to_numpy(dtype=float), lw=1.4, label=name)
    ax2.set_xlabel("Trading Days in Window")
    ax2.set_ylabel("Cumulative Growth ($1 Initial)")
    ax2.set_title("Vol-Target (10%) Net Overlay Equity (10 bps)")
    if equity_curves:
        ax2.legend(fontsize=7.5, frameon=True)
    ax2.grid(linestyle=":", alpha=0.5)

    fig.suptitle("Figure 6: Market Regimes & Economic Value Overlays (E5)", fontsize=10.5, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
