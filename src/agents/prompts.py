"""Prefix-cache-friendly prompt builders for S1-S4 (and E2 anonymization).

Design choices:
- Shared, stable content comes FIRST (common system prompt -> date-level shared
  macro & PIT documents -> portfolio holdings/returns/stats -> system-specific
  instructions / tool transcript / role suffix) so vLLM automatic prefix caching
  reuses the prefix across same-date portfolios and across multi-round turns.
- Compact numeric encoding: integer basis points with single-space separator
  ('bps', default) with switchable 'pct2' (2-decimal percent) fallback.
- 4,000-token input cap (D-019): full 60 daily portfolio returns for all
  portfolios; for per-holding histories, 60 daily returns when n_held <= 6
  (P2, P4, P5, P6) and 15 daily returns when n_held > 6 (P1, P3, P7, P8;
  logged per Stage 6 fallback rule; S2/S4 tools can fetch up to 500 days).
- Concise rationale contract (draft pending approval): max 60 words / 2-3
  sentences citing key numbers and evidence IDs, keeping E6 fully auditable.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Literal

from src.data.pit_access import PITView

EncodingMode = Literal["bps", "pct2"]
PROMPT_VERSION = "v1.0-compact"


def format_return_series(values: list[float], encoding: EncodingMode = "bps") -> str:
    if encoding == "bps":
        return " ".join(str(int(round(x * 10000))) for x in values)
    if encoding == "pct2":
        return " ".join(f"{x * 100:.2f}" for x in values)
    raise ValueError(f"Unsupported encoding: {encoding}")


def build_system_prompt(
    encoding: EncodingMode = "bps",
    concise_rationale: bool = True,
) -> str:
    if encoding == "bps":
        unit_line = (
            "Input return series are integer basis points (123 means +1.23% = 0.0123; 1 bp = 0.0001). "
            "ALL output forecasts (VaR, ES, vol_10d) MUST be positive decimals (e.g. 0.0123, NOT 123 or 1.23)."
        )
    else:
        unit_line = (
            "Input return series are percentages with 2 decimals (1.23 means +1.23% = 0.0123). "
            "ALL output forecasts (VaR, ES, vol_10d) MUST be positive decimals (e.g. 0.0123, NOT 1.23)."
        )
    rat_rule = (
        "rationale: 2-3 concise sentences (at most 60 words) citing specific numbers and evidence_ids."
        if concise_rationale
        else "rationale: at most 120 words citing specific numbers and evidence_ids."
    )
    return (
        "You are a risk analyst. Estimate portfolio risk using ONLY the information provided in this conversation. "
        "You have no access to later information.\n\n"
        "Definitions and units:\n"
        f"- {unit_line}\n"
        "- VaR at level c is the loss exceeded with probability 1 - c; report VaR and ES as positive loss decimals.\n"
        "- ES at 97.5% is the average loss in the worst 2.5% of cases, and must be >= VaR at 97.5%.\n"
        "- 99% VaR must be >= 95% VaR.\n"
        "- 10-day horizon = next 10 trading days. vol_10d = standard deviation of the 10-day portfolio return (decimal).\n"
        "- p_drawdown_10d = probability in [0, 1] that the portfolio falls more than the stated theta_p below its close at t within the next 10 trading days.\n"
        f"- {rat_rule}\n\n"
        "Return ONLY what the instructions ask for, with no extra prose or reasoning tags."
    )


def build_shared_date_context(view: PITView, max_docs: int = 3, max_doc_words: int = 60) -> str:
    """Stable date-level prefix shared across all portfolios on date t (maximizes prefix cache hits)."""
    date_label = view.display_date(view.forecast_date)
    macro = view.get_macro()
    macro_str = ", ".join(f"{k}={v}" for k, v in macro.items()) if macro else "none"
    docs = view.get_recent_documents(max_docs=max_docs, max_words=max_doc_words)
    lines = [
        f"Forecast date: {date_label}",
        f"Macro values available at t: {macro_str}",
        "Recent point-in-time documents available at t:",
    ]
    if not docs:
        lines.append("- none")
    else:
        for d in docs:
            lines.append(f"- [{d['evidence_id']}] ({d['timestamp']}) {d['excerpt']}")
    return "\n".join(lines)


def build_portfolio_package(
    view: PITView,
    portfolio_id: str,
    encoding: EncodingMode = "bps",
    max_holding_days_many: int = 15,
) -> str:
    """Portfolio-specific input package appended after the shared date context."""
    theta_p = view.dataset.thresholds.get(portfolio_id, 0.03)
    weights = view.get_weights(portfolio_id)
    held = view.get_held_assets(portfolio_id)
    p_rets = view.get_returns(portfolio_id, lookback_days=60)
    stats = view.get_summary_stats(portfolio_id)

    tag = "bps" if encoding == "bps" else "pct"
    asset_lb = 60 if len(held) <= 6 else max_holding_days_many
    w_str = ", ".join(f"{k}={v:.3f}" for k, v in weights.items())

    lines = [
        f"Portfolio: {view.display_portfolio(portfolio_id)} (drawdown threshold theta_p={theta_p:.4f})",
        f"Holdings and weights: {w_str}",
        f"Portfolio daily returns ({tag}, last 60d, oldest first):",
        format_return_series(p_rets, encoding),
        f"Holding daily returns ({tag}, last {asset_lb}d, oldest first):",
    ]
    for a in held:
        ar = view.get_returns(a, lookback_days=asset_lb)
        lines.append(f"{view.display_asset(a)}: {format_return_series(ar, encoding)}")
    lines.append("Summary statistics (decimals, up to t):")
    lines.append(
        f"ann_vol_20d={stats['ann_vol_20d']:.4f}, ann_vol_60d={stats['ann_vol_60d']:.4f}, "
        f"ann_vol_250d={stats['ann_vol_250d']:.4f}, worst_1d_250d={stats['worst_1d_250d']:.4f}, "
        f"worst_10d_250d={stats['worst_10d_250d']:.4f}, max_dd_250d={stats['max_drawdown_250d']:.4f}, "
        f"avg_corr_60d={stats['avg_pairwise_corr_60d']:.3f}"
    )
    return "\n".join(lines)


TOOL_LIST_TEXT = (
    "Available tools (JSON call: {\"tool\": \"<name>\", \"arguments\": {...}}):\n"
    "- get_returns(asset_or_portfolio_id, lookback_days<=500, end_date?)\n"
    "- get_summary_stats(portfolio_id)\n"
    "- run_baseline(baseline_id in [B1,B2a,B2b,B3,B4a,B4b,B5], portfolio_id)\n"
    "- get_correlation_matrix(portfolio_id, lookback_days=60)\n"
    "- get_drawdowns(portfolio_id, lookback_days=250)\n"
    "- search_documents(query, max_results<=5)\n"
    "- read_document(evidence_id)\n"
    "- final_answer(forecast JSON)"
)

JSON_FIELDS_S1 = (
    "var_1d_95, var_1d_99, var_1d_975, var_10d_95, var_10d_99, var_10d_975, "
    "es_1d_975, es_10d_975, vol_10d, p_drawdown_10d, top_risk_contributors (<=3 holding IDs), "
    "rationale, evidence_ids"
)

JSON_FIELDS_S4 = (
    "m_var_1d_95, m_var_1d_99, m_var_1d_975, m_var_10d_95, m_var_10d_99, m_var_10d_975, "
    "m_es_1d_975, m_es_10d_975, m_vol_10d (multipliers in [0.5, 2.0]), "
    "shift_logodds_drawdown (in [-2, 2]), top_risk_contributors (<=3 holding IDs), "
    "rationale, evidence_ids"
)


@dataclass
class BuiltPrompt:
    system: str
    user: str
    prompt_hash: str
    prompt_version: str = PROMPT_VERSION


def _hash_prompt(system: str, user: str) -> str:
    return hashlib.sha256((system + "\n---\n" + user).encode("utf-8")).hexdigest()[:16]


def build_s1_prompt(
    view: PITView,
    portfolio_id: str,
    encoding: EncodingMode = "bps",
    concise_rationale: bool = True,
) -> BuiltPrompt:
    sys_p = build_system_prompt(encoding, concise_rationale)
    shared = build_shared_date_context(view)
    pkg = build_portfolio_package(view, portfolio_id, encoding)
    suffix = (
        f"Output ONLY one JSON object with fields: {JSON_FIELDS_S1}. "
        "All numeric forecasts must be decimals (not basis points or percentages)."
    )
    user_p = f"{shared}\n\n{pkg}\n\n{suffix}"
    return BuiltPrompt(sys_p, user_p, _hash_prompt(sys_p, user_p))


def build_s2_prompt(
    view: PITView,
    portfolio_id: str,
    encoding: EncodingMode = "bps",
    concise_rationale: bool = True,
    max_tool_rounds: int = 5,
) -> BuiltPrompt:
    sys_p = build_system_prompt(encoding, concise_rationale)
    shared = build_shared_date_context(view)
    pkg = build_portfolio_package(view, portfolio_id, encoding)
    suffix = (
        f"{TOOL_LIST_TEXT}\n"
        f"You have at most {max_tool_rounds} tool rounds. Then output ONLY "
        f"{{\"final_answer\": <JSON with fields {JSON_FIELDS_S1}>}}."
    )
    user_p = f"{shared}\n\n{pkg}\n\n{suffix}"
    return BuiltPrompt(sys_p, user_p, _hash_prompt(sys_p, user_p))


def build_s4_prompt(
    view: PITView,
    portfolio_id: str,
    anchor_b6: dict[str, float],
    encoding: EncodingMode = "bps",
    concise_rationale: bool = True,
    max_tool_rounds: int = 5,
) -> BuiltPrompt:
    sys_p = build_system_prompt(encoding, concise_rationale)
    shared = build_shared_date_context(view)
    pkg = build_portfolio_package(view, portfolio_id, encoding)
    anchor_str = json.dumps({k: round(float(v), 5) for k, v in anchor_b6.items()})
    suffix = (
        f"{TOOL_LIST_TEXT}\n"
        f"Anchor B6 forecast (decimals): {anchor_str}\n"
        f"You have at most {max_tool_rounds} tool rounds. Then output ONLY "
        f"{{\"final_answer\": <JSON with fields {JSON_FIELDS_S4}>}}."
    )
    user_p = f"{shared}\n\n{pkg}\n\n{suffix}"
    return BuiltPrompt(sys_p, user_p, _hash_prompt(sys_p, user_p))


def build_s3_role_prompt(
    role: Literal["analyst", "critic", "revision", "aggregator"],
    view: PITView,
    portfolio_id: str,
    *,
    baseline_outputs: dict[str, dict[str, float]] | None = None,
    analyst_draft: str = "",
    critic_comments: str = "",
    encoding: EncodingMode = "bps",
    concise_rationale: bool = True,
) -> BuiltPrompt:
    """S3 multi-agent prompts keeping the shared date + portfolio prefix first."""
    sys_p = build_system_prompt(encoding, concise_rationale)
    shared = build_shared_date_context(view)
    pkg = build_portfolio_package(view, portfolio_id, encoding)
    prefix = f"{shared}\n\n{pkg}"

    if role == "analyst":
        b_str = json.dumps(baseline_outputs or {})
        user_p = (
            f"{prefix}\n\nRole: Analyst. Baseline forecasts (decimals): {b_str}\n"
            f"Output ONLY one JSON object with fields: {JSON_FIELDS_S1}."
        )
    elif role == "critic":
        user_p = (
            f"{prefix}\n\nRole: Risk Officer. Review the analyst draft below for units/signs, "
            "99%>=95% VaR, ES>=VaR, volatility consistency, and evidence support. "
            "List each issue in one short sentence, or write NO PROBLEMS. Do not write a new forecast.\n"
            f"Draft: {analyst_draft}"
        )
    elif role == "revision":
        user_p = (
            f"{prefix}\n\nRole: Analyst Revision.\nDraft: {analyst_draft}\n"
            f"Risk officer comments: {critic_comments}\n"
            f"Revise if needed and output ONLY one JSON object with fields: {JSON_FIELDS_S1}."
        )
    elif role == "aggregator":
        user_p = (
            f"{prefix}\n\nRole: Aggregator.\nAnalyst latest: {analyst_draft}\n"
            f"Risk officer comments: {critic_comments}\n"
            f"Produce the final forecast as ONLY one JSON object with fields: {JSON_FIELDS_S1}."
        )
    else:
        raise ValueError(f"Unknown S3 role: {role}")
    return BuiltPrompt(sys_p, user_p, _hash_prompt(sys_p, user_p))


def build_repair_prompt(invalid_output: str, reasons: list[str], is_s4: bool = False) -> str:
    fields = JSON_FIELDS_S4 if is_s4 else JSON_FIELDS_S1
    return (
        f"Your previous output failed validation: {', '.join(reasons)}.\n"
        f"Previous output: {invalid_output[:400]}\n"
        f"Output ONLY one valid JSON object with fields: {fields}. "
        "Remember: all VaR, ES, and volatility values must be positive decimals (e.g. 0.015), NOT basis points or percentages."
    )
