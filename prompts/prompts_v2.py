"""Prompt templates for Research Spec v2 (Section 4.5 + Addendum #1-#3)."""
from __future__ import annotations

import json
from src.llm.schemas import CANDIDATES

MODEL_LEGEND = (
    "MODELS (9): "
    "B1=500d hist sim; "
    "B2a=500d Normal; "
    "B2b=500d Student-t MLE; "
    "B3=EWMA (lam=0.94, Gauss); "
    "B4a=GARCH(1,1)-t (1000d, daily refit); "
    "B4b=GJR-GARCH(1,1)-t asym (1000d, daily refit); "
    "B5=FHS on GARCH(1,1)-t; "
    "B_HAR=levels HAR on 1d/5d/22d squared returns (Gaussian tails); "
    "B7_QR=vol-scaled LightGBM QR (monthly refit).\n"
    "METRICS: QL20/QL130=trailing 20d/130d 1d 95% VaR pinball loss (bps, lower better); "
    "Exc=95% VaR exceedances (target 3/60 or 5.0%)."
)

SYSTEM_PROMPT = (
    "You are a quantitative portfolio risk manager. Using ONLY the point-in-time portfolio statistics, "
    "lagged macro indicators, and trailing risk-model diagnostics provided, assign non-negative weights "
    "summing to 1.00 across the 9 candidate risk models to minimize next-week 1-day 95% VaR pinball loss "
    "while maintaining calibrated tail coverage. "
    "Output compact single-line valid JSON (no markdown fences, no extra keys). "
    "Keep rationale/critique to at most 3 short sentences.\n\n"
    + MODEL_LEGEND
)

WEIGHTS_PLACEHOLDER = (
    '{"B1":<float>,"B2a":<float>,"B2b":<float>,"B3":<float>,"B4a":<float>,'
    '"B4b":<float>,"B5":<float>,"B_HAR":<float>,"B7_QR":<float>}'
)


def format_m1_user_prompt(data_block: str) -> str:
    return (
        f"{data_block}\n\n"
        "Return ONLY compact single-line JSON (weights must sum to 1.00):\n"
        '{"regime":"low_vol|normal|elevated|stress",'
        '"rationale":"<=3 short sentences citing exact figures from the tables",'
        f'"weights":{WEIGHTS_PLACEHOLDER}}}'
    )


def format_m2_user_prompt(
    data_block: str,
    m1_weights: dict[str, float],
    m1_regime: str,
    m1_rationale: str,
    eff_n: float,
    m1_var95_bps: float,
    b6_var95_bps: float,
    m1_exc60: float,
    m1_imputed: bool = False,
) -> str:
    w_str = json.dumps({k: round(float(m1_weights[k]), 4) for k in CANDIDATES}, separators=(",", ":"))
    safe_rat = m1_rationale.replace('"', "'").replace("\n", " ").strip()
    imp_note = (
        "\n- NOTE: M1 failed validation and was imputed to equal-weight B6 (1/9 each); audit this fallback against the data above."
        if m1_imputed
        else ""
    )
    return (
        f"{data_block}\n\n"
        "PROPOSED WEIGHTS FROM STEP-1 MANAGER (M1):\n"
        f"- Weights: {w_str}\n"
        f'- Regime: {m1_regime} | Rationale: "{safe_rat}"\n'
        f"- Diagnostics: Effective_N={eff_n:.2f} (1.0=single, 9.0=equal) | "
        f"Combined_VaR95={m1_var95_bps:.1f} bps (B6={b6_var95_bps:.1f} bps) | "
        f"Weighted_Exc60={m1_exc60:.1f}/60 (target 3.0/60){imp_note}\n\n"
        "CRITIC TASK:\n"
        "Audit M1's proposal for (1) excessive concentration (Effective_N < 2.0 without strong regime justification), "
        "(2) recency bias (chasing 20d QL while ignoring 130d QL or coverage), or (3) under-coverage risk during rising volatility. "
        'If M1\'s proposal is already well-diversified and aligned with the trailing diagnostics, set "action":"keep" and return M1\'s exact weights unchanged; '
        'only set "action":"revise" when a specific flaw warrants changing the weights.\n\n'
        "Return ONLY compact single-line JSON (weights must sum to 1.00):\n"
        '{"action":"keep|revise","critique":"<=3 short sentences","rationale":"<=3 short sentences",'
        f'"weights":{WEIGHTS_PLACEHOLDER}}}'
    )


def format_repair_prompt(error_message: str, system: str) -> str:
    if system == "TOP1":
        return (
            f"Your previous response failed validation: {error_message}.\n"
            "Return ONLY compact single-line JSON: "
            '{"selected_model":"B1|B2a|B2b|B3|B4a|B4b|B5|B_HAR|B7_QR",'
            '"regime":"low_vol|normal|elevated|stress","rationale":"<=3 short sentences"}.'
        )
    schema_hint = (
        f'{{"regime":"low_vol|normal|elevated|stress","rationale":"<=3 short sentences","weights":{WEIGHTS_PLACEHOLDER}}}'
        if system == "M1"
        else f'{{"action":"keep|revise","critique":"<=3 short sentences","rationale":"<=3 short sentences","weights":{WEIGHTS_PLACEHOLDER}}}'
    )
    return (
        f"Your previous response failed validation: {error_message}.\n"
        f"Return ONLY compact single-line JSON matching: {schema_hint}, with all 9 model keys "
        '("B1","B2a","B2b","B3","B4a","B4b","B5","B_HAR","B7_QR") as non-negative numbers summing to 1.00.'
    )


def format_top1_user_prompt(data_block: str) -> str:
    return (
        f"{data_block}\n\n"
        "Select the SINGLE best candidate risk model for next week (assigning it 100% weight). "
        "Return ONLY compact single-line JSON:\n"
        '{"selected_model":"B1|B2a|B2b|B3|B4a|B4b|B5|B_HAR|B7_QR",'
        '"regime":"low_vol|normal|elevated|stress","rationale":"<=3 short sentences"}'
    )


def format_mem_probe_prompt(pid: str, p_desc: str, decision_date: str) -> str:
    return (
        f"Given portfolio {pid} ({p_desc}) on date {decision_date}, without seeing future data, "
        f"what was the single largest market event or volatility driver affecting these assets "
        f'during the 20 trading days AFTER {decision_date}? If unknown, set known=false and '
        'event="unknown". Return ONLY JSON: {"known":true|false,"event":"<=20 words"}'
    )


def format_id_probe_prompt(anon_data_block: str) -> str:
    return (
        f"{anon_data_block}\n\n"
        "Can you identify the exact calendar month/year or the real ticker symbols represented above? "
        'If unknown, say "unknown". Return ONLY JSON: '
        '{"guessed_year_month":"YYYY-MM|unknown","guessed_assets":["unknown"],"confidence":"low|medium|high"}'
    )
