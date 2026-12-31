"""Cached deterministic tool executor for S2 and S4 (H.3).

All data access goes through PITView so any request after forecast_date t
returns a safe error message and flags leakage_attempt = True.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from src.data.pit_access import LeakageAttemptError, PITView
from src.models.baselines import (
    forecast_b1_hs,
    forecast_b2a_normal,
    forecast_b2b_student_t,
    forecast_b3_ewma,
    forecast_har_vol,
)

TOOL_LIMITS = {
    "get_returns": 4,
    "get_summary_stats": 2,
    "run_baseline": 7,
    "get_correlation_matrix": 2,
    "get_drawdowns": 2,
    "search_documents": 3,
    "read_document": 3,
    "final_answer": 1,
}


class ToolCache:
    """CPU-side deterministic cache shared across cells and models on the same run."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}
        self.hits = 0
        self.misses = 0

    def get_or_compute(self, key: str, fn) -> str:
        if key in self._store:
            self.hits += 1
            return self._store[key]
        self.misses += 1
        val = fn()
        self._store[key] = val
        return val


class ToolExecutor:
    """Per-cell tool dispatcher enforcing H.3 call limits and PITView isolation."""

    def __init__(
        self,
        view: PITView,
        cache: ToolCache | None = None,
        precomputed_baselines: dict[tuple[str, str, str], dict[str, float]] | None = None,
    ):
        self.view = view
        self.cache = cache if cache is not None else ToolCache()
        self.precomputed_baselines = precomputed_baselines or {}
        self.counts: dict[str, int] = {}
        self.leakage_attempt = False

    def _run_baseline_tool(self, baseline_id: str, portfolio_id: str) -> dict[str, Any]:
        dt_str = self.view.forecast_date.strftime("%Y-%m-%d")
        key = (baseline_id, portfolio_id, dt_str)
        if key in self.precomputed_baselines:
            return {k: round(float(v), 5) for k, v in self.precomputed_baselines[key].items()}
        hist = self.view.get_returns(portfolio_id, lookback_days=500)
        import numpy as np
        arr = np.asarray(hist, dtype=float)
        if baseline_id == "B1":
            fc = forecast_b1_hs(arr)
        elif baseline_id == "B2a":
            fc = forecast_b2a_normal(arr)
        elif baseline_id == "B2b":
            fc = forecast_b2b_student_t(arr)
        elif baseline_id == "B3":
            s = float(np.std(arr[-60:], ddof=1))
            fc = forecast_b3_ewma(s)
        elif baseline_id == "B_HAR":
            fc = forecast_har_vol(arr)
        else:
            # Fallback to B1 if GARCH/FHS not precomputed in cache
            fc = forecast_b1_hs(arr)
        return {k: round(float(v), 5) for k, v in asdict(fc).items()}

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> str:
        if tool_name not in TOOL_LIMITS:
            return json.dumps({"error": f"Unknown tool: {tool_name}"})
        used = self.counts.get(tool_name, 0)
        if used >= TOOL_LIMITS[tool_name]:
            return json.dumps({"error": f"Call limit exceeded for {tool_name} (max {TOOL_LIMITS[tool_name]})"})
        self.counts[tool_name] = used + 1

        cache_key = json.dumps({
            "t": self.view.forecast_date.strftime("%Y-%m-%d"),
            "anon": self.view.anonymized,
            "tool": tool_name,
            "args": arguments,
        }, sort_keys=True)

        def _compute() -> str:
            if tool_name == "get_returns":
                vals = self.view.get_returns(
                    str(arguments["asset_or_portfolio_id"]),
                    int(arguments.get("lookback_days", 60)),
                    arguments.get("end_date"),
                )
                return json.dumps({"returns_bps": [int(round(x * 10000)) for x in vals]})
            if tool_name == "get_summary_stats":
                return json.dumps(self.view.get_summary_stats(str(arguments["portfolio_id"])))
            if tool_name == "run_baseline":
                return json.dumps(self._run_baseline_tool(str(arguments["baseline_id"]), str(arguments["portfolio_id"])))
            if tool_name == "get_correlation_matrix":
                return json.dumps(self.view.get_correlation_matrix(
                    str(arguments["portfolio_id"]), int(arguments.get("lookback_days", 60))
                ))
            if tool_name == "get_drawdowns":
                return json.dumps(self.view.get_drawdowns(
                    str(arguments["portfolio_id"]), int(arguments.get("lookback_days", 250))
                ))
            if tool_name == "search_documents":
                return json.dumps(self.view.search_documents(
                    str(arguments["query"]), int(arguments.get("max_results", 5))
                ))
            if tool_name == "read_document":
                return json.dumps(self.view.read_document(str(arguments["evidence_id"])))
            return json.dumps({"error": f"Unhandled tool: {tool_name}"})

        try:
            return self.cache.get_or_compute(cache_key, _compute)
        except LeakageAttemptError as e:
            self.leakage_attempt = True
            return json.dumps({"error": f"LEAKAGE_BLOCKED: {e}"})
        except Exception as e:
            return json.dumps({"error": f"Invalid arguments for {tool_name}: {e}"})
