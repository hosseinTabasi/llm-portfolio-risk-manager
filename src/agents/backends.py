"""Backend-agnostic LLM interface (MockBackend now, VLLMBackend ready for GPU).

Enforces per-model thinking-off chat-template kwargs and records GPU type and
attention backend on every response so one-model-per-GPU-type can be audited.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

THINKING_OFF_KWARGS: dict[str, dict[str, Any]] = {
    "qwen3-8b": {"enable_thinking": False},
    "qwen3-4b": {"enable_thinking": False},
    "granite-3.3-8b": {"thinking": False},
    "phi-4-mini": {},
    "mistral-7b-v0.3": {},
}


@dataclass
class BackendInfo:
    engine: str
    model_key: str
    model_id_returned: str
    gpu_type: str
    attention_backend: str
    prefix_caching: bool = True
    thinking_off: bool = True


@dataclass
class LLMRequest:
    messages: list[dict[str, str]]
    max_new_tokens: int = 512
    temperature: float = 0.0
    seed: int = 20261230
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    finish_reason: str = "stop"


class LLMBackend(Protocol):
    info: BackendInfo

    def generate_batch(self, requests: list[LLMRequest]) -> list[LLMResponse]:
        ...


class MockBackend:
    """Deterministic zero-cost backend for testing S1-S4, tools, repair, and runner."""

    def __init__(
        self,
        model_key: str = "qwen3-8b",
        gpu_type: str = "MOCK_GPU",
        attention_backend: str = "MOCK_ATTN",
        inject_first_invalid: bool = False,
        inject_leakage_tool: bool = False,
    ):
        self.info = BackendInfo(
            engine="mock",
            model_key=model_key,
            model_id_returned=f"mock/{model_key}",
            gpu_type=gpu_type,
            attention_backend=attention_backend,
            prefix_caching=True,
            thinking_off=True,
        )
        self.inject_first_invalid = inject_first_invalid
        self.inject_leakage_tool = inject_leakage_tool
        self._seen_first: set[str] = set()

    def _approx_tokens(self, msgs: list[dict[str, str]]) -> int:
        return max(1, sum(len(m["content"]) for m in msgs) // 3)

    def _mock_forecast_obj(self, portfolio: str) -> dict[str, Any]:
        scale = {"P5": 2.2, "P4": 1.3, "P6": 0.65, "P3": 0.55}.get(portfolio, 1.0)
        v95 = round(0.015 * scale, 5)
        v99 = round(0.025 * scale, 5)
        v975 = round(0.5 * (v95 + v99), 5)
        v10_95 = round(0.048 * scale, 5)
        v10_99 = round(0.075 * scale, 5)
        v10_975 = round(0.5 * (v10_95 + v10_99), 5)
        return {
            "var_1d_95": v95,
            "var_1d_99": v99,
            "var_1d_975": v975,
            "var_10d_95": v10_95,
            "var_10d_99": v10_99,
            "var_10d_975": v10_975,
            "es_1d_975": round(v99 * 1.12, 5),
            "es_10d_975": round(v10_99 * 1.12, 5),
            "vol_10d": round(0.030 * scale, 5),
            "p_drawdown_10d": min(0.95, round(0.20 * scale, 4)),
            "top_risk_contributors": ["SPY", "BTC-USD"] if portfolio == "P5" else ["SPY", "IEF"],
            "rationale": f"Mock forecast for {portfolio} based on recent 20d volatility and drawdown.",
            "evidence_ids": [],
        }

    def _mock_s4_obj(self) -> dict[str, Any]:
        return {
            "m_var_1d_95": 1.02, "m_var_1d_99": 1.03, "m_var_1d_975": 1.02,
            "m_var_10d_95": 1.01, "m_var_10d_99": 1.02, "m_var_10d_975": 1.01,
            "m_es_1d_975": 1.03, "m_es_10d_975": 1.02, "m_vol_10d": 1.01,
            "shift_logodds_drawdown": 0.05,
            "top_risk_contributors": ["SPY", "IEF"],
            "rationale": "Small upward adjustment to B6 anchor given recent volatility.",
            "evidence_ids": [],
        }

    def generate_batch(self, requests: list[LLMRequest]) -> list[LLMResponse]:
        out: list[LLMResponse] = []
        for req in requests:
            t0 = time.perf_counter()
            meta = req.meta
            method = meta.get("method", "S1")
            role = meta.get("role")
            portfolio = meta.get("portfolio", "P1")
            cell_id = meta.get("cell_id", "")
            round_idx = meta.get("round", 0)
            is_repair = meta.get("is_repair", False)

            if self.inject_first_invalid and not is_repair and role in (None, "aggregator") and cell_id not in self._seen_first:
                if method in ("S1", "S3") or round_idx >= 1:
                    self._seen_first.add(cell_id)
                    # Return a bps unit-confusion error to exercise repair
                    bad = self._mock_forecast_obj(portfolio)
                    bad["var_1d_95"] = 150.0
                    text = json.dumps(bad)
                    out.append(LLMResponse(text, self._approx_tokens(req.messages), len(text) // 4, time.perf_counter() - t0))
                    continue

            if method in ("S2", "S4") and not is_repair:
                if round_idx == 0:
                    if self.inject_leakage_tool:
                        text = json.dumps({
                            "tool": "get_returns",
                            "arguments": {"asset_or_portfolio_id": portfolio, "lookback_days": 10, "end_date": "2099-01-01"},
                        })
                    else:
                        text = json.dumps({
                            "tool": "get_summary_stats",
                            "arguments": {"portfolio_id": portfolio},
                        })
                else:
                    ans = self._mock_s4_obj() if method == "S4" else self._mock_forecast_obj(portfolio)
                    text = json.dumps({"final_answer": ans})
            elif method == "S3" and role == "critic":
                text = "NO PROBLEMS"
            else:
                ans = self._mock_s4_obj() if method == "S4" else self._mock_forecast_obj(portfolio)
                text = json.dumps(ans)

            out.append(LLMResponse(text, self._approx_tokens(req.messages), max(1, len(text) // 4), time.perf_counter() - t0))
        return out


class VLLMBackend:
    """Production vLLM backend (prefix caching ON, thinking OFF, GPU/backend recorded)."""

    def __init__(
        self,
        model_key: str,
        repo: str,
        revision: str,
        *,
        max_model_len: int = 8192,
        gpu_memory_utilization: float = 0.90,
        max_num_seqs: int = 32,
        dtype: str = "float16",
        trust_remote_code: bool = False,
    ):
        import torch
        from transformers import AutoTokenizer
        from vllm import LLM

        self.chat_kwargs = THINKING_OFF_KWARGS.get(model_key, {})
        self.tok = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=trust_remote_code)
        self.llm = LLM(
            model=repo,
            revision=revision,
            dtype=dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            max_num_seqs=max_num_seqs,
            enable_prefix_caching=True,
            trust_remote_code=trust_remote_code,
        )
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
        attn = "FLASH_ATTN" if cc[0] >= 8 else "TRITON_ATTN"
        self.info = BackendInfo(
            engine="vllm",
            model_key=model_key,
            model_id_returned=f"{repo}@{revision}",
            gpu_type=gpu_name,
            attention_backend=attn,
            prefix_caching=True,
            thinking_off=True,
        )

    def generate_batch(self, requests: list[LLMRequest]) -> list[LLMResponse]:
        from vllm import SamplingParams

        if not requests:
            return []
        prompts = []
        for req in requests:
            rendered = self.tok.apply_chat_template(
                req.messages, tokenize=False, add_generation_prompt=True, **self.chat_kwargs
            )
            ids = self.tok.encode(rendered, add_special_tokens=False)
            prompts.append({"prompt_token_ids": ids})

        sp = SamplingParams(
            temperature=requests[0].temperature,
            max_tokens=requests[0].max_new_tokens,
            seed=requests[0].seed,
        )
        t0 = time.perf_counter()
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        wall = (time.perf_counter() - t0) / max(1, len(requests))
        res: list[LLMResponse] = []
        for o in outs:
            seq = o.outputs[0]
            res.append(LLMResponse(
                text=seq.text,
                input_tokens=len(o.prompt_token_ids or []),
                output_tokens=len(seq.token_ids or []),
                latency_s=wall,
                finish_reason=str(seq.finish_reason or "stop"),
            ))
        return res
