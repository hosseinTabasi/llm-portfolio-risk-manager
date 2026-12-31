"""Common H.2 forecast record schema and append-safe JSONL writer.

Shared by baselines, S1-S4 runner, scoring, and E6 audit builder so every
downstream consumer reads the exact same record contract.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

NUMERIC_FORECAST_FIELDS = (
    "var_1d_95",
    "var_1d_99",
    "var_1d_975",
    "var_10d_95",
    "var_10d_99",
    "var_10d_975",
    "es_1d_975",
    "es_10d_975",
    "vol_10d",
    "p_drawdown_10d",
)

S4_MULTIPLIER_FIELDS = (
    "m_var_1d_95",
    "m_var_1d_99",
    "m_var_1d_975",
    "m_var_10d_95",
    "m_var_10d_99",
    "m_var_10d_975",
    "m_es_1d_975",
    "m_es_10d_975",
    "m_vol_10d",
    "shift_logodds_drawdown",
)


@dataclass
class ForecastRecord:
    # H.2 core identifiers
    run_id: str
    experiment: str
    method: str
    model_key: str | None
    model_id_returned: str | None
    portfolio: str
    forecast_date: str
    window: str
    condition: str = "named"
    repeat: int = 1
    prompt_version: str = "v1"
    prompt_hash: str = ""
    status: str = "valid"
    flags: list[str] = field(default_factory=list)

    # Final numeric forecast fields used for scoring
    var_1d_95: float | None = None
    var_1d_99: float | None = None
    var_1d_975: float | None = None
    var_10d_95: float | None = None
    var_10d_99: float | None = None
    var_10d_975: float | None = None
    es_1d_975: float | None = None
    es_10d_975: float | None = None
    vol_10d: float | None = None
    p_drawdown_10d: float | None = None

    # LLM qualitative fields (null for baselines)
    top_risk_contributors: list[str] | None = None
    rationale: str | None = None
    evidence_ids: list[str] | None = None
    s4_raw_multipliers: dict[str, float] | None = None

    # Trace, compute, and hardware metadata (one model per GPU type enforcement)
    raw_output_path: str | None = None
    n_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    gpu_type: str | None = None
    attention_backend: str | None = None
    engine: str | None = None
    encoding: str | None = None
    leakage_attempt: bool = False
    rationale_id: str | None = None

    def cell_key(self) -> str:
        return "|".join([
            self.experiment,
            self.method,
            str(self.model_key or "baseline"),
            self.portfolio,
            self.forecast_date,
            self.condition,
            str(self.repeat),
        ])

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if not d["rationale_id"]:
            d["rationale_id"] = self.cell_key()
        return d


class ForecastWriter:
    """Append-only JSONL writer with atomic-line flush and key deduplication on load."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: ForecastRecord) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict()) + "\n")
            f.flush()

    def write_many(self, records: list[ForecastRecord]) -> None:
        if not records:
            return
        with self.path.open("a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r.to_dict()) + "\n")
            f.flush()

    def load_completed_keys(self) -> set[str]:
        if not self.path.exists():
            return set()
        keys: set[str] = set()
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            k = "|".join([
                str(row["experiment"]),
                str(row["method"]),
                str(row.get("model_key") or "baseline"),
                str(row["portfolio"]),
                str(row["forecast_date"]),
                str(row.get("condition", "named")),
                str(row.get("repeat", 1)),
            ])
            keys.add(k)
        return keys

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]
