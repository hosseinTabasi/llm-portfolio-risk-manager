"""Formal Pydantic & JSON schemas for Spec v2 weekly LLM risk-manager calls (Section 4.5)."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

CANDIDATES: tuple[str, ...] = (
    "B1", "B2a", "B2b", "B3", "B4a", "B4b", "B5", "B_HAR", "B7_QR"
)
REGIME_ENUM = Literal["low_vol", "normal", "elevated", "stress"]
MODEL_ENUM = Literal["B1", "B2a", "B2b", "B3", "B4a", "B4b", "B5", "B_HAR", "B7_QR"]


class WeightsDict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    B1: float = Field(ge=0.0, le=1.0)
    B2a: float = Field(ge=0.0, le=1.0)
    B2b: float = Field(ge=0.0, le=1.0)
    B3: float = Field(ge=0.0, le=1.0)
    B4a: float = Field(ge=0.0, le=1.0)
    B4b: float = Field(ge=0.0, le=1.0)
    B5: float = Field(ge=0.0, le=1.0)
    B_HAR: float = Field(ge=0.0, le=1.0)
    B7_QR: float = Field(ge=0.0, le=1.0)

    def as_dict(self) -> dict[str, float]:
        return {k: float(getattr(self, k)) for k in CANDIDATES}


class M1Response(BaseModel):
    model_config = ConfigDict(extra="forbid")
    regime: REGIME_ENUM
    rationale: str = Field(min_length=1)
    weights: WeightsDict


class M2Response(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["keep", "revise"]
    critique: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    weights: WeightsDict


class Top1Response(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selected_model: MODEL_ENUM
    regime: REGIME_ENUM
    rationale: str = Field(min_length=1)


class MemProbeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    known: bool
    event: str = Field(min_length=1)


class IdProbeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    guessed_year_month: str = Field(min_length=1)
    guessed_assets: list[str]
    confidence: Literal["low", "medium", "high"]


SCHEMA_BY_SYSTEM = {
    "M1": M1Response,
    "M2": M2Response,
    "TOP1": Top1Response,
    "MEM_PROBE": MemProbeResponse,
    "ID_PROBE": IdProbeResponse,
}


def get_json_schema(system: str) -> dict:
    return SCHEMA_BY_SYSTEM[system].model_json_schema()
