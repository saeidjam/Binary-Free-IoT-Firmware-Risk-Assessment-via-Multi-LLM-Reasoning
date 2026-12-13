from __future__ import annotations

from typing import Literal

import annotated_types
from pydantic import BaseModel, ConfigDict, Field, field_validator

Unit = Field(ge=0.0, le=1.0)
Percent = Field(ge=0.0, le=100.0)


class _Out(BaseModel):
    model_config = ConfigDict(extra="ignore")

    @field_validator("*", mode="before")
    @classmethod
    def _coerce_numbers(cls, v, info):
        field = cls.model_fields.get(info.field_name)
        if field is None or field.annotation is not float:
            return v
        if isinstance(v, str):
            try:
                v = float(v.strip().rstrip("%"))
            except ValueError:
                return v
        if not isinstance(v, (int, float)):
            return v
        hi = next((m.le for m in field.metadata if isinstance(m, annotated_types.Le)), None)
        lo = next((m.ge for m in field.metadata if isinstance(m, annotated_types.Ge)), None)
        x = float(v)
        if hi == 1.0 and 1.0 < x <= 100.0:
            x /= 100.0
        if hi is not None:
            x = min(x, hi)
        if lo is not None:
            x = max(x, lo)
        return x


class Finding(_Out):
    category: str
    evidence: str
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    component: str | None = None

    @field_validator("severity", mode="before")
    @classmethod
    def _sev(cls, v):
        s = str(v).lower().strip()
        return s if s in {"low", "medium", "high", "critical"} else "medium"


class ConfigurationAssessment(_Out):
    service_exposure: float = Unit
    privilege_concentration: float = Unit
    authentication_weakness: float = Unit
    policy_inconsistency: float = Unit
    privilege_risk: float = Percent
    configuration_stability: float = Percent
    policy_score: float = Percent
    risk_score: float = Percent
    findings: list[Finding] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    summary: str = ""


class StructuralAssessment(_Out):
    structural_irregularity: float = Unit
    interaction_complexity: float = Unit
    component_coupling: float = Unit
    anomaly_score: float = Percent
    entropy_score: float = Percent
    risk_score: float = Percent
    findings: list[Finding] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    summary: str = ""


class CrossLayerConflict(_Out):
    description: str
    configuration_view: str | None = None
    structural_view: str | None = None
    resolution: str | None = None


class FusionAssessment(_Out):
    service_exposure: float = Unit
    privilege_concentration: float = Unit
    structural_irregularity: float = Unit
    privilege_risk: float = Percent
    configuration_stability: float = Percent
    policy_score: float = Percent
    risk_score: float = Percent
    confidence: float = Unit
    conflicts: list[CrossLayerConflict] = Field(default_factory=list)
    prioritized_findings: list[Finding] = Field(default_factory=list)
    assessment: str = ""


class ProfileScore(_Out):
    id: str
    risk: float = Unit


class ProfileBatch(_Out):
    scores: list[ProfileScore]
