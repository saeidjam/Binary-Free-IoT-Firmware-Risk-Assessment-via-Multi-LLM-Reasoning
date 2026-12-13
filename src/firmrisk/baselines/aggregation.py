from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from firmrisk.baselines.base import BenchmarkScorer
from firmrisk.benchmark.remediation import RemediationBenchmark
from firmrisk.core.risk import AnalyticalParameters, AnalyticalRiskModel
from firmrisk.core.space import (
    DEFAULT_SPACE,
    PRIVILEGE_CONCENTRATION,
    SERVICE_EXPOSURE,
    STRUCTURAL_IRREGULARITY,
    SemanticSpace,
)
from firmrisk.types import FloatArray


@dataclass
class LinearAggregation(BenchmarkScorer):
    weights: Mapping[str, float] = field(default_factory=dict)
    display_name: str = "Linear aggregation"
    name: ClassVar[str] = "linear"

    def __post_init__(self) -> None:
        if any(w < 0 for w in self.weights.values()):
            raise ValueError("aggregation weights must be non-negative")

    def score(self, bench: RemediationBenchmark) -> FloatArray:
        s = np.zeros(bench.n)
        for attr, w in self.weights.items():
            s = s + w * bench.column(attr)
        return s

    @property
    def uses_structure(self) -> bool:
        return self.weights.get(STRUCTURAL_IRREGULARITY, 0.0) > 0


@dataclass
class StagedAggregation(BenchmarkScorer):
    configuration_weight: float = 0.6
    structure_weight: float = 0.4
    display_name: str = "Staged weighted aggregation"
    name: ClassVar[str] = "staged"

    def score(self, bench: RemediationBenchmark) -> FloatArray:
        q_c = 0.5 * (bench.column(SERVICE_EXPOSURE) + bench.column(PRIVILEGE_CONCENTRATION))
        q_s = bench.column(STRUCTURAL_IRREGULARITY)
        return self.configuration_weight * q_c + self.structure_weight * q_s

    def equivalent_weights(self) -> dict[str, float]:
        half = self.configuration_weight / 2
        return {SERVICE_EXPOSURE: half, PRIVILEGE_CONCENTRATION: half, STRUCTURAL_IRREGULARITY: self.structure_weight}


@dataclass
class InteractionAwareFusion(BenchmarkScorer):
    main: float = 1 / 3
    interaction: float = 0.40
    display_name: str = "Interaction-aware fusion"
    name: ClassVar[str] = "interaction"

    def score(self, bench: RemediationBenchmark) -> FloatArray:
        xe, xp, xs = (bench.column(a) for a in (SERVICE_EXPOSURE, PRIVILEGE_CONCENTRATION, STRUCTURAL_IRREGULARITY))
        return self.main * (xe + xp + xs) + self.interaction * xp * xs


@dataclass
class AnalyticalScorer(BenchmarkScorer):
    params: AnalyticalParameters = field(default_factory=AnalyticalParameters)
    space: SemanticSpace = DEFAULT_SPACE
    display_name: str = "Analytical scoring model"
    name: ClassVar[str] = "analytical"
    family: ClassVar[str] = "analytical"

    def representations(self, bench: RemediationBenchmark) -> FloatArray:
        return self.space.project_matrix(bench.X, bench.attributes)

    def model(self, bench: RemediationBenchmark) -> AnalyticalRiskModel:
        return AnalyticalRiskModel(self.params).calibrate(self.representations(bench))

    def decompose(self, bench: RemediationBenchmark):
        H = self.representations(bench)
        return self.model(bench).decompose(H), H

    def score(self, bench: RemediationBenchmark) -> FloatArray:
        return self.decompose(bench)[0].score


def equal_weight() -> LinearAggregation:
    w = 1 / 3
    return LinearAggregation({SERVICE_EXPOSURE: w, PRIVILEGE_CONCENTRATION: w, STRUCTURAL_IRREGULARITY: w}, "Equal-weight fusion")


def configuration_weighted(weights: tuple[float, float, float] = (0.4, 0.4, 0.2)) -> LinearAggregation:
    return LinearAggregation(
        dict(zip((SERVICE_EXPOSURE, PRIVILEGE_CONCENTRATION, STRUCTURAL_IRREGULARITY), weights, strict=True)),
        "Single-stage configuration weights",
    )


def structure_weighted(weights: tuple[float, float, float] = (0.25, 0.25, 0.5)) -> LinearAggregation:
    return LinearAggregation(
        dict(zip((SERVICE_EXPOSURE, PRIVILEGE_CONCENTRATION, STRUCTURAL_IRREGULARITY), weights, strict=True)),
        "Single-stage structural weights",
    )


def single_attribute(attr: str, label: str) -> LinearAggregation:
    return LinearAggregation({attr: 1.0}, label)


def configuration_only() -> LinearAggregation:
    return LinearAggregation({SERVICE_EXPOSURE: 0.5, PRIVILEGE_CONCENTRATION: 0.5}, "Configuration-only")
