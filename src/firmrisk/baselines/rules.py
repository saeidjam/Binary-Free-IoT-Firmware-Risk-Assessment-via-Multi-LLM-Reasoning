from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from firmrisk.baselines.base import BenchmarkScorer
from firmrisk.benchmark.remediation import RemediationBenchmark
from firmrisk.core.space import PRIVILEGE_CONCENTRATION, SERVICE_EXPOSURE, STRUCTURAL_IRREGULARITY
from firmrisk.types import FloatArray


@dataclass
class ThresholdRuleScorer(BenchmarkScorer):
    attributes: tuple[str, ...] = (SERVICE_EXPOSURE, PRIVILEGE_CONCENTRATION)
    threshold: float = 0.5
    display_name: str = "Configuration rules"
    name: ClassVar[str] = "threshold_rules"
    family: ClassVar[str] = "rule"

    def score(self, bench: RemediationBenchmark) -> FloatArray:
        cols = np.stack([bench.column(a) for a in self.attributes], axis=1)
        return (cols >= self.threshold).mean(axis=1)


def configuration_rules(threshold: float = 0.5) -> ThresholdRuleScorer:
    return ThresholdRuleScorer((SERVICE_EXPOSURE, PRIVILEGE_CONCENTRATION), threshold, "Configuration rules")


def extended_rules(threshold: float = 0.5) -> ThresholdRuleScorer:
    return ThresholdRuleScorer((SERVICE_EXPOSURE, PRIVILEGE_CONCENTRATION, STRUCTURAL_IRREGULARITY), threshold, "Extended rules")
