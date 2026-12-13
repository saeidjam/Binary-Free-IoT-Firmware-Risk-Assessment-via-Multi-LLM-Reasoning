from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from firmrisk.benchmark.remediation import RemediationBenchmark
from firmrisk.types import FloatArray


@dataclass
class BenchmarkScorer(ABC):
    name: ClassVar[str] = "scorer"
    family: ClassVar[str] = "deterministic"
    uses_structure: ClassVar[bool] = True

    @abstractmethod
    def score(self, bench: RemediationBenchmark) -> FloatArray: ...

    def __call__(self, bench: RemediationBenchmark) -> FloatArray:
        s = np.asarray(self.score(bench), dtype=np.float64)
        if s.shape != (bench.n,):
            raise ValueError(f"{self.label}: score vector has shape {s.shape}, expected ({bench.n},)")
        return s

    @property
    def label(self) -> str:
        return getattr(self, "display_name", None) or self.name
