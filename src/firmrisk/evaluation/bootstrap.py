from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from firmrisk.benchmark.remediation import RemediationBenchmark
from firmrisk.evaluation.metrics import auroc

Statistic = Callable[[np.ndarray, np.ndarray], float]


@dataclass(frozen=True)
class BootstrapContrast:
    label: str
    estimate: float
    lower: float
    upper: float
    level: float
    resamples: int
    valid: int
    seed: int

    @property
    def excludes_zero(self) -> bool:
        return self.lower > 0 or self.upper < 0

    def as_dict(self) -> dict:
        return {
            "contrast": self.label,
            "delta": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "level": self.level,
            "resamples": self.resamples,
            "valid_resamples": self.valid,
            "excludes_zero": self.excludes_zero,
        }


class PairedBootstrap:
    def __init__(self, bench: RemediationBenchmark, n_resamples: int = 2000, seed: int = 2026, level: float = 0.95):
        self.bench = bench
        self.n_resamples = int(n_resamples)
        self.seed = int(seed)
        self.level = float(level)
        self._members = np.stack([bench.affected_index, bench.remediated_index], axis=1)

    def indices(self) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        draws = rng.integers(0, self.bench.n_pairs, size=(self.n_resamples, self.bench.n_pairs))
        return self._members[draws].reshape(self.n_resamples, -1)

    def contrast(
        self,
        label: str,
        scores_a: ArrayLike,
        scores_b: ArrayLike,
        statistic: Statistic = auroc,
    ) -> BootstrapContrast:
        a = np.asarray(scores_a, np.float64)
        b = np.asarray(scores_b, np.float64)
        y = self.bench.y
        est = statistic(y, a) - statistic(y, b)
        deltas = []
        for idx in self.indices():
            yb = y[idx]
            if yb.min() == yb.max():
                continue
            deltas.append(statistic(yb, a[idx]) - statistic(yb, b[idx]))
        d = np.asarray(deltas)
        alpha = (1.0 - self.level) / 2.0
        lo, hi = np.quantile(d, [alpha, 1.0 - alpha])
        return BootstrapContrast(label, float(est), float(lo), float(hi), self.level, self.n_resamples, int(d.size), self.seed)
