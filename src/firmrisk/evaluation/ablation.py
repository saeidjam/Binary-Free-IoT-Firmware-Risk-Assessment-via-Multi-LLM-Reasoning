from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from firmrisk.core.divergence import kl_divergence, softmax, stage_dispersion
from firmrisk.core.risk import AnalyticalRiskModel, logistic
from firmrisk.types import FloatArray, Stage

Variant = Callable[[FloatArray], FloatArray]


def _replace(stage: Stage, neutral: float) -> Variant:
    def f(H: FloatArray) -> FloatArray:
        out = H.copy()
        out[:, stage.index, :] = neutral
        return out

    return f


@dataclass
class ShallowAffine:
    weight: FloatArray | None = None
    bias: FloatArray | None = None

    def __call__(self, H: FloatArray) -> FloatArray:
        n, _, d = H.shape
        x = H.reshape(n, -1)
        W = self.weight if self.weight is not None else np.tile(np.eye(d), (1, 3)) / 3.0
        b = self.bias if self.bias is not None else np.zeros(d)
        h = x @ W.T + b
        return np.repeat(h[:, None, :], 3, axis=1)


@dataclass
class AblationStudy:
    model: AnalyticalRiskModel
    neutral: float = 0.5
    shallow: ShallowAffine = field(default_factory=ShallowAffine)

    def variants(self) -> Mapping[str, Variant]:
        return {
            "Full": lambda H: H,
            "No-Config": _replace(Stage.CONFIGURATION, self.neutral),
            "No-Structure": _replace(Stage.STRUCTURE, self.neutral),
            "No-Fusion": _replace(Stage.FUSION, self.neutral),
            "Shallow": self.shallow,
        }

    def _divergence(self, H_variant: FloatArray, H_full: FloatArray) -> FloatArray:
        ref = softmax(H_full[:, 2, :])
        p1, p2, p3 = (softmax(H_variant[:, i, :]) for i in range(3))
        return kl_divergence(p1, p3) + kl_divergence(p2, p3) + kl_divergence(ref, p3)

    def run(self, H: FloatArray, latencies: FloatArray | None = None) -> list[dict[str, float | str]]:
        H = np.asarray(H, np.float64)
        full = self.model.decompose(H, latencies)
        base_div = self._divergence(H, H).mean()
        base_unc = stage_dispersion(H).mean()
        base_risk = full.score.mean()
        rows = []
        for name, fn in self.variants().items():
            Hv = fn(H)
            dec = self.model.decompose(Hv, latencies)
            if name == "Shallow":
                score = logistic(self.model.params.omega * (self.model.params.lambda1 + self.model.params.lambda2) * Hv[:, 2, :].mean(-1))
            else:
                score = dec.score
            div = self._divergence(Hv, H).mean()
            unc = stage_dispersion(Hv).mean()
            rows.append(
                {
                    "variant": name,
                    "divergence": float(div),
                    "uncertainty": float(unc),
                    "mean_score": float(score.mean()),
                    "divergence_change_pct": float(100 * (div - base_div) / base_div) if base_div > 0 else float("nan"),
                    "uncertainty_change_pct": float(100 * (unc - base_unc) / base_unc) if base_unc > 0 else float("nan"),
                    "risk_shift_pct": float(100 * (score.mean() - base_risk) / base_risk),
                    "reference_divergence": float(base_div),
                    "reference_uncertainty": float(base_unc),
                    "reference_score": float(base_risk),
                }
            )
        return rows
