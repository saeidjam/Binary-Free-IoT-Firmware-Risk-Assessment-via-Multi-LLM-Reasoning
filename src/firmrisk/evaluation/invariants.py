from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from firmrisk.core.divergence import cross_layer_divergence, softmax
from firmrisk.core.risk import RiskDecomposition


@dataclass
class InvariantReport:
    checks: dict[str, bool] = field(default_factory=dict)
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(self.checks.values())

    def as_rows(self) -> list[dict[str, float | str]]:
        return [{"quantity": k, "minimum": lo, "maximum": hi} for k, (lo, hi) in self.bounds.items()]


def verify(dec: RiskDecomposition, H: np.ndarray, atol: float = 1e-12) -> InvariantReport:
    d = H.shape[-1]
    rep = InvariantReport()
    rep.checks["score_finite"] = bool(np.all(np.isfinite(dec.score)))
    rep.checks["score_bounded"] = bool(np.all((dec.score > 0) & (dec.score < 1)))
    rep.checks["divergence_nonnegative"] = bool(np.all(dec.divergence >= -atol))
    rep.checks["geometric_nonnegative"] = bool(np.all(dec.geometric >= -atol))
    rep.checks["entropy_bounded"] = bool(np.all((dec.entropy >= -atol) & (dec.entropy <= np.log(d) + atol)))
    self_H = np.repeat(H[:, 2:3, :], 3, axis=1)
    rep.checks["zero_self_divergence"] = bool(np.allclose(cross_layer_divergence(self_H), 0.0, atol=1e-12))
    p = softmax(H)
    rep.checks["softmax_simplex"] = bool(np.allclose(p.sum(-1), 1.0) and np.all(p > 0))
    rep.checks["load_finite"] = bool(np.all(np.isfinite(dec.load)))
    for name, arr in (
        ("KL disagreement", dec.divergence),
        ("Geometric disagreement", dec.geometric),
        ("Entropy", dec.entropy),
        ("Symbolic load", dec.load),
        ("Normalized score", dec.score),
    ):
        rep.bounds[name] = (float(np.min(arr)), float(np.max(arr)))
    return rep
