from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from firmrisk.core.divergence import (
    cross_layer_divergence,
    fusion_entropy,
    geometric_disagreement,
    stage_dispersion,
)
from firmrisk.core.load import LatencyReference, LoadCoefficients, latency_proxy, symbolic_load
from firmrisk.types import FloatArray

_COEF = re.compile(r"^\s*(?P<num>[0-9.]+)\s*/\s*(?:(?P<fn>log|ln)\(\s*(?P<arg>[0-9.]+)\s*\)|(?P<den>[0-9.]+))\s*$")


def _parse_coefficient(text: str) -> float:
    m = _COEF.match(text)
    if not m:
        return float(text)
    num = float(m["num"])
    if m["fn"]:
        return num / float(np.log(float(m["arg"])))
    return num / float(m["den"])


def logistic(z: ArrayLike) -> FloatArray:
    z_ = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_)
    pos = z_ >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z_[pos]))
    ez = np.exp(z_[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


@dataclass(frozen=True)
class AnalyticalParameters:
    alpha1: float = 1 / 3
    alpha2: float = 1 / np.log(4)
    beta1: float = 0.0
    lambda1: float = 0.45
    lambda2: float = 0.45
    lambda3: float = 0.10
    kappa: float = 0.0
    omega: float = 1.0
    xi: float = 0.0
    load: LoadCoefficients = field(default_factory=LoadCoefficients)

    def __post_init__(self) -> None:
        if self.omega <= 0:
            raise ValueError("omega must be positive to preserve monotonicity of S(f)")
        if min(self.lambda1, self.lambda2, self.lambda3, self.kappa) < 0:
            raise ValueError("aggregation weights must be non-negative")

    def with_weights(self, **kw: float) -> AnalyticalParameters:
        return replace(self, **kw)

    @classmethod
    def from_mapping(cls, spec: Mapping[str, Any]) -> AnalyticalParameters:
        spec = dict(spec)
        load = LoadCoefficients.from_mapping(spec.pop("load", {}))
        for key in ("alpha1", "alpha2"):
            if isinstance(spec.get(key), str):
                spec[key] = _parse_coefficient(spec[key])
        known = {f for f in cls.__dataclass_fields__ if f != "load"}
        return cls(load=load, **{k: float(v) for k, v in spec.items() if k in known})

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["load"] = asdict(self.load)
        return d


@dataclass(frozen=True)
class RiskDecomposition:
    r1: FloatArray
    r2: FloatArray
    divergence: FloatArray
    geometric: FloatArray
    entropy: FloatArray
    dispersion: FloatArray
    standardized_latency: FloatArray
    load: FloatArray
    raw: FloatArray
    score: FloatArray

    def contributions(self, p: AnalyticalParameters) -> dict[str, FloatArray]:
        return {
            "configuration": p.lambda1 * self.r1,
            "structure": p.lambda2 * self.r2,
            "divergence": p.lambda3 * self.divergence,
            "load": p.kappa * self.load,
        }

    def to_records(self) -> list[dict[str, float]]:
        n = self.score.shape[0]
        keys = ("r1", "r2", "divergence", "geometric", "entropy", "dispersion", "load", "raw", "score")
        cols = {k: np.atleast_1d(getattr(self, k)) for k in keys}
        lat = np.atleast_2d(self.standardized_latency)
        recs = []
        for i in range(n):
            r = {k: float(cols[k][i]) for k in keys}
            r.update({f"latency_z_{j + 1}": float(lat[i, j]) for j in range(lat.shape[1])})
            recs.append(r)
        return recs


class AnalyticalRiskModel:
    def __init__(self, params: AnalyticalParameters | None = None, reference: LatencyReference | None = None):
        self.params = params or AnalyticalParameters()
        self.reference = reference

    def with_params(self, params: AnalyticalParameters) -> AnalyticalRiskModel:
        return AnalyticalRiskModel(params, self.reference)

    def calibrate(self, H: ArrayLike, latencies: ArrayLike | None = None, ddof: int = 0) -> AnalyticalRiskModel:
        H_ = np.asarray(H, dtype=np.float64)
        L = latency_proxy(H_) if latencies is None else np.asarray(latencies, dtype=np.float64)
        self.reference = LatencyReference.fit(L, ddof=ddof)
        return self

    def configuration_risk(self, H: FloatArray) -> FloatArray:
        p = self.params
        return p.alpha1 * np.sum(np.abs(H[..., 0, :]), axis=-1) + p.beta1

    def structural_risk(self, H: FloatArray) -> FloatArray:
        return self.params.alpha2 * np.log1p(np.sum(H[..., 1, :] ** 2, axis=-1))

    def decompose(self, H: ArrayLike, latencies: ArrayLike | None = None) -> RiskDecomposition:
        H_ = np.asarray(H, dtype=np.float64)
        single = H_.ndim == 2
        if single:
            H_ = H_[None]
            if latencies is not None:
                latencies = np.asarray(latencies, dtype=np.float64)[None]
        p = self.params
        L = latency_proxy(H_) if latencies is None else np.asarray(latencies, dtype=np.float64)
        ref = self.reference or LatencyReference.identity()
        ell = ref.standardize(L, p.load.epsilon)
        r1 = self.configuration_risk(H_)
        r2 = self.structural_risk(H_)
        D = cross_layer_divergence(H_)
        E = symbolic_load(ell, H_, p.load)
        raw = p.lambda1 * r1 + p.lambda2 * r2 + p.lambda3 * D + p.kappa * E
        S = logistic(p.omega * raw + p.xi)
        return RiskDecomposition(
            r1=r1,
            r2=r2,
            divergence=D,
            geometric=geometric_disagreement(H_),
            entropy=fusion_entropy(H_),
            dispersion=stage_dispersion(H_),
            standardized_latency=ell,
            load=E,
            raw=raw,
            score=S,
        )

    def score(self, H: ArrayLike, latencies: ArrayLike | None = None) -> FloatArray:
        return self.decompose(H, latencies).score
