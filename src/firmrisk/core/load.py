from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from firmrisk.types import FloatArray


def _per_stage(value: float | Sequence[float]) -> FloatArray:
    arr = np.atleast_1d(np.asarray(value, dtype=np.float64))
    if arr.size == 1:
        arr = np.repeat(arr, 3)
    if arr.shape != (3,):
        raise ValueError("per-stage coefficients require a scalar or three values")
    if np.any(arr <= 0):
        raise ValueError("load coefficients must be strictly positive")
    return arr


@dataclass(frozen=True)
class LoadCoefficients:
    zeta: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    xi: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    nu: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    eta: float = 1.0
    rho: float = 0.10
    epsilon: float = 1e-8

    def __post_init__(self) -> None:
        for name in ("zeta", "xi", "nu"):
            object.__setattr__(self, name, tuple(_per_stage(getattr(self, name)).tolist()))
        if self.eta <= 0 or self.rho <= 0 or self.epsilon <= 0:
            raise ValueError("eta, rho and epsilon must be strictly positive")

    @classmethod
    def from_mapping(cls, spec: Mapping) -> LoadCoefficients:
        kw = {}
        for k in ("zeta", "xi", "nu"):
            if k in spec:
                kw[k] = tuple(_per_stage(spec[k]).tolist())
        for k in ("eta", "rho", "epsilon"):
            if k in spec:
                kw[k] = float(spec[k])
        return cls(**kw)


@dataclass(frozen=True)
class LatencyReference:
    mean: FloatArray
    std: FloatArray
    n: int

    @classmethod
    def fit(cls, latencies: ArrayLike, ddof: int = 0) -> LatencyReference:
        L = np.asarray(latencies, dtype=np.float64)
        if L.ndim != 2 or L.shape[1] != 3:
            raise ValueError("latencies must have shape (n, 3)")
        finite = np.isfinite(L)
        mean = np.array([L[finite[:, j], j].mean() for j in range(3)])
        std = np.array([L[finite[:, j], j].std(ddof=ddof) for j in range(3)])
        return cls(mean=mean, std=std, n=int(L.shape[0]))

    @classmethod
    def identity(cls) -> LatencyReference:
        return cls(mean=np.zeros(3), std=np.ones(3), n=0)

    def standardize(self, latencies: ArrayLike, epsilon: float) -> FloatArray:
        L = np.asarray(latencies, dtype=np.float64)
        z = (L - self.mean) / (self.std + epsilon)
        return np.where(np.isfinite(z), z, 0.0)

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "n": self.n}

    @classmethod
    def from_dict(cls, d: Mapping) -> LatencyReference:
        return cls(mean=np.asarray(d["mean"], float), std=np.asarray(d["std"], float), n=int(d.get("n", 0)))


def latency_proxy(H: ArrayLike) -> FloatArray:
    return np.asarray(H, dtype=np.float64).mean(axis=-1)


def representation_indices(H: ArrayLike, coef: LoadCoefficients) -> tuple[FloatArray, FloatArray, FloatArray]:
    arr = np.asarray(H, dtype=np.float64)
    zeta, xi, nu = (np.asarray(getattr(coef, k)) for k in ("zeta", "xi", "nu"))
    c = zeta * np.sum(np.abs(arr), axis=-1)
    g = xi * np.sum(arr**2, axis=-1)
    T = np.broadcast_to(nu * arr.shape[-1], c.shape).astype(np.float64)
    return c, g, T


def symbolic_load(standardized_latency: ArrayLike, H: ArrayLike, coef: LoadCoefficients) -> FloatArray:
    ell = np.asarray(standardized_latency, dtype=np.float64)
    c, g, T = representation_indices(H, coef)
    ell_tot = ell.sum(axis=-1)
    c_tot = c.sum(axis=-1)
    g_tot = g.sum(axis=-1)
    T_tot = T.sum(axis=-1)
    return ell_tot * c_tot / (coef.eta + g_tot) + coef.rho * T_tot
