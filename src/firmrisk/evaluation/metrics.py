from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import average_precision_score, roc_auc_score

from firmrisk.benchmark.remediation import RemediationBenchmark
from firmrisk.types import FloatArray

TIE_TOLERANCE = 1e-12


def auroc(y: ArrayLike, s: ArrayLike) -> float:
    return float(roc_auc_score(np.asarray(y), np.asarray(s, dtype=np.float64)))


def average_precision(y: ArrayLike, s: ArrayLike) -> float:
    return float(average_precision_score(np.asarray(y), np.asarray(s, dtype=np.float64)))


def paired_credit(affected: ArrayLike, remediated: ArrayLike, tol: float = TIE_TOLERANCE) -> FloatArray:
    diff = np.asarray(affected, np.float64) - np.asarray(remediated, np.float64)
    return np.where(diff > tol, 1.0, np.where(np.abs(diff) <= tol, 0.5, 0.0))


def paired_ranking_accuracy(affected: ArrayLike, remediated: ArrayLike, tol: float = TIE_TOLERANCE) -> float:
    return float(paired_credit(affected, remediated, tol).mean())


@dataclass(frozen=True)
class DiscriminationReport:
    method: str
    auroc: float
    ap: float
    pra: float
    pra_visible: float
    pra_invisible: float
    delta_s: float
    n: int

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate_scores(method: str, bench: RemediationBenchmark, scores: ArrayLike) -> DiscriminationReport:
    s = np.asarray(scores, dtype=np.float64)
    if s.shape != (bench.n,):
        raise ValueError(f"{method}: expected {bench.n} scores, got shape {s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError(f"{method}: non-finite scores")
    a, r = bench.paired(s)
    credit = paired_credit(a, r)
    vis = bench.pair_visible
    return DiscriminationReport(
        method=method,
        auroc=auroc(bench.y, s),
        ap=average_precision(bench.y, s),
        pra=float(credit.mean()),
        pra_visible=float(credit[vis].mean()) if vis.any() else float("nan"),
        pra_invisible=float(credit[~vis].mean()) if (~vis).any() else float("nan"),
        delta_s=float(np.mean(a - r)),
        n=int(s.size),
    )
