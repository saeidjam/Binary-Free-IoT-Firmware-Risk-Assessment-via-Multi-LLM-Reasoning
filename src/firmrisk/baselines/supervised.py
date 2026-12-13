from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from sklearn.base import ClassifierMixin, clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from firmrisk.baselines.base import BenchmarkScorer
from firmrisk.benchmark.remediation import RemediationBenchmark
from firmrisk.types import FloatArray

ESTIMATORS: Mapping[str, tuple[str, type[ClassifierMixin], dict[str, Any]]] = {
    "logistic_regression": (
        "Logistic regression",
        LogisticRegression,
        {"C": 1.0, "solver": "lbfgs", "max_iter": 1000},
    ),
    "random_forest": (
        "Random forest",
        RandomForestClassifier,
        {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 3, "random_state": 42, "n_jobs": 1},
    ),
    "gradient_boosting": (
        "Gradient boosting",
        GradientBoostingClassifier,
        {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 3, "random_state": 42},
    ),
}


@dataclass
class GroupedCrossValidatedScorer(BenchmarkScorer):
    estimator: ClassifierMixin = field(default_factory=lambda: LogisticRegression(max_iter=1000))
    display_name: str = "Supervised"
    n_splits: int = 5
    shuffle: bool = True
    seed: int = 42
    name: ClassVar[str] = "supervised"
    family: ClassVar[str] = "supervised"

    def splits(self, bench: RemediationBenchmark) -> list[tuple[np.ndarray, np.ndarray]]:
        cv = GroupKFold(n_splits=self.n_splits, shuffle=self.shuffle, random_state=self.seed if self.shuffle else None)
        folds = list(cv.split(bench.X, bench.y, groups=bench.pair_id))
        for tr, te in folds:
            if set(bench.pair_id[tr]) & set(bench.pair_id[te]):
                raise RuntimeError("pair leakage across partitions")
        return folds

    def score(self, bench: RemediationBenchmark) -> FloatArray:
        out = np.full(bench.n, np.nan)
        for tr, te in self.splits(bench):
            model = clone(self.estimator).fit(bench.X[tr], bench.y[tr])
            out[te] = model.predict_proba(bench.X[te])[:, list(model.classes_).index(1)]
        if np.isnan(out).any():
            raise RuntimeError("held-out predictions missing for some descriptors")
        return out

    def fold_sizes(self, bench: RemediationBenchmark) -> list[tuple[int, int]]:
        return [(len(tr), len(te)) for tr, te in self.splits(bench)]


def build_supervised(
    key: str, overrides: Mapping[str, Any] | None = None, n_splits: int = 5, seed: int = 42
) -> GroupedCrossValidatedScorer:
    label, cls, params = ESTIMATORS[key]
    return GroupedCrossValidatedScorer(cls(**{**params, **(overrides or {})}), label, n_splits=n_splits, seed=seed)
