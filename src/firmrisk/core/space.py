from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from firmrisk.types import FloatArray, Stage

SERVICE_EXPOSURE = "service_exposure"
PRIVILEGE_CONCENTRATION = "privilege_concentration"
STRUCTURAL_IRREGULARITY = "structural_irregularity"


@dataclass(frozen=True)
class SemanticSpace:
    axes: tuple[str, ...]
    perspectives: Mapping[Stage, frozenset[str]]
    neutral: float = 0.5
    bounds: tuple[float, float] = (0.0, 1.0)
    _index: Mapping[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(set(self.axes)) != len(self.axes):
            raise ValueError("semantic axes must be unique")
        for stage in Stage.ordered():
            if stage not in self.perspectives:
                raise ValueError(f"missing perspective for stage {stage.value}")
            unknown = set(self.perspectives[stage]) - set(self.axes)
            if unknown:
                raise ValueError(f"perspective {stage.value} references unknown axes {sorted(unknown)}")
        object.__setattr__(self, "_index", {a: i for i, a in enumerate(self.axes)})

    @property
    def dim(self) -> int:
        return len(self.axes)

    def index(self, axis: str) -> int:
        return self._index[axis]

    def mask(self, stage: Stage) -> np.ndarray:
        m = np.zeros(self.dim, dtype=bool)
        for a in self.perspectives[stage]:
            m[self._index[a]] = True
        return m

    def project(self, stage: Stage, values: Mapping[str, float | None]) -> FloatArray:
        lo, hi = self.bounds
        h = np.full(self.dim, self.neutral, dtype=np.float64)
        for axis in self.perspectives[stage]:
            v = values.get(axis)
            if v is None or not np.isfinite(v):
                continue
            h[self._index[axis]] = float(np.clip(v, lo, hi))
        return h

    def project_matrix(self, X: FloatArray, columns: Sequence[str]) -> FloatArray:
        X = np.asarray(X, dtype=np.float64)
        col = {c: j for j, c in enumerate(columns)}
        missing = [a for a in self.axes if a not in col]
        if missing:
            raise KeyError(f"attribute matrix lacks semantic axes {missing}")
        aligned = X[:, [col[a] for a in self.axes]]
        H = np.empty((X.shape[0], 3, self.dim), dtype=np.float64)
        for stage in Stage.ordered():
            m = self.mask(stage)
            H[:, stage.index, :] = np.where(m[None, :], aligned, self.neutral)
        return H

    def assemble(self, stage_values: Mapping[Stage, Mapping[str, float | None]]) -> FloatArray:
        return np.stack([self.project(s, stage_values.get(s, {})) for s in Stage.ordered()], axis=0)

    def neutral_vector(self) -> FloatArray:
        return np.full(self.dim, self.neutral, dtype=np.float64)

    @classmethod
    def from_mapping(cls, spec: Mapping) -> SemanticSpace:
        axes = tuple(spec["axes"])
        persp = {Stage(k): frozenset(v) for k, v in spec["perspectives"].items()}
        return cls(axes=axes, perspectives=persp, neutral=float(spec.get("neutral", 0.5)))


DEFAULT_SPACE = SemanticSpace(
    axes=(SERVICE_EXPOSURE, PRIVILEGE_CONCENTRATION, STRUCTURAL_IRREGULARITY),
    perspectives={
        Stage.CONFIGURATION: frozenset({SERVICE_EXPOSURE, PRIVILEGE_CONCENTRATION}),
        Stage.STRUCTURE: frozenset({STRUCTURAL_IRREGULARITY}),
        Stage.FUSION: frozenset({SERVICE_EXPOSURE, PRIVILEGE_CONCENTRATION, STRUCTURAL_IRREGULARITY}),
    },
)
