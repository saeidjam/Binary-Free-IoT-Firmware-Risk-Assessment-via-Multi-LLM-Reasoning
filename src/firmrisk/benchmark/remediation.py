from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from firmrisk.core.risk import logistic
from firmrisk.core.space import PRIVILEGE_CONCENTRATION, SERVICE_EXPOSURE, STRUCTURAL_IRREGULARITY
from firmrisk.types import BoolArray, FloatArray, IntArray

if TYPE_CHECKING:
    from firmrisk.descriptor.schema import FirmwareDescriptor

ATTRIBUTES: tuple[str, str, str] = (SERVICE_EXPOSURE, PRIVILEGE_CONCENTRATION, STRUCTURAL_IRREGULARITY)
SHORT = {SERVICE_EXPOSURE: "x_e", PRIVILEGE_CONCENTRATION: "x_p", STRUCTURAL_IRREGULARITY: "x_s"}


@dataclass(frozen=True)
class RemediationBenchmarkSpec:
    n_pairs: int = 60
    n_visible: int = 40
    baseline_sd: float = 0.85
    perturbation_low: float = 0.35
    perturbation_high: float = 1.15
    seed: int = 42
    attributes: tuple[str, ...] = ATTRIBUTES

    def __post_init__(self) -> None:
        if not 0 <= self.n_visible <= self.n_pairs:
            raise ValueError("n_visible must lie in [0, n_pairs]")
        if self.perturbation_low < 0 or self.perturbation_high <= self.perturbation_low:
            raise ValueError("invalid perturbation interval")

    @classmethod
    def from_mapping(cls, spec: Mapping) -> RemediationBenchmarkSpec:
        kw = {k: v for k, v in spec.items() if k in cls.__dataclass_fields__}
        if "attributes" in kw:
            kw["attributes"] = tuple(kw["attributes"])
        return cls(**kw)


@dataclass(frozen=True)
class RemediationBenchmark:
    spec: RemediationBenchmarkSpec
    X: FloatArray
    y: IntArray
    pair_id: IntArray
    visible: BoolArray
    baseline: FloatArray = field(repr=False)
    perturbation: FloatArray = field(repr=False)

    @classmethod
    def generate(cls, spec: RemediationBenchmarkSpec | None = None) -> RemediationBenchmark:
        spec = spec or RemediationBenchmarkSpec()
        rng = np.random.default_rng(spec.seed)
        k = len(spec.attributes)
        indicators = np.r_[np.ones(spec.n_visible), np.zeros(spec.n_pairs - spec.n_visible)]
        rng.shuffle(indicators)
        baseline = rng.normal(0.0, spec.baseline_sd, size=(spec.n_pairs, k))
        delta = rng.uniform(spec.perturbation_low, spec.perturbation_high, size=(spec.n_pairs, k))
        delta *= indicators[:, None]
        affected = logistic(baseline + delta)
        remediated = logistic(baseline)
        X = np.vstack([affected, remediated])
        y = np.r_[np.ones(spec.n_pairs, dtype=np.int64), np.zeros(spec.n_pairs, dtype=np.int64)]
        pair = np.r_[np.arange(spec.n_pairs), np.arange(spec.n_pairs)].astype(np.int64)
        vis = np.r_[indicators, indicators].astype(bool)
        return cls(spec=spec, X=X, y=y, pair_id=pair, visible=vis, baseline=baseline, perturbation=delta)

    @property
    def n(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_pairs(self) -> int:
        return self.spec.n_pairs

    @property
    def attributes(self) -> tuple[str, ...]:
        return self.spec.attributes

    def column(self, name: str) -> FloatArray:
        return self.X[:, self.attributes.index(name)]

    @cached_property
    def affected_index(self) -> IntArray:
        return np.flatnonzero(self.y == 1)[np.argsort(self.pair_id[self.y == 1])]

    @cached_property
    def remediated_index(self) -> IntArray:
        return np.flatnonzero(self.y == 0)[np.argsort(self.pair_id[self.y == 0])]

    @cached_property
    def pair_visible(self) -> BoolArray:
        return self.visible[self.affected_index]

    def paired(self, scores: FloatArray) -> tuple[FloatArray, FloatArray]:
        s = np.asarray(scores, dtype=np.float64)
        return s[self.affected_index], s[self.remediated_index]

    def unique_profiles(self, decimals: int = 3) -> tuple[FloatArray, IntArray]:
        rounded = np.round(self.X, decimals)
        profiles, inverse = np.unique(rounded, axis=0, return_inverse=True)
        return profiles, inverse.reshape(-1).astype(np.int64)

    def records(self) -> Iterator[dict]:
        for i in range(self.n):
            rec = {
                "descriptor_id": f"bench-{int(self.pair_id[i]):03d}-{'A' if self.y[i] else 'R'}",
                "pair_id": int(self.pair_id[i]),
                "label": int(self.y[i]),
                "visible": bool(self.visible[i]),
            }
            rec.update({a: float(self.X[i, j]) for j, a in enumerate(self.attributes)})
            yield rec

    def to_descriptors(self) -> list[FirmwareDescriptor]:
        from firmrisk.descriptor.schema import ConfigurationSemantics, FirmwareDescriptor, StructuralAbstraction

        out = []
        for rec in self.records():
            out.append(
                FirmwareDescriptor(
                    descriptor_id=rec["descriptor_id"],
                    configuration=ConfigurationSemantics(attributes={a: rec[a] for a in self.attributes if a != STRUCTURAL_IRREGULARITY}),
                    structure=StructuralAbstraction(structural_irregularity=rec.get(STRUCTURAL_IRREGULARITY), source="benchmark"),
                    tags={"pair_id": rec["pair_id"], "label": rec["label"], "visible": rec["visible"]},
                )
            )
        return out

    def summary(self) -> dict:
        return {
            "descriptors": self.n,
            "pairs": self.n_pairs,
            "visible_pairs": int(self.pair_visible.sum()),
            "invisible_pairs": int((~self.pair_visible).sum()),
            "identical_invisible": bool(
                np.allclose(self.X[self.affected_index][~self.pair_visible], self.X[self.remediated_index][~self.pair_visible])
            ),
            "seed": self.spec.seed,
        }
