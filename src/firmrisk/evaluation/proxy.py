from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from firmrisk.descriptor.masking import AttributeMask
from firmrisk.descriptor.schema import FirmwareDescriptor
from firmrisk.evaluation.statistics import correlation
from firmrisk.types import DescriptorCategory

Scorer = Callable[[Sequence[FirmwareDescriptor]], np.ndarray]


@dataclass(frozen=True)
class ProxyWeights:
    exposure: float = 0.40
    reachable_privilege: float = 0.35
    irregularity: float = 0.25


@dataclass
class ProxyRiskSignal:
    weights: ProxyWeights = field(default_factory=ProxyWeights)

    def _exposure(self, d: FirmwareDescriptor) -> float:
        svc = d.configuration.active_services
        if svc:
            wan = sum(1 for s in svc if s.exposure == "wan")
            lan = sum(1 for s in svc if s.exposure == "lan")
            return float(np.clip((wan + 0.35 * lan) / max(len(svc), 1), 0.0, 1.0))
        return float(d.configuration.attributes.get("service_exposure") or 0.0)

    def _reachable_privilege(self, d: FirmwareDescriptor) -> float:
        svc = d.configuration.active_services
        if svc:
            reach = [s for s in svc if s.exposure in ("wan", "lan")]
            if not reach:
                return 0.0
            return float(np.mean([1.0 if s.privileged else 0.0 for s in reach]))
        return float(d.configuration.attributes.get("privilege_concentration") or 0.0)

    def _irregularity(self, d: FirmwareDescriptor) -> float:
        obs = d.structure.observed()
        if not obs:
            return 0.0
        return float(np.clip(np.mean(list(obs.values())), 0.0, 1.0))

    def __call__(self, d: FirmwareDescriptor) -> float:
        w = self.weights
        return (
            w.exposure * self._exposure(d) + w.reachable_privilege * self._reachable_privilege(d) + w.irregularity * self._irregularity(d)
        )

    def batch(self, ds: Sequence[FirmwareDescriptor]) -> np.ndarray:
        return np.array([self(d) for d in ds], dtype=np.float64)


def exposure_heuristic(ds: Sequence[FirmwareDescriptor]) -> np.ndarray:
    return np.array([sum(1 for s in d.configuration.active_services if s.exposure == "wan") for d in ds], dtype=np.float64)


def shallow_linear(ds: Sequence[FirmwareDescriptor], coef: Mapping[str, float] | None = None) -> np.ndarray:
    coef = coef or {"services": 0.04, "wan": 0.25, "root": 0.15, "policies": 0.05, "struct": 0.3}
    out = []
    for d in ds:
        svc = d.configuration.active_services
        obs = d.structure.observed()
        out.append(
            coef["services"] * len(svc)
            + coef["wan"] * sum(1 for s in svc if s.exposure == "wan")
            + coef["root"] * sum(1 for s in svc if s.privileged)
            + coef["policies"] * sum(1 for p in d.configuration.policies if p.target == "ACCEPT")
            + coef["struct"] * (np.mean(list(obs.values())) if obs else 0.0)
        )
    return np.asarray(out, dtype=np.float64)


@dataclass
class ProxyAlignmentStudy:
    proxy: ProxyRiskSignal = field(default_factory=ProxyRiskSignal)
    mask_fractions: Sequence[float] = (0.2, 0.5)
    categories: Sequence[DescriptorCategory] = (
        DescriptorCategory.METADATA,
        DescriptorCategory.CONFIGURATION,
        DescriptorCategory.STRUCTURE,
    )
    seed: int = 2026

    def run(self, ds: Sequence[FirmwareDescriptor], scorers: Mapping[str, Scorer], primary: str) -> list[dict]:
        Y = self.proxy.batch(ds)
        rows = []
        for name, fn in scorers.items():
            rows.append({"method": name, "condition": "full", **correlation(fn(ds), Y)})
        primary_fn = scorers[primary]
        for cat in self.categories:
            for frac in self.mask_fractions:
                mask = AttributeMask(cat, frac, self.seed)
                masked = [mask.apply(d) for d in ds]
                rows.append(
                    {
                        "method": primary,
                        "condition": f"{int(round(frac * 100))}% {cat.value} mask",
                        **correlation(primary_fn(masked), Y),
                    }
                )
        return rows
