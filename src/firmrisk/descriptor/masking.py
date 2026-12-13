from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from firmrisk.descriptor.schema import FirmwareDescriptor, Metadata
from firmrisk.types import DescriptorCategory
from firmrisk.utils.seeding import derive_seed

_META_FIELDS = ("vendor", "family", "model", "version", "target", "kernel", "build_date")
_STRUCT_FIELDS = (
    "structural_irregularity",
    "branching_density",
    "loop_concentration",
    "call_shape_entropy",
    "dependency_depth",
    "component_count",
    "interaction_edges",
)


@dataclass(frozen=True)
class AttributeMask:
    category: DescriptorCategory
    fraction: float
    seed: int = 2026

    def __post_init__(self) -> None:
        if not 0.0 <= self.fraction <= 1.0:
            raise ValueError("mask fraction must lie in [0, 1]")

    def _select(self, keys: list[str], token: str) -> set[str]:
        if not keys or self.fraction == 0:
            return set()
        rng = np.random.default_rng(derive_seed(self.seed, self.category.value, self.fraction, token))
        k = int(round(self.fraction * len(keys)))
        k = max(1, k) if self.fraction > 0 else 0
        return set(rng.choice(keys, size=min(k, len(keys)), replace=False).tolist())

    def apply(self, d: FirmwareDescriptor) -> FirmwareDescriptor:
        out = d.model_copy(deep=True)
        if self.category is DescriptorCategory.METADATA:
            present = [f for f in _META_FIELDS if getattr(out.metadata, f) is not None]
            drop = self._select(present + ["architecture"], d.descriptor_id)
            for f in drop:
                if f == "architecture":
                    out.metadata.architecture = Metadata().architecture
                else:
                    setattr(out.metadata, f, None)
        elif self.category is DescriptorCategory.CONFIGURATION:
            cfg = out.configuration
            items = (
                [f"svc:{i}" for i in range(len(cfg.services))]
                + [f"pol:{i}" for i in range(len(cfg.policies))]
                + [f"cred:{i}" for i in range(len(cfg.credentials))]
                + [f"attr:{k}" for k, v in cfg.attributes.items() if v is not None]
            )
            drop = self._select(items, d.descriptor_id)
            cfg.services = [s for i, s in enumerate(cfg.services) if f"svc:{i}" not in drop]
            cfg.policies = [p for i, p in enumerate(cfg.policies) if f"pol:{i}" not in drop]
            cfg.credentials = [c for i, c in enumerate(cfg.credentials) if f"cred:{i}" not in drop]
            cfg.attributes = {k: (None if f"attr:{k}" in drop else v) for k, v in cfg.attributes.items()}
        else:
            present = [f for f in _STRUCT_FIELDS if getattr(out.structure, f) is not None]
            for f in self._select(present, d.descriptor_id):
                setattr(out.structure, f, None)
        out.tags = {**out.tags, "mask": {"category": self.category.value, "fraction": self.fraction}}
        return out
