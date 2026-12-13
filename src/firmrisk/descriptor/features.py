from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from firmrisk.core.risk import logistic
from firmrisk.core.space import PRIVILEGE_CONCENTRATION, SERVICE_EXPOSURE, STRUCTURAL_IRREGULARITY
from firmrisk.descriptor.schema import FirmwareDescriptor, Service

_HIGH_RISK_PORTS = frozenset({21, 23, 69, 161, 445, 1900, 5555, 7547, 8080, 8291, 37215, 52869})
_EXPOSURE_W = {"wan": 1.0, "lan": 0.45, "local": 0.1, "none": 0.0}
_AUTH_W = {"none": 1.0, "default": 0.9, "unknown": 0.5, "password": 0.25, "key": 0.1}


@dataclass(frozen=True)
class FeaturizerWeights:
    exposure_scale: float = 0.55
    exposure_bias: float = -2.2
    privilege_scale: float = 2.4
    privilege_bias: float = -1.1
    structural_weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "branching_density": 0.30,
            "loop_concentration": 0.20,
            "call_shape_entropy": 0.25,
            "dependency_depth": 0.25,
        }
    )


@dataclass
class DescriptorFeaturizer:
    weights: FeaturizerWeights = field(default_factory=FeaturizerWeights)

    @staticmethod
    def _service_exposure_mass(s: Service) -> float:
        mass = 0.0
        for e in s.endpoints:
            w = _EXPOSURE_W[e.interface]
            if e.port is not None and e.port in _HIGH_RISK_PORTS:
                w *= 1.5
            mass = max(mass, w)
        return mass * (0.5 + 0.5 * _AUTH_W[s.authentication])

    def service_exposure(self, d: FirmwareDescriptor) -> float | None:
        attr = d.configuration.attributes.get(SERVICE_EXPOSURE)
        if attr is not None:
            return float(attr)
        services = d.configuration.active_services
        if not services:
            return None
        mass = sum(self._service_exposure_mass(s) for s in services)
        open_wan = sum(1 for p in d.configuration.policies if p.source_zone == "wan" and p.target == "ACCEPT" and p.dest_port)
        w = self.weights
        return float(logistic(w.exposure_scale * (mass + 0.5 * open_wan) + w.exposure_bias))

    def privilege_concentration(self, d: FirmwareDescriptor) -> float | None:
        attr = d.configuration.attributes.get(PRIVILEGE_CONCENTRATION)
        if attr is not None:
            return float(attr)
        services = d.configuration.active_services
        if not services:
            return None
        priv = np.array([1.0 if (s.privileged or s.user in (None, "root")) else 0.0 for s in services])
        reach = np.array([self._service_exposure_mass(s) for s in services])
        caps = np.array([min(len(s.capabilities), 6) / 6 for s in services])
        weak_creds = sum(1 for c in d.configuration.credentials if c.password_state in ("empty", "default") and c.interactive)
        conc = float(np.mean(priv * (0.4 + 0.6 * reach)) + 0.25 * caps.mean() + 0.15 * min(weak_creds, 3))
        w = self.weights
        return float(logistic(w.privilege_scale * conc + w.privilege_bias))

    def structural_irregularity(self, d: FirmwareDescriptor) -> float | None:
        st = d.structure
        if st.structural_irregularity is not None:
            return float(st.structural_irregularity)
        obs = st.observed()
        ws = self.weights.structural_weights
        keys = [k for k in ws if k in obs]
        if not keys:
            return None
        num = sum(ws[k] * float(np.clip(obs[k], 0.0, 1.0)) for k in keys)
        return float(num / sum(ws[k] for k in keys))

    def transform(self, d: FirmwareDescriptor) -> dict[str, float | None]:
        return {
            SERVICE_EXPOSURE: self.service_exposure(d),
            PRIVILEGE_CONCENTRATION: self.privilege_concentration(d),
            STRUCTURAL_IRREGULARITY: self.structural_irregularity(d),
        }
