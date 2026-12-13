from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from firmrisk.core.risk import logistic
from firmrisk.descriptor.schema import (
    Architecture,
    ConfigurationSemantics,
    Credential,
    Endpoint,
    FirmwareDescriptor,
    Metadata,
    Policy,
    Service,
    StructuralAbstraction,
)
from firmrisk.types import ExposureLevel
from firmrisk.utils.seeding import derive_seed

CONFIG_FEATURES: tuple[str, ...] = (
    "service_exposure",
    "privilege_concentration",
    "authentication_weakness",
    "policy_inconsistency",
    "credential_risk",
)
STRUCT_FEATURES: tuple[str, ...] = (
    "structural_irregularity",
    "branching_density",
    "loop_concentration",
    "call_shape_entropy",
    "dependency_depth",
)

_SERVICE_POOL = (
    ("dropbear", 22, "tcp"),
    ("uhttpd", 80, "tcp"),
    ("uhttpd-tls", 443, "tcp"),
    ("dnsmasq", 53, "udp"),
    ("odhcpd", 547, "udp"),
    ("telnetd", 23, "tcp"),
    ("miniupnpd", 1900, "udp"),
    ("snmpd", 161, "udp"),
    ("tr069", 7547, "tcp"),
    ("samba", 445, "tcp"),
    ("mosquitto", 1883, "tcp"),
    ("ntpd", 123, "udp"),
    ("lldpd", 0, "raw"),
    ("rpcd", 0, "unix"),
    ("ubusd", 0, "unix"),
    ("logd", 0, "unix"),
)


@dataclass(frozen=True)
class ExposureProfile:
    shift_c: Mapping[ExposureLevel, float] = field(
        default_factory=lambda: {ExposureLevel.LOW: -0.9, ExposureLevel.MEDIUM: 0.0, ExposureLevel.HIGH: 0.9}
    )
    shift_o: Mapping[ExposureLevel, float] = field(
        default_factory=lambda: {ExposureLevel.LOW: -0.6, ExposureLevel.MEDIUM: 0.0, ExposureLevel.HIGH: 0.6}
    )


def _correlated_cov(k: int, sd: float, rho: float) -> np.ndarray:
    C = np.full((k, k), rho)
    np.fill_diagonal(C, 1.0)
    return (sd**2) * C


@dataclass
class GaussianDescriptorGenerator:
    mu_c: np.ndarray = field(default_factory=lambda: np.zeros(len(CONFIG_FEATURES)))
    sigma_c: np.ndarray = field(default_factory=lambda: _correlated_cov(len(CONFIG_FEATURES), 0.8, 0.35))
    mu_o: np.ndarray = field(default_factory=lambda: np.zeros(len(STRUCT_FEATURES)))
    sigma_o: np.ndarray = field(default_factory=lambda: _correlated_cov(len(STRUCT_FEATURES), 0.7, 0.45))
    architecture_probs: Mapping[str, float] = field(default_factory=lambda: {"arm": 0.5, "mips": 0.3, "ppc": 0.2})
    profile: ExposureProfile = field(default_factory=ExposureProfile)
    seed: int = 42

    def __post_init__(self) -> None:
        for name in ("sigma_c", "sigma_o"):
            S = np.asarray(getattr(self, name), float)
            if not np.allclose(S, S.T) or np.min(np.linalg.eigvalsh(S)) <= 0:
                raise ValueError(f"{name} must be symmetric positive definite")
        p = np.array(list(self.architecture_probs.values()), float)
        if np.any(p < 0) or not np.isclose(p.sum(), 1.0):
            raise ValueError("architecture probabilities must form a distribution")

    def _sample_latent(self, rng: np.random.Generator, level: ExposureLevel) -> tuple[np.ndarray, np.ndarray]:
        c = rng.multivariate_normal(self.mu_c + self.profile.shift_c[level], self.sigma_c)
        o = rng.multivariate_normal(self.mu_o + self.profile.shift_o[level], self.sigma_o)
        return logistic(c), logistic(o)

    def _materialize_config(self, rng: np.random.Generator, c: np.ndarray) -> ConfigurationSemantics:
        exp, priv, auth, pol, cred = c
        n_services = int(np.clip(rng.poisson(6 + 14 * exp), 3, len(_SERVICE_POOL)))
        picks = rng.choice(len(_SERVICE_POOL), size=n_services, replace=False)
        services = []
        for idx in picks:
            name, port, proto = _SERVICE_POOL[idx]
            wan = rng.random() < 0.15 + 0.7 * exp
            root = rng.random() < 0.2 + 0.7 * priv
            weak = rng.random() < 0.1 + 0.7 * auth
            services.append(
                Service(
                    name=name,
                    enabled=True,
                    user="root" if root else name[:8],
                    privileged=root,
                    capabilities=["CAP_NET_ADMIN", "CAP_NET_RAW"] if root and rng.random() < 0.5 else [],
                    endpoints=[] if proto in ("unix", "raw") else [Endpoint(protocol=proto, port=port, interface="wan" if wan else "lan")],
                    authentication="none" if weak else "password",
                )
            )
        policies = [
            Policy(
                name=f"rule-{i}",
                source_zone="wan" if rng.random() < 0.3 + 0.6 * pol else "lan",
                dest_zone=None,
                target="ACCEPT" if rng.random() < 0.3 + 0.6 * pol else "REJECT",
                proto="tcp",
                dest_port=int(rng.integers(1, 65535)),
            )
            for i in range(int(rng.integers(2, 9)))
        ]
        creds = [
            Credential(account="root", uid=0, shell="/bin/ash", password_state="empty" if cred > 0.7 else "hashed"),
            Credential(account="admin", uid=1000, shell="/bin/ash", password_state="default" if cred > 0.55 else "hashed"),
        ]
        return ConfigurationSemantics(
            services=services,
            policies=policies,
            credentials=creds,
            attributes=dict(zip(CONFIG_FEATURES, map(float, c), strict=True)),
        )

    def _materialize_structure(self, o: np.ndarray) -> StructuralAbstraction:
        irr, branch, loop, ent, depth = o
        return StructuralAbstraction(
            branching_density=float(branch),
            loop_concentration=float(loop),
            call_shape_entropy=float(ent),
            dependency_depth=float(depth),
            structural_irregularity=float(irr),
            source="synthetic",
        )

    def sample(self, n: int, level: ExposureLevel | str, start: int = 0) -> list[FirmwareDescriptor]:
        level = ExposureLevel(level)
        archs = list(self.architecture_probs)
        probs = np.array([self.architecture_probs[a] for a in archs], float)
        out = []
        for i in range(start, start + n):
            rng = np.random.default_rng(derive_seed(self.seed, level.value, i))
            c, o = self._sample_latent(rng, level)
            arch = archs[int(rng.choice(len(archs), p=probs))]
            out.append(
                FirmwareDescriptor(
                    descriptor_id=f"syn-{level.value}-{i:05d}",
                    metadata=Metadata(
                        vendor="synthetic",
                        family="openwrt-like",
                        version=f"{int(rng.integers(18, 25))}.{int(rng.integers(1, 13)):02d}.{int(rng.integers(0, 6))}",
                        architecture=Architecture(arch),
                    ),
                    configuration=self._materialize_config(rng, c),
                    structure=self._materialize_structure(o),
                    tags={"exposure_level": level.value, "generator_seed": self.seed},
                )
            )
        return out

    def sample_levels(self, n_per_level: int, levels: Sequence[ExposureLevel | str]) -> list[FirmwareDescriptor]:
        out: list[FirmwareDescriptor] = []
        for lvl in levels:
            out.extend(self.sample(n_per_level, lvl))
        return out
