from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from firmrisk.types import DescriptorCategory

Exposure = Literal["wan", "lan", "local", "none"]
AuthState = Literal["none", "default", "password", "key", "unknown"]
PasswordState = Literal["empty", "default", "locked", "hashed", "unknown"]


class Architecture(str, Enum):
    ARM = "arm"
    AARCH64 = "aarch64"
    MIPS = "mips"
    MIPSEL = "mipsel"
    PPC = "ppc"
    X86 = "x86"
    X86_64 = "x86_64"
    RISCV = "riscv"
    OTHER = "other"

    @classmethod
    def coerce(cls, value: str | None) -> Architecture:
        if not value:
            return cls.OTHER
        v = value.lower()
        for key, arch in (
            ("aarch64", cls.AARCH64),
            ("arm64", cls.AARCH64),
            ("arm", cls.ARM),
            ("mipsel", cls.MIPSEL),
            ("mips", cls.MIPS),
            ("powerpc", cls.PPC),
            ("ppc", cls.PPC),
            ("x86_64", cls.X86_64),
            ("amd64", cls.X86_64),
            ("i386", cls.X86),
            ("x86", cls.X86),
            ("riscv", cls.RISCV),
        ):
            if key in v:
                return arch
        return cls.OTHER


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, validate_assignment=True)


class Metadata(_Model):
    vendor: str | None = None
    family: str | None = None
    model: str | None = None
    version: str | None = None
    architecture: Architecture = Architecture.OTHER
    target: str | None = None
    kernel: str | None = None
    build_date: str | None = None
    extras: dict[str, Any] = Field(default_factory=dict)

    @field_validator("architecture", mode="before")
    @classmethod
    def _arch(cls, v: Any) -> Architecture:
        return v if isinstance(v, Architecture) else Architecture.coerce(str(v) if v is not None else None)


class Endpoint(_Model):
    protocol: Literal["tcp", "udp", "raw", "unix", "other"] = "tcp"
    port: int | None = Field(default=None, ge=0, le=65535)
    interface: Exposure = "lan"


class Service(_Model):
    name: str
    enabled: bool = True
    user: str | None = None
    privileged: bool = False
    capabilities: list[str] = Field(default_factory=list)
    endpoints: list[Endpoint] = Field(default_factory=list)
    authentication: AuthState = "unknown"
    start_priority: int | None = None
    sandboxed: bool | None = None

    @property
    def exposure(self) -> Exposure:
        order = {"wan": 3, "lan": 2, "local": 1, "none": 0}
        if not self.endpoints:
            return "local"
        return max((e.interface for e in self.endpoints), key=order.__getitem__)


class Policy(_Model):
    name: str | None = None
    source_zone: str | None = None
    dest_zone: str | None = None
    target: Literal["ACCEPT", "REJECT", "DROP", "MARK", "NOTRACK", "OTHER"] = "OTHER"
    proto: str | None = None
    dest_port: int | str | None = None

    @field_validator("target", mode="before")
    @classmethod
    def _target(cls, v: Any) -> str:
        s = str(v or "OTHER").upper()
        return s if s in {"ACCEPT", "REJECT", "DROP", "MARK", "NOTRACK"} else "OTHER"


class Credential(_Model):
    account: str
    uid: int | None = None
    gid: int | None = None
    shell: str | None = None
    password_state: PasswordState = "unknown"

    @property
    def interactive(self) -> bool:
        return bool(self.shell) and not str(self.shell).endswith(("nologin", "false"))


class ConfigurationSemantics(_Model):
    services: list[Service] = Field(default_factory=list)
    policies: list[Policy] = Field(default_factory=list)
    credentials: list[Credential] = Field(default_factory=list)
    privileged_components: list[str] = Field(default_factory=list)
    zones: dict[str, dict[str, Any]] = Field(default_factory=dict)
    attributes: dict[str, float | None] = Field(default_factory=dict)

    @property
    def active_services(self) -> list[Service]:
        return [s for s in self.services if s.enabled]


class StructuralAbstraction(_Model):
    structural_irregularity: float | None = None
    branching_density: float | None = None
    loop_concentration: float | None = None
    call_shape_entropy: float | None = None
    dependency_depth: float | None = None
    component_count: int | None = None
    interaction_edges: int | None = None
    opcode_shape: dict[str, float] = Field(default_factory=dict)
    source: str | None = None

    def observed(self) -> dict[str, float]:
        keys = (
            "structural_irregularity",
            "branching_density",
            "loop_concentration",
            "call_shape_entropy",
            "dependency_depth",
        )
        return {k: float(getattr(self, k)) for k in keys if getattr(self, k) is not None}

    @property
    def is_empty(self) -> bool:
        return not self.observed() and self.component_count is None and not self.opcode_shape


class Artifacts(_Model):
    firmware_image: str | None = None
    extracted_rootfs: str | None = None
    manifest_dir: str | None = None


class FirmwareDescriptor(_Model):
    descriptor_id: str
    metadata: Metadata = Field(default_factory=Metadata)
    configuration: ConfigurationSemantics = Field(default_factory=ConfigurationSemantics)
    structure: StructuralAbstraction = Field(default_factory=StructuralAbstraction)
    artifacts: Artifacts = Field(default_factory=Artifacts)
    tags: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> FirmwareDescriptor:
        if not self.descriptor_id.strip():
            raise ValueError("descriptor_id must be non-empty")
        return self

    def view(self, category: DescriptorCategory) -> dict[str, Any]:
        part = {
            DescriptorCategory.METADATA: self.metadata,
            DescriptorCategory.CONFIGURATION: self.configuration,
            DescriptorCategory.STRUCTURE: self.structure,
        }[category]
        return part.model_dump(mode="json", exclude_none=True, exclude_defaults=False)

    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "m": self.view(DescriptorCategory.METADATA),
                "c": self.view(DescriptorCategory.CONFIGURATION),
                "o": self.view(DescriptorCategory.STRUCTURE),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def missing_evidence(self) -> list[str]:
        missing = []
        if self.structure.is_empty:
            missing.append("structure")
        if not self.configuration.services and not self.configuration.attributes:
            missing.append("configuration")
        if self.metadata.version is None and self.metadata.architecture == Architecture.OTHER:
            missing.append("metadata")
        return missing
