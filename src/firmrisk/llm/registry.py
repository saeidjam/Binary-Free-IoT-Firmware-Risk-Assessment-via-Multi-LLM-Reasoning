from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from firmrisk.llm.client import ChatClient, DecodingConfig, EndpointConfig, RequestLog, RetryPolicy
from firmrisk.types import Stage
from firmrisk.utils.io import load_dotenv, load_yaml


@dataclass(frozen=True)
class RoleAssignment:
    configuration: str
    structure: str
    fusion: str

    def endpoint_for(self, stage: Stage) -> str:
        return getattr(self, stage.value)

    @classmethod
    def homogeneous(cls, endpoint: str) -> RoleAssignment:
        return cls(endpoint, endpoint, endpoint)


@dataclass
class LLMRegistry:
    endpoints: dict[str, EndpointConfig]
    roles: RoleAssignment
    decoding: dict[Stage, DecodingConfig]
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    request_log: Path | None = None
    log_text: bool = False
    repair_attempts: int = 2
    single_llm: str | None = None

    @classmethod
    def from_yaml(cls, path: str | Path, dotenv: str | Path | None = ".env") -> LLMRegistry:
        if dotenv:
            load_dotenv(dotenv)
        spec: Mapping[str, Any] = load_yaml(path)
        endpoints = {n: EndpointConfig.from_mapping(n, e) for n, e in spec["endpoints"].items()}
        r = spec["roles"]
        roles = RoleAssignment(r["configuration"], r["structure"], r["fusion"])
        for name in (roles.configuration, roles.structure, roles.fusion):
            if name not in endpoints:
                raise KeyError(f"role references unknown endpoint '{name}'")
        base = spec.get("decoding", {})
        decoding = {s: DecodingConfig.from_mapping({**base.get("default", {}), **base.get(s.value, {})}) for s in Stage.ordered()}
        logs = spec.get("logging", {})
        return cls(
            endpoints=endpoints,
            roles=roles,
            decoding=decoding,
            retry=RetryPolicy.from_mapping(spec.get("retry", {})),
            request_log=Path(logs["request_log"]) if logs.get("request_log") else None,
            log_text=bool(logs.get("include_text", False)),
            repair_attempts=int(spec.get("repair_attempts", 2)),
            single_llm=spec.get("single_llm"),
        )

    def with_roles(self, roles: RoleAssignment) -> LLMRegistry:
        return LLMRegistry(
            self.endpoints, roles, self.decoding, self.retry, self.request_log, self.log_text, self.repair_attempts, self.single_llm
        )

    def client(self, name: str) -> ChatClient:
        return ChatClient(self.endpoints[name], self.retry, RequestLog(self.request_log, self.log_text))
