from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from firmrisk.core.load import LatencyReference
from firmrisk.core.risk import AnalyticalParameters, AnalyticalRiskModel
from firmrisk.core.space import DEFAULT_SPACE, SemanticSpace
from firmrisk.descriptor.features import DescriptorFeaturizer
from firmrisk.descriptor.schema import FirmwareDescriptor
from firmrisk.llm.client import ChatClient
from firmrisk.llm.registry import LLMRegistry
from firmrisk.llm.stages import ConfigurationInterpreter, SemanticFusion, StageResult, StructuralAnalyzer
from firmrisk.types import FloatArray, Stage
from firmrisk.utils.logging import get_logger
from firmrisk.utils.seeding import derive_seed

log = get_logger("pipeline")


class DescriptorValidationError(ValueError):
    pass


def validate_descriptor(d: FirmwareDescriptor, require: Sequence[str] = ("configuration",)) -> list[str]:
    missing = d.missing_evidence()
    blocking = [m for m in missing if m in require]
    if blocking:
        raise DescriptorValidationError(f"{d.descriptor_id}: required evidence missing: {blocking}")
    return missing


def normalize_descriptor(d: FirmwareDescriptor) -> FirmwareDescriptor:
    out = d.model_copy(deep=True)
    attrs = out.configuration.attributes
    out.configuration.attributes = {k: (None if v is None or not np.isfinite(v) else float(np.clip(v, 0.0, 1.0))) for k, v in attrs.items()}
    st = out.structure
    for k, v in st.observed().items():
        setattr(st, k, float(np.clip(v, 0.0, 1.0)))
    out.configuration.services = sorted(out.configuration.services, key=lambda s: s.name)
    return out


@dataclass
class Assessment:
    descriptor_id: str
    fingerprint: str
    seed: int | None
    H: FloatArray
    latencies: FloatArray
    score: float
    decomposition: dict[str, float]
    stage_outputs: dict[str, dict[str, Any]]
    stage_models: dict[str, str]
    stage_tokens: dict[str, dict[str, int]]
    stage_cpu_s: dict[str, float]
    missing_evidence: list[str] = field(default_factory=list)
    tags: dict[str, Any] = field(default_factory=dict)

    def stage_metric(self, stage: Stage, key: str) -> float | None:
        v = self.stage_outputs.get(stage.value, {}).get(key)
        return float(v) if isinstance(v, (int, float)) else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "descriptor_id": self.descriptor_id,
            "fingerprint": self.fingerprint,
            "seed": self.seed,
            "score": self.score,
            "H": self.H.tolist(),
            "latencies_s": self.latencies.tolist(),
            "decomposition": self.decomposition,
            "stage_outputs": self.stage_outputs,
            "stage_models": self.stage_models,
            "stage_tokens": self.stage_tokens,
            "stage_cpu_s": self.stage_cpu_s,
            "missing_evidence": self.missing_evidence,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Assessment:
        return cls(
            descriptor_id=d["descriptor_id"],
            fingerprint=d["fingerprint"],
            seed=d.get("seed"),
            H=np.asarray(d["H"], float),
            latencies=np.asarray(d["latencies_s"], float),
            score=float(d["score"]),
            decomposition=dict(d["decomposition"]),
            stage_outputs=dict(d["stage_outputs"]),
            stage_models=dict(d["stage_models"]),
            stage_tokens=dict(d.get("stage_tokens", {})),
            stage_cpu_s=dict(d.get("stage_cpu_s", {})),
            missing_evidence=list(d.get("missing_evidence", [])),
            tags=dict(d.get("tags", {})),
        )


class TriLLMAssessor:
    def __init__(
        self,
        registry: LLMRegistry,
        params: AnalyticalParameters | None = None,
        space: SemanticSpace = DEFAULT_SPACE,
        reference: LatencyReference | None = None,
        concurrency: int = 4,
    ):
        self.registry = registry
        self.space = space
        self.model = AnalyticalRiskModel(params or AnalyticalParameters(), reference)
        self.concurrency = max(1, concurrency)
        self._stack: AsyncExitStack | None = None
        self._clients: dict[str, ChatClient] = {}
        self.phi1: ConfigurationInterpreter | None = None
        self.phi2: StructuralAnalyzer | None = None
        self.phi3: SemanticFusion | None = None

    async def __aenter__(self) -> TriLLMAssessor:
        self._stack = AsyncExitStack()
        roles = self.registry.roles
        for name in {roles.configuration, roles.structure, roles.fusion}:
            self._clients[name] = await self._stack.enter_async_context(self.registry.client(name))
        dec, rep = self.registry.decoding, self.registry.repair_attempts
        self.phi1 = ConfigurationInterpreter(self._clients[roles.configuration], dec[Stage.CONFIGURATION], repair_attempts=rep)
        self.phi2 = StructuralAnalyzer(self._clients[roles.structure], dec[Stage.STRUCTURE], repair_attempts=rep)
        self.phi3 = SemanticFusion(self._clients[roles.fusion], dec[Stage.FUSION], repair_attempts=rep)
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._clients.clear()

    def _representations(self, s1: StageResult, s2: StageResult, s3: StageResult) -> FloatArray:
        return self.space.assemble(
            {
                Stage.CONFIGURATION: s1.output.model_dump(),
                Stage.STRUCTURE: s2.output.model_dump(),
                Stage.FUSION: s3.output.model_dump(),
            }
        )

    async def assess(self, descriptor: FirmwareDescriptor, seed: int | None = None) -> Assessment:
        if self.phi1 is None:
            raise RuntimeError("TriLLMAssessor must be used as an async context manager")
        missing = validate_descriptor(descriptor)
        d = normalize_descriptor(descriptor)
        s1, s2 = await asyncio.gather(self.phi1(d, seed), self.phi2(d, seed))
        s3 = await self.phi3(d.descriptor_id, s1, s2, seed)
        H = self._representations(s1, s2, s3)
        L = np.array([s1.latency_s, s2.latency_s, s3.latency_s])
        dec = self.model.decompose(H, L)
        results = {Stage.CONFIGURATION: s1, Stage.STRUCTURE: s2, Stage.FUSION: s3}
        return Assessment(
            descriptor_id=d.descriptor_id,
            fingerprint=d.fingerprint(),
            seed=seed,
            H=H,
            latencies=L,
            score=float(dec.score[0]),
            decomposition=dec.to_records()[0],
            stage_outputs={s.value: r.structured_text() for s, r in results.items()},
            stage_models={s.value: r.model for s, r in results.items()},
            stage_tokens={s.value: {"prompt": r.prompt_tokens, "completion": r.completion_tokens} for s, r in results.items()},
            stage_cpu_s={s.value: r.cpu_time_s for s, r in results.items()},
            missing_evidence=missing,
            tags=dict(d.tags),
        )

    async def assess_many(
        self,
        descriptors: Iterable[FirmwareDescriptor],
        base_seed: int | None = 42,
        repeats: int = 1,
        return_exceptions: bool = True,
    ) -> list[Assessment | BaseException]:
        sem = asyncio.Semaphore(self.concurrency)
        jobs = []

        async def run(d: FirmwareDescriptor, r: int) -> Assessment:
            seed = None if base_seed is None else derive_seed(base_seed, d.descriptor_id, r)
            async with sem:
                a = await self.assess(d, seed)
                a.tags["repeat"] = r
                return a

        for d in descriptors:
            for r in range(repeats):
                jobs.append(run(d, r))
        results = await asyncio.gather(*jobs, return_exceptions=return_exceptions)
        failures = [r for r in results if isinstance(r, BaseException)]
        if failures:
            log.error("%d/%d assessments failed; first error: %r", len(failures), len(results), failures[0])
        return list(results)

    def rescore(self, assessments: Sequence[Assessment], recalibrate: bool = True) -> list[Assessment]:
        ok = [a for a in assessments if isinstance(a, Assessment)]
        if not ok:
            return []
        H = np.stack([a.H for a in ok])
        L = np.stack([a.latencies for a in ok])
        if recalibrate:
            self.model.calibrate(H, L)
        dec = self.model.decompose(H, L)
        recs = dec.to_records()
        return [replace(a, score=float(dec.score[i]), decomposition=recs[i]) for i, a in enumerate(ok)]


@dataclass
class AnalyticalAssessor:
    params: AnalyticalParameters = field(default_factory=AnalyticalParameters)
    space: SemanticSpace = DEFAULT_SPACE
    featurizer: DescriptorFeaturizer = field(default_factory=DescriptorFeaturizer)
    reference: LatencyReference | None = None

    def representations(self, ds: Sequence[FirmwareDescriptor]) -> FloatArray:
        rows = []
        for d in ds:
            v = self.featurizer.transform(normalize_descriptor(d))
            rows.append(self.space.assemble({s: v for s in Stage.ordered()}))
        return np.stack(rows)

    def score(self, ds: Sequence[FirmwareDescriptor]) -> FloatArray:
        H = self.representations(ds)
        model = AnalyticalRiskModel(self.params, self.reference)
        if self.reference is None:
            model.calibrate(H)
        return model.score(H)
