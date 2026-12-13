from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

from firmrisk.descriptor.schema import FirmwareDescriptor
from firmrisk.llm.client import ChatClient, Completion, DecodingConfig
from firmrisk.llm.parsing import StructuredOutputError, parse_model
from firmrisk.llm.prompts import PROMPTS, PromptTemplate
from firmrisk.llm.schemas import ConfigurationAssessment, FusionAssessment, StructuralAssessment
from firmrisk.types import DescriptorCategory, Stage
from firmrisk.utils.logging import get_logger

log = get_logger("llm.stages")

OutT = TypeVar("OutT", bound=BaseModel)


@dataclass(frozen=True)
class StageResult(Generic[OutT]):
    stage: Stage
    output: OutT
    completions: tuple[Completion, ...]

    @property
    def latency_s(self) -> float:
        return sum(c.latency_s for c in self.completions)

    @property
    def cpu_time_s(self) -> float:
        return sum(c.cpu_time_s for c in self.completions)

    @property
    def prompt_tokens(self) -> int:
        return sum(c.usage.prompt_tokens for c in self.completions)

    @property
    def completion_tokens(self) -> int:
        return sum(c.usage.completion_tokens for c in self.completions)

    @property
    def model(self) -> str:
        return self.completions[-1].model

    def structured_text(self) -> dict[str, Any]:
        return self.output.model_dump(mode="json")


@dataclass
class ReasoningStage(Generic[OutT]):
    stage: Stage
    client: ChatClient
    output_model: type[OutT]
    decoding: DecodingConfig = field(default_factory=DecodingConfig)
    template: PromptTemplate | None = None
    repair_attempts: int = 2

    def __post_init__(self) -> None:
        self.template = self.template or PROMPTS[self.stage]

    async def invoke(self, descriptor_id: str, evidence: Any, context: Any, seed: int | None) -> StageResult[OutT]:
        messages = self.template.render(descriptor_id, evidence, context)
        decoding = self.decoding.with_seed(seed)
        completions: list[Completion] = []
        for attempt in range(self.repair_attempts + 1):
            comp = await self.client.complete(messages, decoding)
            completions.append(comp)
            try:
                return StageResult(self.stage, parse_model(comp.text, self.output_model), tuple(completions))
            except StructuredOutputError as exc:
                log.warning(
                    "%s/%s: invalid structured output (attempt %d): %s", self.stage.value, descriptor_id, attempt + 1, str(exc)[:200]
                )
                messages = PromptTemplate.repair(messages, comp.text, str(exc))
        raise StructuredOutputError(f"{self.stage.value}: structured output invalid after repairs", completions[-1].text)


class ConfigurationInterpreter(ReasoningStage[ConfigurationAssessment]):
    def __init__(self, client: ChatClient, decoding: DecodingConfig | None = None, include_metadata: bool = True, **kw: Any):
        super().__init__(Stage.CONFIGURATION, client, ConfigurationAssessment, decoding or DecodingConfig(), **kw)
        self.include_metadata = include_metadata

    async def __call__(self, d: FirmwareDescriptor, seed: int | None = None) -> StageResult[ConfigurationAssessment]:
        context = {"metadata": d.view(DescriptorCategory.METADATA)} if self.include_metadata else {}
        context["missing_evidence"] = d.missing_evidence()
        return await self.invoke(d.descriptor_id, d.view(DescriptorCategory.CONFIGURATION), context, seed)


class StructuralAnalyzer(ReasoningStage[StructuralAssessment]):
    def __init__(self, client: ChatClient, decoding: DecodingConfig | None = None, include_metadata: bool = True, **kw: Any):
        super().__init__(Stage.STRUCTURE, client, StructuralAssessment, decoding or DecodingConfig(), **kw)
        self.include_metadata = include_metadata

    async def __call__(self, d: FirmwareDescriptor, seed: int | None = None) -> StageResult[StructuralAssessment]:
        context = {"metadata": d.view(DescriptorCategory.METADATA)} if self.include_metadata else {}
        context["missing_evidence"] = d.missing_evidence()
        return await self.invoke(d.descriptor_id, d.view(DescriptorCategory.STRUCTURE), context, seed)


class SemanticFusion(ReasoningStage[FusionAssessment]):
    def __init__(self, client: ChatClient, decoding: DecodingConfig | None = None, **kw: Any):
        super().__init__(Stage.FUSION, client, FusionAssessment, decoding or DecodingConfig(), **kw)

    async def __call__(
        self,
        descriptor_id: str,
        s1: StageResult[ConfigurationAssessment],
        s2: StageResult[StructuralAssessment],
        seed: int | None = None,
    ) -> StageResult[FusionAssessment]:
        evidence: Mapping[str, Any] = {"s1_configuration": s1.structured_text(), "s2_structure": s2.structured_text()}
        return await self.invoke(descriptor_id, evidence, {"protocol": "structured-text exchange"}, seed)
