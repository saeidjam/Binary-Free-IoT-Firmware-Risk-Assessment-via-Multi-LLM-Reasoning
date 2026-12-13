from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from string import Template
from typing import Any

from firmrisk.types import Stage

_COMMON_RULES = """\
Operate strictly on the supplied non-executable descriptor evidence. Do not assume access to firmware binaries,
disassembly, emulation or runtime traces. Treat absent fields as missing evidence, list them in `missing_evidence`,
and never fabricate components, versions or CVE identifiers. Scores express relative security exposure for triage,
not calibrated vulnerability probabilities. Respond with a single JSON object that matches the schema exactly,
with no prose outside the JSON."""

CONFIGURATION_SYSTEM = f"""\
You are Phi_1, the configuration interpreter of a binary-free IoT firmware risk assessment pipeline.
Analyse configuration semantics: service inventory and activation, network reachability per firewall zone,
privilege assignments (uid 0 daemons, Linux capabilities, sandboxing), authentication posture and credential state,
and inconsistencies between declared policies and service exposure.
{_COMMON_RULES}"""

STRUCTURE_SYSTEM = f"""\
You are Phi_2, the structural abstraction analyser of a binary-free IoT firmware risk assessment pipeline.
Analyse non-executable structural abstractions: component organisation, dependency depth, branching density,
loop concentration, call-shape statistics and opcode-shape histograms supplied by upstream inspection.
Characterise interaction complexity and structural irregularity without reconstructing control flow.
{_COMMON_RULES}"""

FUSION_SYSTEM = f"""\
You are Phi_3, the semantic fusion engine of a binary-free IoT firmware risk assessment pipeline.
You receive only the structured outputs of the configuration interpreter (Phi_1) and the structural analyser (Phi_2).
Reconcile both perspectives into one assessment on the aligned coordinates service_exposure,
privilege_concentration and structural_irregularity. Make cross-layer conflicts explicit, weigh evidence by its
availability, and prioritise findings for follow-up vulnerability analysis.
{_COMMON_RULES}"""

SINGLE_SYSTEM = f"""\
You are an IoT firmware security analyst scoring descriptor profiles under restricted firmware visibility.
Each profile lists service_exposure, privilege_concentration and structural_irregularity in [0, 1].
Return one relative risk value in [0, 1] per profile id. Profiles are independent; do not infer pairings.
{_COMMON_RULES}"""

CONFIGURATION_SCHEMA = {
    "service_exposure": "float in [0,1]",
    "privilege_concentration": "float in [0,1]",
    "authentication_weakness": "float in [0,1]",
    "policy_inconsistency": "float in [0,1]",
    "privilege_risk": "float in [0,100]",
    "configuration_stability": "float in [0,100]",
    "policy_score": "float in [0,100]",
    "risk_score": "float in [0,100]",
    "findings": [{"category": "str", "evidence": "str", "severity": "low|medium|high|critical", "component": "str|null"}],
    "missing_evidence": ["str"],
    "summary": "str (<= 80 words)",
}

STRUCTURE_SCHEMA = {
    "structural_irregularity": "float in [0,1]",
    "interaction_complexity": "float in [0,1]",
    "component_coupling": "float in [0,1]",
    "anomaly_score": "float in [0,100]",
    "entropy_score": "float in [0,100]",
    "risk_score": "float in [0,100]",
    "findings": [{"category": "str", "evidence": "str", "severity": "low|medium|high|critical", "component": "str|null"}],
    "missing_evidence": ["str"],
    "summary": "str (<= 80 words)",
}

FUSION_SCHEMA = {
    "service_exposure": "float in [0,1]",
    "privilege_concentration": "float in [0,1]",
    "structural_irregularity": "float in [0,1]",
    "privilege_risk": "float in [0,100]",
    "configuration_stability": "float in [0,100]",
    "policy_score": "float in [0,100]",
    "risk_score": "float in [0,100]",
    "confidence": "float in [0,1]",
    "conflicts": [{"description": "str", "configuration_view": "str", "structural_view": "str", "resolution": "str"}],
    "prioritized_findings": [{"category": "str", "evidence": "str", "severity": "low|medium|high|critical", "component": "str|null"}],
    "assessment": "str (<= 120 words)",
}

SINGLE_SCHEMA = {"scores": [{"id": "str", "risk": "float in [0,1]"}]}

_USER = Template("""\
TASK: $task
DESCRIPTOR_ID: $descriptor_id
CONTEXT:
$context
EVIDENCE:
$evidence
OUTPUT_SCHEMA:
$schema
""")

_REPAIR = Template("""\
Your previous reply could not be validated against OUTPUT_SCHEMA.
VALIDATION_ERROR: $error
Return only the corrected JSON object.""")


def _dump(obj: Any, limit: int = 24000) -> str:
    s = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    if len(s) > limit:
        s = s[:limit] + "...<truncated>"
    return s


@dataclass(frozen=True)
class PromptTemplate:
    stage: Stage | None
    system: str
    task: str
    schema: Mapping[str, Any]

    def render(self, descriptor_id: str, evidence: Any, context: Any = None) -> list[dict[str, str]]:
        user = _USER.substitute(
            task=self.task,
            descriptor_id=descriptor_id,
            context=_dump(context or {}),
            evidence=_dump(evidence),
            schema=json.dumps(self.schema, indent=1),
        )
        return [{"role": "system", "content": self.system}, {"role": "user", "content": user}]

    @staticmethod
    def repair(messages: list[dict[str, str]], reply: str, error: str) -> list[dict[str, str]]:
        return [
            *messages,
            {"role": "assistant", "content": reply[:6000]},
            {"role": "user", "content": _REPAIR.substitute(error=error[:1500])},
        ]


PROMPTS: Mapping[Stage, PromptTemplate] = {
    Stage.CONFIGURATION: PromptTemplate(
        Stage.CONFIGURATION,
        CONFIGURATION_SYSTEM,
        "Interpret configuration semantics c and score configuration-driven security exposure.",
        CONFIGURATION_SCHEMA,
    ),
    Stage.STRUCTURE: PromptTemplate(
        Stage.STRUCTURE,
        STRUCTURE_SYSTEM,
        "Interpret structural abstractions o and score structural irregularity and interaction complexity.",
        STRUCTURE_SCHEMA,
    ),
    Stage.FUSION: PromptTemplate(
        Stage.FUSION,
        FUSION_SYSTEM,
        "Fuse s1 (configuration) and s2 (structure) into a unified, conflict-aware assessment.",
        FUSION_SCHEMA,
    ),
}

SINGLE_PROMPT = PromptTemplate(None, SINGLE_SYSTEM, "Score every profile.", SINGLE_SCHEMA)
