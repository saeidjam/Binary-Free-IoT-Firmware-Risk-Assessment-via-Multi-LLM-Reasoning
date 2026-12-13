import asyncio
import json

import httpx
import numpy as np
import pytest

from firmrisk.benchmark.synthetic import GaussianDescriptorGenerator
from firmrisk.llm.client import ChatClient, DecodingConfig, EndpointConfig, RetryPolicy
from firmrisk.llm.parsing import extract_json, parse_model
from firmrisk.llm.registry import LLMRegistry, RoleAssignment
from firmrisk.llm.schemas import FusionAssessment
from firmrisk.pipeline import TriLLMAssessor
from firmrisk.types import Stage

CONFIG_REPLY = {
    "service_exposure": 0.7,
    "privilege_concentration": 0.6,
    "authentication_weakness": 0.4,
    "policy_inconsistency": 0.3,
    "privilege_risk": 61,
    "configuration_stability": 58,
    "policy_score": 52,
    "risk_score": 47,
    "findings": [{"category": "exposure", "evidence": "dropbear on wan", "severity": "high"}],
    "summary": "",
}
STRUCT_REPLY = {
    "structural_irregularity": "0.55",
    "interaction_complexity": 0.5,
    "component_coupling": 0.4,
    "anomaly_score": 40,
    "entropy_score": 50,
    "risk_score": 39,
    "summary": "",
}
FUSION_REPLY = {
    "service_exposure": 0.72,
    "privilege_concentration": 0.58,
    "structural_irregularity": 55,
    "privilege_risk": 60,
    "configuration_stability": 61,
    "policy_score": 55,
    "risk_score": 51,
    "confidence": 0.8,
    "assessment": "",
}


def _handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    system = body["messages"][0]["content"]
    reply = CONFIG_REPLY if "You are Phi_1" in system else STRUCT_REPLY if "You are Phi_2" in system else FUSION_REPLY
    text = "```json\n" + json.dumps(reply) + "\n```"
    return httpx.Response(
        200,
        json={
            "id": "req",
            "model": body["model"],
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        },
    )


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "test-key")
    eps = {n: EndpointConfig(name=n, model=f"mock/{n}", base_url="https://mock.local/v1", api_key_env="TEST_KEY") for n in ("a", "b", "c")}
    reg = LLMRegistry(eps, RoleAssignment("a", "b", "c"), {s: DecodingConfig() for s in Stage.ordered()}, RetryPolicy(max_attempts=2))
    transport = httpx.MockTransport(_handler)
    reg.client = lambda name: ChatClient(eps[name], reg.retry, transport=transport)
    return reg


def test_parsing_robustness():
    assert extract_json('noise {"a": 1,} tail') == {"a": 1}
    m = parse_model(json.dumps(FUSION_REPLY), FusionAssessment)
    assert m.structural_irregularity == pytest.approx(0.55)


def test_tri_llm_pipeline(registry):
    ds = GaussianDescriptorGenerator(seed=7).sample(4, "high")

    async def go():
        async with TriLLMAssessor(registry) as a:
            res = await a.assess_many(ds, base_seed=1, repeats=2)
            return a.rescore(res)

    out = asyncio.run(go())
    assert len(out) == 8
    H = out[0].H
    assert H.tolist() == [[0.7, 0.6, 0.5], [0.5, 0.5, 0.55], [0.72, 0.58, 0.55]]
    assert all(0 < a.score < 1 for a in out)
    assert {a.stage_models["fusion"] for a in out} == {"mock/c"}
    assert np.isfinite([a.decomposition["divergence"] for a in out]).all()
