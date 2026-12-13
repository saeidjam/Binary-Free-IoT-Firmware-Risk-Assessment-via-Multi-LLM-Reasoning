from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from firmrisk.baselines.aggregation import (
    AnalyticalScorer,
    InteractionAwareFusion,
    LinearAggregation,
    StagedAggregation,
    configuration_only,
    configuration_weighted,
    equal_weight,
    single_attribute,
    structure_weighted,
)
from firmrisk.baselines.base import BenchmarkScorer
from firmrisk.baselines.rules import ThresholdRuleScorer, configuration_rules, extended_rules
from firmrisk.baselines.single_llm import SingleLLMScorer
from firmrisk.baselines.static_inspection import GrepStaticInspection
from firmrisk.baselines.supervised import GroupedCrossValidatedScorer, build_supervised
from firmrisk.core.risk import AnalyticalParameters
from firmrisk.core.space import PRIVILEGE_CONCENTRATION, SERVICE_EXPOSURE, STRUCTURAL_IRREGULARITY


def comparative_suite(
    params: AnalyticalParameters | None = None,
    single_llm: SingleLLMScorer | None = None,
    manifest_root: Path | None = None,
    cfg: Mapping | None = None,
) -> list[BenchmarkScorer]:
    cfg = dict(cfg or {})
    thr = float(cfg.get("rule_threshold", 0.5))
    folds = int(cfg.get("cv_folds", 5))
    seed = int(cfg.get("seed", 42))
    ml = cfg.get("supervised", {})
    suite: list[BenchmarkScorer] = [
        configuration_rules(thr),
        extended_rules(thr),
        build_supervised("logistic_regression", ml.get("logistic_regression"), folds, seed),
        build_supervised("random_forest", ml.get("random_forest"), folds, seed),
        build_supervised("gradient_boosting", ml.get("gradient_boosting"), folds, seed),
        equal_weight(),
    ]
    if single_llm is not None:
        suite.append(single_llm)
    analytical = AnalyticalScorer(params or AnalyticalParameters(kappa=0.0, lambda3=0.10))
    analytical.display_name = "Analytical scoring model (kappa=0)"
    suite += [
        analytical,
        configuration_weighted(tuple(cfg.get("configuration_weighting", (0.4, 0.4, 0.2)))),
        structure_weighted(tuple(cfg.get("structural_weighting", (0.25, 0.25, 0.5)))),
        StagedAggregation(*cfg.get("staged_weighting", (0.6, 0.4))),
        GrepStaticInspection(manifest_root=manifest_root, grep=cfg.get("grep", "grep")),
    ]
    return suite


def remediation_suite() -> list[BenchmarkScorer]:
    return [
        single_attribute(SERVICE_EXPOSURE, "Exposure-only"),
        configuration_only(),
        single_attribute(STRUCTURAL_IRREGULARITY, "Structure-only"),
        equal_weight(),
        InteractionAwareFusion(),
    ]


__all__ = [
    "BenchmarkScorer",
    "AnalyticalScorer",
    "LinearAggregation",
    "StagedAggregation",
    "InteractionAwareFusion",
    "ThresholdRuleScorer",
    "GroupedCrossValidatedScorer",
    "SingleLLMScorer",
    "GrepStaticInspection",
    "comparative_suite",
    "remediation_suite",
    "configuration_rules",
    "extended_rules",
    "equal_weight",
    "configuration_weighted",
    "structure_weighted",
    "build_supervised",
    "PRIVILEGE_CONCENTRATION",
]
