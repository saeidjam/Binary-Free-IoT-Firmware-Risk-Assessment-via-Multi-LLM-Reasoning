from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from firmrisk.benchmark.remediation import RemediationBenchmarkSpec
from firmrisk.benchmark.synthetic import GaussianDescriptorGenerator
from firmrisk.core.risk import AnalyticalParameters
from firmrisk.core.space import DEFAULT_SPACE, SemanticSpace
from firmrisk.experiments.numerical import SensitivityConfig, grid_from_mapping
from firmrisk.types import ExposureLevel
from firmrisk.utils.io import load_yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


def _resolve(path: str | Path | None, default: str) -> Path:
    p = Path(path) if path else CONFIG_DIR / default
    if not p.is_file():
        raise FileNotFoundError(f"configuration file not found: {p}")
    return p


@dataclass(frozen=True)
class AnalyticalConfig:
    params: AnalyticalParameters
    grid: tuple[SensitivityConfig, ...]
    benchmark: RemediationBenchmarkSpec
    space: SemanticSpace = DEFAULT_SPACE

    @classmethod
    def load(cls, path: str | Path | None = None) -> AnalyticalConfig:
        spec = load_yaml(_resolve(path, "analytical.yaml"))
        space = SemanticSpace.from_mapping(spec["semantic_space"]) if "semantic_space" in spec else DEFAULT_SPACE
        return cls(
            params=AnalyticalParameters.from_mapping(spec.get("parameters", {})),
            grid=grid_from_mapping(spec.get("sensitivity")),
            benchmark=RemediationBenchmarkSpec.from_mapping(spec.get("benchmark", {})),
            space=space,
        )


@dataclass(frozen=True)
class StudyConfig:
    levels: tuple[ExposureLevel, ...] = (ExposureLevel.MEDIUM, ExposureLevel.HIGH)
    n_per_level: int = 50
    seed: int = 42
    concurrency: int = 4
    repeatability_runs: int = 60
    proxy_n_per_level: int = 40
    mask_fractions: tuple[float, ...] = (0.2, 0.5)
    model_labels: Mapping[str, str] = field(default_factory=dict)
    generator: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None = None) -> StudyConfig:
        spec = load_yaml(_resolve(path, "study.yaml"))
        return cls(
            levels=tuple(ExposureLevel(v) for v in spec.get("levels", ("medium", "high"))),
            n_per_level=int(spec.get("n_per_level", 50)),
            seed=int(spec.get("seed", 42)),
            concurrency=int(spec.get("concurrency", 4)),
            repeatability_runs=int(spec.get("repeatability_runs", 60)),
            proxy_n_per_level=int(spec.get("proxy_n_per_level", 40)),
            mask_fractions=tuple(float(x) for x in spec.get("mask_fractions", (0.2, 0.5))),
            model_labels=dict(spec.get("model_labels", {})),
            generator=dict(spec.get("generator", {})),
        )

    def build_generator(self) -> GaussianDescriptorGenerator:
        g = dict(self.generator)
        kw: dict[str, Any] = {"seed": int(g.get("seed", self.seed))}
        if "architecture_probs" in g:
            kw["architecture_probs"] = dict(g["architecture_probs"])
        return GaussianDescriptorGenerator(**kw)


def load_baselines(path: str | Path | None = None) -> dict[str, Any]:
    return dict(load_yaml(_resolve(path, "baselines.yaml")))


def llm_config_path(path: str | Path | None = None) -> Path:
    return _resolve(path, "llm.yaml")
