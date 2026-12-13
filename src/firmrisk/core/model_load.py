from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from firmrisk.types import FloatArray


@dataclass(frozen=True)
class ModelLoadCoefficients:
    tau: Mapping[str, float] = field(default_factory=dict)
    zeta: Mapping[str, float] = field(default_factory=dict)
    xi: Mapping[str, float] = field(default_factory=dict)
    alpha_e: float = 0.4
    beta_e: float = 0.3
    gamma_e: float = 0.3
    default_tau: float = 1.0
    default_zeta: float = 1.0
    default_xi: float = 1.0

    def get(self, table: str, model: str) -> float:
        return float(getattr(self, table).get(model, getattr(self, f"default_{table}")))

    @classmethod
    def from_mapping(cls, spec: Mapping) -> ModelLoadCoefficients:
        return cls(**{k: v for k, v in spec.items() if k in cls.__dataclass_fields__})


@dataclass(frozen=True)
class RequestObservation:
    model: str
    descriptor_id: str
    latency_s: float
    cpu_time_s: float
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class ModelLoadIndex:
    coefficients: ModelLoadCoefficients = field(default_factory=ModelLoadCoefficients)

    @staticmethod
    def _minmax(x: FloatArray) -> FloatArray:
        lo, hi = np.nanmin(x), np.nanmax(x)
        if not np.isfinite(hi - lo) or hi - lo <= 0:
            return np.zeros_like(x)
        return (x - lo) / (hi - lo)

    def compute(self, observations: Sequence[RequestObservation]) -> list[dict[str, float | str]]:
        if not observations:
            return []
        tokens = np.array([o.total_tokens for o in observations], float)
        cpu = np.array([o.cpu_time_s for o in observations], float)
        throughput = np.array([o.completion_tokens / o.latency_s if o.latency_s > 0 else np.nan for o in observations], float)
        complexity = self._minmax(np.log1p(tokens))
        u_cpu = self._minmax(cpu)
        u_gpu = self._minmax(np.nan_to_num(throughput, nan=np.nanmean(throughput)))
        k = self.coefficients
        out = []
        for i, o in enumerate(observations):
            ell = k.get("tau", o.model) * complexity[i]
            c = k.get("zeta", o.model) * u_cpu[i]
            g = k.get("xi", o.model) * u_gpu[i]
            out.append(
                {
                    "model": o.model,
                    "descriptor_id": o.descriptor_id,
                    "latency_index": ell,
                    "cpu_index": c,
                    "gpu_index": g,
                    "load_index": k.alpha_e * ell + k.beta_e * c + k.gamma_e * g,
                    "latency_s": o.latency_s,
                }
            )
        return out

    @staticmethod
    def summarize(rows: Iterable[Mapping[str, float | str]], reference_model: str) -> list[dict[str, float | str]]:
        rows = list(rows)
        models = sorted({str(r["model"]) for r in rows})
        stats = {}
        for m in models:
            sub = [r for r in rows if r["model"] == m]
            entry = {"model": m}
            for key in ("cpu_index", "gpu_index", "latency_index", "load_index", "latency_s"):
                v = np.array([float(r[key]) for r in sub])
                entry[f"{key}_mean"] = float(v.mean())
                entry[f"{key}_sd"] = float(v.std(ddof=1)) if v.size > 1 else 0.0
            stats[m] = entry
        ref = stats.get(reference_model)
        for e in stats.values():
            e["relative_load_pct"] = (
                100.0 * (e["load_index_mean"] - ref["load_index_mean"]) / ref["load_index_mean"]
                if ref and ref["load_index_mean"]
                else float("nan")
            )
        ranked = sorted(stats.values(), key=lambda e: e["load_index_mean"])
        for rank, e in enumerate(ranked, 1):
            e["load_rank"] = rank
        return ranked
