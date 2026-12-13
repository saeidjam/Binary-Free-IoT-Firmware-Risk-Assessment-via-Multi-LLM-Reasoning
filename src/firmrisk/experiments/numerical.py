from __future__ import annotations

import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import sklearn

from firmrisk.baselines import AnalyticalScorer, remediation_suite
from firmrisk.benchmark.remediation import RemediationBenchmark, RemediationBenchmarkSpec
from firmrisk.core.risk import AnalyticalParameters
from firmrisk.evaluation.ablation import AblationStudy
from firmrisk.evaluation.invariants import verify
from firmrisk.evaluation.metrics import evaluate_scores
from firmrisk.experiments.reporting import Report, Table
from firmrisk.utils.io import dump_jsonl
from firmrisk.utils.logging import get_logger

log = get_logger("experiments.numerical")


@dataclass(frozen=True)
class SensitivityConfig:
    label: str
    lambda3: float
    kappa: float


DEFAULT_GRID: tuple[SensitivityConfig, ...] = (
    SensitivityConfig("Reference", 0.10, 0.00),
    SensitivityConfig("No divergence", 0.00, 0.00),
    SensitivityConfig("Higher divergence", 0.25, 0.00),
    SensitivityConfig("Load 0.05", 0.10, 0.05),
    SensitivityConfig("Load 0.10", 0.10, 0.10),
    SensitivityConfig("Higher divergence + load", 0.25, 0.10),
)


def environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "platform": platform.platform(),
    }


def run_numerical(
    out_dir: str | Path,
    base: AnalyticalParameters,
    grid: Sequence[SensitivityConfig] = DEFAULT_GRID,
    spec: RemediationBenchmarkSpec | None = None,
) -> dict[str, Any]:
    bench = RemediationBenchmark.generate(spec)
    report = Report(out_dir, "Controlled numerical evaluation")
    report.meta.update({"benchmark": bench.summary(), "environment": environment(), "base_parameters": base.to_dict()})
    dump_jsonl(bench.records(), Path(out_dir) / "benchmark_descriptors.jsonl")

    rows, all_scores, bound_union = [], [], {}
    invariant_status = {}
    for cfg in grid:
        params = base.with_weights(lambda3=cfg.lambda3, kappa=cfg.kappa)
        scorer = AnalyticalScorer(params)
        dec, H = scorer.decompose(bench)
        rep = evaluate_scores(cfg.label, bench, dec.score)
        rows.append(
            {
                "Configuration": cfg.label,
                "lambda3": cfg.lambda3,
                "kappa": cfg.kappa,
                "AUROC": rep.auroc,
                "AP": rep.ap,
                "PRA": rep.pra,
                "Delta S": rep.delta_s,
            }
        )
        inv = verify(dec, H)
        invariant_status[cfg.label] = inv.checks
        for q, (lo, hi) in inv.bounds.items():
            plo, phi = bound_union.get(q, (np.inf, -np.inf))
            bound_union[q] = (min(plo, lo), max(phi, hi))
        all_scores.append({"configuration": cfg.label, "scores": dec.score.tolist(), "components": dec.to_records()})

    report.add(Table("parameter_sensitivity", "Sensitivity to divergence and symbolic-load weights", rows))
    report.add(
        Table(
            "numerical_bounds",
            "Numerical bounds observed in the controlled implementation",
            [{"Quantity": q, "Minimum": lo, "Maximum": hi} for q, (lo, hi) in bound_union.items()],
        )
    )
    report.add(
        Table(
            "invariant_checks",
            "Numerical invariant verification per configuration",
            [{"Configuration": k, **{c: v for c, v in checks.items()}} for k, checks in invariant_status.items()],
        )
    )

    rem_rows = []
    for s in remediation_suite():
        r = evaluate_scores(s.label, bench, s(bench))
        rem_rows.append({"Scoring Strategy": s.label, "AUROC": r.auroc, "AP": r.ap, "PRA": r.pra})
    report.add(Table("remediation_validation", "Risk assessment under controlled remediation scenarios", rem_rows, digits=3))

    scorer = AnalyticalScorer(base)
    dec, H = scorer.decompose(bench)
    abl = AblationStudy(scorer.model(bench)).run(H)
    report.add(
        Table(
            "component_ablation",
            "Component contribution analysis on aligned representations",
            [
                {
                    "Variant": r["variant"],
                    "Divergence change (%)": r["divergence_change_pct"],
                    "Uncertainty change (%)": r["uncertainty_change_pct"],
                    "Risk shift (%)": r["risk_shift_pct"],
                }
                for r in abl
            ],
            digits=2,
            notes=["Removed stages are replaced by the neutral representation; denominators are the full-model means."],
        )
    )
    dump_jsonl(all_scores, Path(out_dir) / "scores_by_configuration.jsonl")
    report.meta["all_invariants_passed"] = all(all(c.values()) for c in invariant_status.values())
    path = report.finalize()
    log.info("numerical report written to %s", path)
    return {"report": str(path), "sensitivity": rows, "bounds": bound_union, "remediation": rem_rows}


def grid_from_mapping(spec: Sequence[Mapping[str, Any]] | None) -> tuple[SensitivityConfig, ...]:
    if not spec:
        return DEFAULT_GRID
    return tuple(SensitivityConfig(str(g["label"]), float(g["lambda3"]), float(g["kappa"])) for g in spec)
