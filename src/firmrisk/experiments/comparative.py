from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from firmrisk.baselines import BenchmarkScorer, GrepStaticInspection, SingleLLMScorer, comparative_suite
from firmrisk.baselines.tool_applicability import input_coverage
from firmrisk.benchmark.remediation import RemediationBenchmark, RemediationBenchmarkSpec
from firmrisk.core.risk import AnalyticalParameters
from firmrisk.evaluation.bootstrap import PairedBootstrap
from firmrisk.evaluation.metrics import evaluate_scores
from firmrisk.experiments.numerical import environment
from firmrisk.experiments.reporting import Report, Table
from firmrisk.utils.io import dump_jsonl
from firmrisk.utils.logging import get_logger

log = get_logger("experiments.comparative")

DEFAULT_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("Analytical minus equal-weight", "Analytical scoring model (kappa=0)", "Equal-weight fusion"),
    ("Analytical minus configuration rules", "Analytical scoring model (kappa=0)", "Configuration rules"),
    ("Analytical minus logistic regression", "Analytical scoring model (kappa=0)", "Logistic regression"),
)


def run_comparative(
    out_dir: str | Path,
    params: AnalyticalParameters,
    cfg: Mapping[str, Any] | None = None,
    spec: RemediationBenchmarkSpec | None = None,
    single_llm: SingleLLMScorer | None = None,
    manifest_root: Path | None = None,
) -> dict[str, Any]:
    cfg = dict(cfg or {})
    bench = RemediationBenchmark.generate(spec)
    report = Report(out_dir, "Comparative baseline evaluation")
    report.meta.update({"benchmark": bench.summary(), "environment": environment(), "config": cfg})

    suite: list[BenchmarkScorer] = comparative_suite(params, single_llm, manifest_root, cfg)
    scores: dict[str, Any] = {}
    rows = []
    for scorer in suite:
        try:
            s = scorer(bench)
        except (RuntimeError, KeyError, FileNotFoundError) as exc:
            log.warning("skipping %s: %s", scorer.label, exc)
            continue
        scores[scorer.label] = s
        r = evaluate_scores(scorer.label, bench, s)
        rows.append(
            {
                "Method": r.method,
                "AUROC": r.auroc,
                "AP": r.ap,
                "PRA": r.pra,
                "PRA visible": r.pra_visible,
                "PRA invisible": r.pra_invisible,
            }
        )
    report.add(Table("extended_baselines", "Comparative discrimination and paired ranking", rows))

    bs_cfg = cfg.get("bootstrap", {})
    bs = PairedBootstrap(bench, int(bs_cfg.get("resamples", 2000)), int(bs_cfg.get("seed", 2026)), float(bs_cfg.get("level", 0.95)))
    contrasts = []
    for label, a, b in DEFAULT_CONTRASTS:
        if a in scores and b in scores:
            c = bs.contrast(label, scores[a], scores[b])
            contrasts.append(
                {"Contrast": label, "Delta AUROC": c.estimate, "Lower": c.lower, "Upper": c.upper, "Excludes zero": c.excludes_zero}
            )
    report.add(Table("baseline_bootstrap", "Paired-bootstrap AUROC differences conditional on fixed predictions", contrasts))

    grep = next((s for s in suite if isinstance(s, GrepStaticInspection)), None)
    if grep is not None and grep.last_result is not None:
        op = grep.last_result.operational_summary()
        report.add(
            Table(
                "static_execution",
                "Operational measurements for generated manifests",
                [{"Metric": k, "Value": v} for k, v in op.items()],
                digits=3,
            )
        )

    cov = input_coverage(bench.to_descriptors())
    report.add(
        Table(
            "tool_coverage",
            "Input eligibility on the descriptor-only benchmark (specialized tools not executed)",
            [
                {
                    "Tool": r["tool"],
                    "Expected input": r["expected_input"],
                    "Eligible": f"{r['eligible']}/{r['total']}",
                    "Coverage (%)": r["coverage_pct"],
                }
                for r in cov
            ],
            digits=1,
        )
    )
    dump_jsonl(({"method": k, "scores": v.tolist()} for k, v in scores.items()), Path(out_dir) / "scores_by_method.jsonl")
    path = report.finalize()
    log.info("comparative report written to %s", path)
    return {"report": str(path), "rows": rows, "contrasts": contrasts}
