from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from firmrisk.benchmark.cve import CVEReferenceCollection
from firmrisk.benchmark.synthetic import GaussianDescriptorGenerator
from firmrisk.core.model_load import ModelLoadCoefficients, ModelLoadIndex, RequestObservation
from firmrisk.core.risk import AnalyticalParameters
from firmrisk.descriptor.schema import FirmwareDescriptor
from firmrisk.evaluation import statistics as st
from firmrisk.evaluation.proxy import ProxyAlignmentStudy, exposure_heuristic, shallow_linear
from firmrisk.experiments.reporting import Report, Table
from firmrisk.llm.registry import LLMRegistry, RoleAssignment
from firmrisk.pipeline import AnalyticalAssessor, Assessment, TriLLMAssessor
from firmrisk.types import ExposureLevel, Stage
from firmrisk.utils.io import dump_jsonl, load_jsonl
from firmrisk.utils.logging import get_logger

log = get_logger("experiments.llm")

DASHBOARD_METRICS = ("privilege_risk", "configuration_stability", "policy_score")
AUX_METRICS = ("anomaly_score", "entropy_score")


def _ok(items: Iterable[Any]) -> list[Assessment]:
    return [a for a in items if isinstance(a, Assessment)]


async def _run(
    registry: LLMRegistry, params: AnalyticalParameters, ds: Sequence[FirmwareDescriptor], seed: int, repeats: int, concurrency: int
) -> list[Assessment]:
    async with TriLLMAssessor(registry, params, concurrency=concurrency) as assessor:
        res = await assessor.assess_many(ds, base_seed=seed, repeats=repeats)
        return assessor.rescore(_ok(res))


def assessment_rows(assessments: Sequence[Assessment], configuration: str) -> list[dict[str, Any]]:
    rows = []
    for a in assessments:
        for stage in Stage.ordered():
            out = a.stage_outputs.get(stage.value, {})
            rows.append(
                {
                    "configuration": configuration,
                    "descriptor_id": a.descriptor_id,
                    "exposure_level": a.tags.get("exposure_level"),
                    "repeat": a.tags.get("repeat", 0),
                    "stage": stage.value,
                    "model": a.stage_models.get(stage.value),
                    "risk_score": out.get("risk_score"),
                    "latency_s": float(a.latencies[stage.index]),
                    "cpu_time_s": a.stage_cpu_s.get(stage.value, 0.0),
                    "prompt_tokens": a.stage_tokens.get(stage.value, {}).get("prompt", 0),
                    "completion_tokens": a.stage_tokens.get(stage.value, {}).get("completion", 0),
                    "analytical_score": a.score,
                    **{m: out.get(m) for m in DASHBOARD_METRICS + AUX_METRICS},
                }
            )
    return rows


@dataclass
class LLMStudy:
    registry: LLMRegistry
    params: AnalyticalParameters = field(default_factory=AnalyticalParameters)
    generator: GaussianDescriptorGenerator = field(default_factory=GaussianDescriptorGenerator)
    levels: Sequence[ExposureLevel] = (ExposureLevel.MEDIUM, ExposureLevel.HIGH)
    n_per_level: int = 50
    seed: int = 42
    concurrency: int = 4
    model_labels: Mapping[str, str] = field(default_factory=dict)

    def label(self, endpoint: str) -> str:
        return self.model_labels.get(endpoint, endpoint)

    def model_label(self, model_id: str) -> str:
        for name, ep in self.registry.endpoints.items():
            if model_id == ep.model or model_id.startswith(ep.model) or ep.model.endswith(model_id):
                return self.label(name)
        return self.model_labels.get(model_id, model_id)

    def descriptors(self) -> list[FirmwareDescriptor]:
        return self.generator.sample_levels(self.n_per_level, self.levels)

    def collect(self, out_dir: Path, include_homogeneous: bool = True) -> Path:
        ds = self.descriptors()
        rows: list[dict[str, Any]] = []
        tri = asyncio.run(_run(self.registry, self.params, ds, self.seed, 1, self.concurrency))
        dump_jsonl((a.to_dict() for a in tri), out_dir / "assessments_tri_llm.jsonl")
        rows += assessment_rows(tri, "tri-llm")
        if include_homogeneous:
            for ep in dict.fromkeys([self.registry.roles.configuration, self.registry.roles.structure, self.registry.roles.fusion]):
                reg = self.registry.with_roles(RoleAssignment.homogeneous(ep))
                homo = asyncio.run(_run(reg, self.params, ds, self.seed, 1, self.concurrency))
                dump_jsonl((a.to_dict() for a in homo), out_dir / f"assessments_homogeneous_{ep}.jsonl")
                rows += assessment_rows(homo, f"homogeneous:{ep}")
        path = out_dir / "stage_observations.jsonl"
        dump_jsonl(rows, path)
        return path

    def analyze(self, observations: Path, out_dir: Path) -> Path:
        rows = list(load_jsonl(observations))
        report = Report(out_dir, "LLM-based descriptor perturbation study")
        roles = self.registry.roles
        tri = [r for r in rows if r["configuration"] == "tri-llm"]
        own = {roles.configuration: Stage.CONFIGURATION.value, roles.structure: Stage.STRUCTURE.value, roles.fusion: Stage.FUSION.value}
        by_model: dict[str, dict[str, np.ndarray]] = {}
        for ep, stage in own.items():
            sub = [r for r in tri if r["stage"] == stage and r["risk_score"] is not None]
            by_model[self.label(ep)] = {
                lvl.value: np.array([r["risk_score"] for r in sub if r["exposure_level"] == lvl.value], float) for lvl in self.levels
            }

        lo, hi = self.levels[0].value, self.levels[-1].value
        eff = []
        for m, lv in by_model.items():
            e = st.exposure_effect(lv[lo], lv[hi])
            eff.append(
                {
                    "Model": m,
                    "mu_M": e["mu_medium"],
                    "mu_H": e["mu_high"],
                    "Delta mu": e["delta_mu"],
                    "Increase (%)": e["increase_pct"],
                    "Delta SD": e["delta_sd"],
                    "Welch t": e["welch_t"],
                    "p": e["welch_p"],
                }
            )
        report.add(Table("exposure_dashboard", "Exposure-effect summaries from medium to high descriptor perturbation", eff, digits=2))

        homo = {
            self.label(c.split(":", 1)[1]): [r for r in rows if r["configuration"] == c]
            for c in {r["configuration"] for r in rows}
            if c.startswith("homogeneous:")
        }
        source = homo or {self.label(ep): [r for r in tri if r["stage"] == own[ep]] for ep in own}

        dash, anova_rows = [], []
        for metric in DASHBOARD_METRICS:
            groups = {}
            for m, rs in source.items():
                vals = np.array([r[metric] for r in rs if r["stage"] in ("fusion", "configuration") and r.get(metric) is not None], float)
                if vals.size:
                    groups[m] = vals
            if len(groups) < 2:
                continue
            means = {m: float(v.mean()) for m, v in groups.items()}
            order = sorted(means, key=means.get)
            pos = {order[0]: "Low", order[-1]: "High"}
            for m in groups:
                dash.append({"Model": m, "Metric": metric, "Mean": means[m], "Position": pos.get(m, "Mid")})
            a = st.one_way_anova(groups)
            anova_rows.append(
                {"Metric": metric, "F": a.f, "df": f"({a.df_between}, {a.df_within})", "p": a.p, "eta2": a.eta2, "omega2": a.omega2}
            )
        report.add(Table("security_dashboard", "Security metric dashboard across LLM configurations", dash, digits=1))
        report.add(Table("anova_dashboard", "Between-group differences across security metrics (one-way ANOVA)", anova_rows, digits=3))

        primary = {m: np.concatenate(list(lv.values())) for m, lv in by_model.items()}
        dist = []
        means = {m: float(v.mean()) for m, v in primary.items()}
        rank = {m: i + 1 for i, m in enumerate(sorted(means, key=means.get))}
        for m, v in primary.items():
            d = st.describe(v)
            dist.append(
                {
                    "Model": m,
                    "Mean": d.mean,
                    "SD": d.sd,
                    "IQR": d.iqr,
                    "Range": f"{d.minimum:.0f}-{d.maximum:.0f}",
                    "Skew": d.skewness,
                    "Rank": rank[m],
                }
            )
        report.add(Table("distribution_dashboard", "Distributional summary of predicted risk scores", dist, digits=2))
        report.add(Table("assumption_dashboard", "Normality diagnostics (Shapiro-Wilk)", st.normality(primary), digits=3))
        lev = st.levene(primary)
        a = st.one_way_anova(primary)
        report.add(
            Table(
                "risk_anova_dashboard",
                "ANOVA summary for between-group variation in risk-score distributions",
                [
                    {
                        "Source": "Between models",
                        "SS": a.ss_between,
                        "df": a.df_between,
                        "F": a.f,
                        "p": a.p,
                        "eta2": a.eta2,
                        "omega2": a.omega2,
                    },
                    {"Source": "Within models", "SS": a.ss_within, "df": a.df_within},
                ],
                digits=3,
                notes=[f"Levene (median-centred): W={lev['W']:.3f}, p={lev['p']:.3f}"],
            )
        )
        report.add(Table("tukey_dashboard", "Tukey HSD pairwise comparison of risk scores", st.tukey_hsd(primary), digits=4))

        if homo:
            cl = []
            for m, rs in homo.items():
                mu = {
                    s.value: np.mean([r["risk_score"] for r in rs if r["stage"] == s.value and r["risk_score"] is not None])
                    for s in Stage.ordered()
                }
                cl.append(
                    {
                        "Model": m,
                        "mu_Conf": mu["configuration"],
                        "mu_Struct": mu["structure"],
                        "mu_Sem": mu["fusion"],
                        "Delta Conf->Sem": mu["fusion"] - mu["configuration"],
                    }
                )
            for i, r in enumerate(sorted(cl, key=lambda r: -r["Delta Conf->Sem"]), 1):
                r["Rank"] = i
            report.add(Table("crosslayer_dashboard", "Cross-layer propagation of predicted risk across reasoning stages", cl, digits=2))

        obs = [
            RequestObservation(
                model=self.model_label(str(r["model"])),
                descriptor_id=f"{r['configuration']}|{r['descriptor_id']}|{r['stage']}",
                latency_s=float(r["latency_s"]),
                cpu_time_s=float(r["cpu_time_s"]),
                prompt_tokens=int(r["prompt_tokens"]),
                completion_tokens=int(r["completion_tokens"]),
            )
            for r in rows
        ]
        load_rows = ModelLoadIndex(ModelLoadCoefficients()).compute(obs)
        if load_rows:
            ref = self.label(roles.configuration)
            summary = ModelLoadIndex.summarize(load_rows, ref)
            report.add(Table("performance_dashboard", "Comparative symbolic computational-load indicators", summary, digits=3))
            groups = {m: np.array([r["load_index"] for r in load_rows if r["model"] == m]) for m in {r["model"] for r in load_rows}}
            if len(groups) > 1:
                la = st.one_way_anova(groups)
                cpu = np.array([r["cpu_index"] for r in load_rows])
                lat = np.array([r["latency_index"] for r in load_rows])
                report.meta["load_anova"] = la.as_dict()
                report.meta["cpu_latency_correlation"] = st.correlation(cpu, lat)
        return report.finalize()


@dataclass
class RepeatabilityStudy:
    registry: LLMRegistry
    params: AnalyticalParameters = field(default_factory=AnalyticalParameters)
    runs: int = 60
    seed: int = 42
    concurrency: int = 4

    def run(self, descriptor: FirmwareDescriptor, out_dir: Path, reference_path: Path | None = None) -> Path:
        res = asyncio.run(_run(self.registry, self.params, [descriptor], self.seed, self.runs, self.concurrency))
        dump_jsonl((a.to_dict() for a in res), out_dir / "repeated_assessments.jsonl")
        scores = np.array([a.score for a in res])
        fused = np.array([a.stage_metric(Stage.FUSION, "risk_score") or np.nan for a in res]) / 100.0
        d = st.describe(scores)
        cfg = descriptor.configuration
        rows = [
            {"Evaluation Metric": "Active Services", "Value": len(cfg.active_services)},
            {
                "Evaluation Metric": "Privilege-Associated Components",
                "Value": len(cfg.privileged_components) or sum(1 for s in cfg.active_services if s.privileged),
            },
            {"Evaluation Metric": "Repeated Inference Runs", "Value": d.n},
            {"Evaluation Metric": "Mean Conceptual Risk Score", "Value": d.mean},
            {"Evaluation Metric": "Standard Deviation", "Value": d.sd},
            {"Evaluation Metric": "Standard Error", "Value": d.se},
            {"Evaluation Metric": "Approximate 95% CI", "Value": f"[{d.ci_low:.3f}, {d.ci_high:.3f}]"},
            {"Evaluation Metric": "Coefficient of Variation (%)", "Value": d.cv_pct},
            {"Evaluation Metric": "Fusion-stage score mean (native/100)", "Value": float(np.nanmean(fused))},
        ]
        report = Report(out_dir, f"Inference repeatability: {descriptor.descriptor_id}")
        report.meta.update(
            {"descriptor_id": descriptor.descriptor_id, "fingerprint": descriptor.fingerprint(), "runs": self.runs, "seed": self.seed}
        )
        report.add(Table("realworld_validation", "Real-world firmware descriptor assessment", rows, digits=4))
        return report.finalize()


@dataclass
class ProxyStudy:
    registry: LLMRegistry | None
    params: AnalyticalParameters = field(default_factory=AnalyticalParameters)
    generator: GaussianDescriptorGenerator = field(default_factory=GaussianDescriptorGenerator)
    n_per_level: int = 40
    mask_fractions: Sequence[float] = (0.2, 0.5)
    seed: int = 42
    concurrency: int = 4

    def _tri_llm(self, ds: Sequence[FirmwareDescriptor]) -> np.ndarray:
        res = asyncio.run(_run(self.registry, self.params, ds, self.seed, 1, self.concurrency))
        by_id = {a.descriptor_id: a.score for a in res}
        return np.array([by_id.get(d.descriptor_id, np.nan) for d in ds])

    def run(self, out_dir: Path) -> Path:
        ds = self.generator.sample_levels(self.n_per_level, list(ExposureLevel))
        analytical = AnalyticalAssessor(self.params)
        scorers = {
            "Exposure Heuristic": exposure_heuristic,
            "Shallow Linear Model": shallow_linear,
            "Analytical (descriptor features)": analytical.score,
        }
        primary = "Analytical (descriptor features)"
        if self.registry is not None:
            scorers["Tri-LLM System"] = self._tri_llm
            primary = "Tri-LLM System"
        rows = ProxyAlignmentStudy(mask_fractions=self.mask_fractions, seed=self.seed).run(ds, scorers, primary)
        report = Report(out_dir, "Proxy-risk alignment")
        report.add(
            Table(
                "proxy_dashboard",
                "Alignment between predicted risk scores and the proxy signal",
                [
                    {
                        "Method": r["method"],
                        "Condition": r["condition"],
                        "r": r["pearson_r"],
                        "r2": r["r2"],
                        "rho": r["spearman_rho"],
                        "p": r["pearson_p"],
                        "n": r["n"],
                    }
                    for r in rows
                ],
                digits=3,
            )
        )
        return report.finalize()


def run_cve(out_dir: Path, descriptor_dir: Path | None, params: AnalyticalParameters) -> Path:
    coll = CVEReferenceCollection()
    report = Report(out_dir, "CVE reference collection")
    report.add(Table("cve_dataset", "CVE-based reference cases from official OpenWrt security advisories", coll.table()))
    report.add(
        Table(
            "cve_characterization",
            "Characterization of the CVE reference collection",
            [{"Characteristic": k, "Value": v} for k, v in coll.characterization().items()],
        )
    )
    if descriptor_dir is not None and Path(descriptor_dir).is_dir():
        pairs = coll.match(descriptor_dir)
        if pairs:
            ds, labels, groups = coll.flatten(pairs)
            s = AnalyticalAssessor(params).score(ds)
            rows = []
            for i, p in enumerate(pairs):
                rows.append(
                    {
                        "CVE": p.reference.cve_id,
                        "Transition": "->".join(p.reference.transition),
                        "S affected": s[2 * i],
                        "S remediated": s[2 * i + 1],
                        "Delta S": s[2 * i] - s[2 * i + 1],
                    }
                )
            report.add(Table("cve_matched_scores", "Matched descriptor scores for advisory-linked release transitions", rows))
    return report.finalize()
