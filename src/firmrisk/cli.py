from __future__ import annotations

import asyncio
import json
from pathlib import Path

import typer

from firmrisk.baselines import SingleLLMScorer
from firmrisk.benchmark.remediation import RemediationBenchmark
from firmrisk.config import AnalyticalConfig, StudyConfig, llm_config_path, load_baselines
from firmrisk.core.load import LatencyReference
from firmrisk.descriptor.io import read_descriptor, write_descriptor
from firmrisk.descriptor.openwrt import OpenWrtDescriptorBuilder
from firmrisk.experiments.comparative import run_comparative
from firmrisk.experiments.llm_study import LLMStudy, ProxyStudy, RepeatabilityStudy, run_cve
from firmrisk.experiments.numerical import run_numerical
from firmrisk.llm.client import LLMConfigurationError
from firmrisk.llm.registry import LLMRegistry
from firmrisk.pipeline import AnalyticalAssessor, TriLLMAssessor
from firmrisk.utils.io import dump_json, ensure_dir, load_json
from firmrisk.utils.logging import get_logger

app = typer.Typer(add_completion=False, no_args_is_help=True, pretty_exceptions_show_locals=False)
log = get_logger("cli")

AnalyticalOpt = typer.Option(None, "--analytical-config", "-a", exists=True, dir_okay=False)
LLMOpt = typer.Option(None, "--llm-config", "-l", exists=True, dir_okay=False)
StudyOpt = typer.Option(None, "--study-config", "-s", exists=True, dir_okay=False)
OutOpt = typer.Option(Path("outputs"), "--out", "-o", file_okay=False)


def _registry(path: Path | None) -> LLMRegistry:
    reg = LLMRegistry.from_yaml(llm_config_path(path))
    try:
        for name in {reg.roles.configuration, reg.roles.structure, reg.roles.fusion}:
            reg.endpoints[name].validate()
    except LLMConfigurationError as exc:
        typer.secho(f"LLM endpoints are not configured: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    return reg


@app.command(help="Controlled numerical evaluation: parameter sensitivity, numerical bounds, remediation scoring, component ablation.")
def numerical(analytical_config: Path | None = AnalyticalOpt, out: Path = OutOpt) -> None:
    cfg = AnalyticalConfig.load(analytical_config)
    res = run_numerical(out / "numerical", cfg.params, cfg.grid, cfg.benchmark)
    typer.echo(res["report"])


@app.command(help="Twelve-configuration comparative baseline evaluation with paired bootstrap, static inspection and tool applicability.")
def comparative(
    analytical_config: Path | None = AnalyticalOpt,
    baselines_config: Path | None = typer.Option(None, "--baselines-config", "-b", exists=True, dir_okay=False),
    llm_config: Path | None = LLMOpt,
    single_llm_scores: Path | None = typer.Option(None, "--single-llm-scores", exists=True, dir_okay=False),
    single_llm_api: bool = typer.Option(False, "--single-llm-api"),
    manifests: Path | None = typer.Option(None, "--manifest-root", file_okay=False),
    out: Path = OutOpt,
) -> None:
    cfg = AnalyticalConfig.load(analytical_config)
    bcfg = load_baselines(baselines_config)
    params = cfg.params.with_weights(**bcfg.get("analytical", {"lambda3": 0.10, "kappa": 0.0}))
    single = None
    if single_llm_scores is not None:
        single = SingleLLMScorer(scores_file=single_llm_scores)
    elif single_llm_api:
        reg = _registry(llm_config)
        if not reg.single_llm:
            raise typer.BadParameter("llm config has no 'single_llm' endpoint")

        async def _score() -> Path:
            async with reg.client(reg.single_llm) as client:
                bench = RemediationBenchmark.generate(cfg.benchmark)
                return await SingleLLMScorer(client=client).acollect(bench, out / "comparative" / "single_llm_scores.csv")

        single = SingleLLMScorer(scores_file=asyncio.run(_score()))
    if single is not None:
        single.display_name = bcfg.get("single_llm_label", single.display_name)
    res = run_comparative(out / "comparative", params, bcfg, cfg.benchmark, single, manifests)
    typer.echo(res["report"])


@app.command("export-profiles", help="Export the de-duplicated, rounded and shuffled benchmark profiles used for single-LLM scoring.")
def export_profiles(
    analytical_config: Path | None = AnalyticalOpt,
    path: Path = typer.Option(Path("data/llm_scores/profiles.csv"), "--path"),
) -> None:
    cfg = AnalyticalConfig.load(analytical_config)
    typer.echo(SingleLLMScorer().export_profiles(RemediationBenchmark.generate(cfg.benchmark), path))


@app.command("acquire-openwrt", help="Build a non-executable firmware descriptor from an OpenWrt configuration tree.")
def acquire_openwrt(
    rootfs: Path = typer.Argument(..., exists=True, file_okay=False),
    structural_report: Path | None = typer.Option(None, "--structural-report", exists=True, dir_okay=False),
    descriptor_id: str | None = typer.Option(None, "--id"),
    output: Path = typer.Option(..., "--output", "-o", dir_okay=False),
) -> None:
    d = OpenWrtDescriptorBuilder(rootfs, structural_report, descriptor_id).build()
    write_descriptor(d, output)
    typer.echo(json.dumps({"descriptor_id": d.descriptor_id, **{k: d.tags[k] for k in ("active_services", "privileged_components")}}))


@app.command(help="Deterministic analytical score of a descriptor (no LLM calls).")
def score(descriptor: Path = typer.Argument(..., exists=True, dir_okay=False), analytical_config: Path | None = AnalyticalOpt) -> None:
    cfg = AnalyticalConfig.load(analytical_config)
    d = read_descriptor(descriptor)
    assessor = AnalyticalAssessor(cfg.params, cfg.space, reference=LatencyReference.identity())
    H = assessor.representations([d])
    typer.echo(json.dumps({"descriptor_id": d.descriptor_id, "score": float(assessor.score([d])[0]), "H": H[0].tolist()}, indent=2))


@app.command(help="Tri-LLM assessment of a descriptor (Algorithm 1).")
def assess(
    descriptor: Path = typer.Argument(..., exists=True, dir_okay=False),
    analytical_config: Path | None = AnalyticalOpt,
    llm_config: Path | None = LLMOpt,
    reference: Path | None = typer.Option(None, "--latency-reference", exists=True, dir_okay=False),
    seed: int | None = typer.Option(42, "--seed"),
    output: Path | None = typer.Option(None, "--output", "-o", dir_okay=False),
) -> None:
    cfg = AnalyticalConfig.load(analytical_config)
    reg = _registry(llm_config)
    ref = LatencyReference.from_dict(load_json(reference)) if reference else None
    d = read_descriptor(descriptor)

    async def _go():
        async with TriLLMAssessor(reg, cfg.params, cfg.space, ref) as a:
            return await a.assess(d, seed)

    result = asyncio.run(_go()).to_dict()
    if output:
        dump_json(result, output)
    typer.echo(json.dumps({k: result[k] for k in ("descriptor_id", "score", "decomposition")}, indent=2))


@app.command(help="Fixed-input inference repeatability across repeated tri-LLM runs.")
def repeatability(
    descriptor: Path = typer.Argument(..., exists=True, dir_okay=False),
    runs: int | None = typer.Option(None, "--runs"),
    analytical_config: Path | None = AnalyticalOpt,
    llm_config: Path | None = LLMOpt,
    study_config: Path | None = StudyOpt,
    out: Path = OutOpt,
) -> None:
    cfg, sc = AnalyticalConfig.load(analytical_config), StudyConfig.load(study_config)
    study = RepeatabilityStudy(_registry(llm_config), cfg.params, runs or sc.repeatability_runs, sc.seed, sc.concurrency)
    typer.echo(study.run(read_descriptor(descriptor), ensure_dir(out / "repeatability")))


@app.command(help="Descriptor perturbation study across exposure levels and model-role configurations.")
def perturbation(
    analytical_config: Path | None = AnalyticalOpt,
    llm_config: Path | None = LLMOpt,
    study_config: Path | None = StudyOpt,
    homogeneous: bool = typer.Option(True, "--homogeneous/--no-homogeneous"),
    observations: Path | None = typer.Option(None, "--observations", exists=True, dir_okay=False),
    out: Path = OutOpt,
) -> None:
    cfg, sc = AnalyticalConfig.load(analytical_config), StudyConfig.load(study_config)
    reg = LLMRegistry.from_yaml(llm_config_path(llm_config)) if observations else _registry(llm_config)
    study = LLMStudy(reg, cfg.params, sc.build_generator(), sc.levels, sc.n_per_level, sc.seed, sc.concurrency, sc.model_labels)
    d = ensure_dir(out / "perturbation")
    obs = observations or study.collect(d, homogeneous)
    typer.echo(study.analyze(obs, d))


@app.command(help="Proxy-risk alignment and robustness under metadata, configuration and structural masking.")
def proxy(
    offline: bool = typer.Option(False, "--offline"),
    analytical_config: Path | None = AnalyticalOpt,
    llm_config: Path | None = LLMOpt,
    study_config: Path | None = StudyOpt,
    out: Path = OutOpt,
) -> None:
    cfg, sc = AnalyticalConfig.load(analytical_config), StudyConfig.load(study_config)
    reg = None if offline else _registry(llm_config)
    study = ProxyStudy(reg, cfg.params, sc.build_generator(), sc.proxy_n_per_level, sc.mask_fractions, sc.seed, sc.concurrency)
    typer.echo(study.run(ensure_dir(out / "proxy")))


@app.command(help="OpenWrt CVE reference collection and optional matched descriptor scoring.")
def cve(
    descriptors: Path = typer.Option(Path("data/cve"), "--descriptors", file_okay=False),
    analytical_config: Path | None = AnalyticalOpt,
    out: Path = OutOpt,
) -> None:
    cfg = AnalyticalConfig.load(analytical_config)
    typer.echo(run_cve(ensure_dir(out / "cve"), descriptors, cfg.params))


@app.command("check-llm", help="Validate LLM endpoint configuration without issuing requests.")
def check_llm(llm_config: Path | None = LLMOpt) -> None:
    reg = LLMRegistry.from_yaml(llm_config_path(llm_config))
    ok = True
    for name, ep in reg.endpoints.items():
        try:
            ep.validate()
            status = "ready"
        except LLMConfigurationError as exc:
            ok, status = False, f"missing ({exc})"
        typer.echo(f"{name:<12} {ep.model:<40} {status}")
    typer.echo(f"roles: configuration={reg.roles.configuration} structure={reg.roles.structure} fusion={reg.roles.fusion}")
    raise typer.Exit(0 if ok else 1)


@app.command(help="Run every experiment that does not require LLM API access.")
def reproduce(analytical_config: Path | None = AnalyticalOpt, out: Path = OutOpt) -> None:
    cfg = AnalyticalConfig.load(analytical_config)
    a = run_numerical(out / "numerical", cfg.params, cfg.grid, cfg.benchmark)
    params = cfg.params.with_weights(lambda3=0.10, kappa=0.0)
    b = run_comparative(out / "comparative", params, load_baselines(None), cfg.benchmark)
    c = run_cve(ensure_dir(out / "cve"), Path("data/cve"), cfg.params)
    typer.echo("\n".join([a["report"], b["report"], str(c)]))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
