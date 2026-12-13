import numpy as np
import pytest

from firmrisk.baselines import (
    AnalyticalScorer,
    build_supervised,
    comparative_suite,
    configuration_rules,
    equal_weight,
    remediation_suite,
)
from firmrisk.benchmark import RemediationBenchmark
from firmrisk.core.risk import AnalyticalParameters
from firmrisk.evaluation.bootstrap import PairedBootstrap
from firmrisk.evaluation.invariants import verify
from firmrisk.evaluation.metrics import evaluate_scores
from firmrisk.experiments.numerical import DEFAULT_GRID


@pytest.fixture(scope="module")
def bench():
    return RemediationBenchmark.generate()


def test_benchmark_design(bench):
    s = bench.summary()
    assert (s["descriptors"], s["pairs"], s["visible_pairs"], s["invisible_pairs"]) == (120, 60, 40, 20)
    assert s["identical_invisible"]


@pytest.mark.parametrize(
    "cfg,expected",
    list(
        zip(
            DEFAULT_GRID,
            [
                (0.7517, 0.7462, 0.8333, 0.0127),
                (0.7522, 0.7463, 0.8333, 0.0126),
                (0.7533, 0.7480, 0.8333, 0.0128),
                (0.7519, 0.7472, 0.8333, 0.0337),
                (0.7519, 0.7470, 0.8333, 0.0541),
                (0.7517, 0.7469, 0.8333, 0.0542),
            ],
            strict=True,
        )
    ),
)
def test_parameter_sensitivity(bench, cfg, expected):
    p = AnalyticalParameters().with_weights(lambda3=cfg.lambda3, kappa=cfg.kappa)
    r = evaluate_scores(cfg.label, bench, AnalyticalScorer(p)(bench))
    assert np.round([r.auroc, r.ap, r.pra, r.delta_s], 4).tolist() == list(expected)


def test_numerical_bounds(bench):
    dec, H = AnalyticalScorer(AnalyticalParameters()).decompose(bench)
    rep = verify(dec, H)
    assert rep.passed
    assert np.round(rep.bounds["KL disagreement"], 4).tolist() == [0.0009, 0.0406]
    assert np.round(rep.bounds["Geometric disagreement"], 4).tolist() == [0.0078, 0.5095]
    assert np.round(rep.bounds["Entropy"], 4).tolist() == [1.0662, 1.0983]
    assert np.round(rep.bounds["Symbolic load"], 4).tolist() == [-3.8551, 6.3251]


def test_remediation_suite(bench):
    expected = {
        "Exposure-only": (0.690, 0.716),
        "Configuration-only": (0.734, 0.759),
        "Structure-only": (0.660, 0.653),
        "Equal-weight fusion": (0.754, 0.751),
        "Interaction-aware fusion": (0.746, 0.734),
    }
    for s in remediation_suite():
        r = evaluate_scores(s.label, bench, s(bench))
        assert (round(r.auroc, 3), round(r.ap, 3)) == expected[s.label]
        assert round(r.pra, 3) == 0.833


def test_deterministic_baselines(bench):
    expected = {
        "Configuration rules": (0.6517, 0.5976, 0.6667),
        "Extended rules": (0.7017, 0.6466, 0.7333),
        "Logistic regression": (0.7447, 0.7387, 0.8333),
        "Equal-weight fusion": (0.7544, 0.7507, 0.8333),
        "Analytical scoring model (kappa=0)": (0.7517, 0.7462, 0.8333),
        "Single-stage configuration weights": (0.7575, 0.7659, 0.8333),
        "Single-stage structural weights": (0.7417, 0.7287, 0.8333),
        "Staged weighted aggregation": (0.7519, 0.7467, 0.8333),
        "GNU grep static inspection": (0.7525, 0.7395, 0.8333),
    }
    for s in comparative_suite():
        if s.label not in expected:
            continue
        r = evaluate_scores(s.label, bench, s(bench))
        assert np.round([r.auroc, r.ap, r.pra], 4).tolist() == list(expected[s.label]), s.label


def test_paired_bootstrap(bench):
    an = AnalyticalScorer()(bench)
    bs = PairedBootstrap(bench, 2000, 2026)
    eq = bs.contrast("eq", an, equal_weight()(bench))
    cr = bs.contrast("cr", an, configuration_rules()(bench))
    lr = bs.contrast("lr", an, build_supervised("logistic_regression")(bench))
    assert np.round([eq.estimate, eq.lower, eq.upper], 4).tolist() == [-0.0028, -0.0117, 0.0061]
    assert np.round([cr.estimate, cr.lower, cr.upper], 4).tolist() == [0.1000, 0.0503, 0.1533]
    assert np.round([lr.estimate, lr.lower, lr.upper], 4).tolist() == [0.0069, -0.0083, 0.0211]
    assert cr.excludes_zero and not eq.excludes_zero and not lr.excludes_zero


def test_grouped_cv_is_pair_preserving(bench):
    scorer = build_supervised("logistic_regression")
    assert scorer.fold_sizes(bench) == [(96, 24)] * 5
