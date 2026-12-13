import numpy as np
import pytest

from firmrisk.core.divergence import cross_layer_divergence, fusion_entropy, kl_divergence, softmax
from firmrisk.core.load import LatencyReference, LoadCoefficients, symbolic_load
from firmrisk.core.risk import AnalyticalParameters, AnalyticalRiskModel
from firmrisk.core.space import DEFAULT_SPACE
from firmrisk.types import Stage


def test_softmax_simplex():
    p = softmax(np.random.default_rng(0).normal(size=(50, 7)) * 30)
    assert np.allclose(p.sum(-1), 1) and np.all(p > 0)


def test_kl_properties():
    rng = np.random.default_rng(1)
    p, q = softmax(rng.normal(size=(100, 3))), softmax(rng.normal(size=(100, 3)))
    assert np.all(kl_divergence(p, q) >= 0)
    assert np.allclose(kl_divergence(p, p), 0)


def test_divergence_zero_when_aligned():
    h = np.random.default_rng(2).random((10, 1, 3))
    H = np.repeat(h, 3, axis=1)
    assert np.allclose(cross_layer_divergence(H), 0)


def test_entropy_bounds():
    H = np.random.default_rng(3).random((200, 3, 3))
    e = fusion_entropy(H)
    assert np.all(e >= 0) and np.all(e <= np.log(3) + 1e-12)


def test_space_projection_neutral_fill():
    H = DEFAULT_SPACE.assemble(
        {
            Stage.CONFIGURATION: {"service_exposure": 0.9, "privilege_concentration": 0.2, "structural_irregularity": 0.7},
            Stage.STRUCTURE: {"structural_irregularity": 0.4},
            Stage.FUSION: {"service_exposure": 0.8, "privilege_concentration": None, "structural_irregularity": 1.5},
        }
    )
    assert H.tolist() == [[0.9, 0.2, 0.5], [0.5, 0.5, 0.4], [0.8, 0.5, 1.0]]


def test_logistic_monotonicity():
    model = AnalyticalRiskModel(AnalyticalParameters())
    H = np.random.default_rng(4).random((300, 3, 3))
    model.calibrate(H)
    dec = model.decompose(H)
    order = np.argsort(dec.raw)
    assert np.all(np.diff(dec.score[order]) >= 0)


def test_kappa_zero_isolates_load():
    H = np.random.default_rng(5).random((40, 3, 3))
    a = AnalyticalRiskModel(AnalyticalParameters(kappa=0.0)).calibrate(H).score(H)
    L = np.random.default_rng(6).random((40, 3)) * 10
    b = AnalyticalRiskModel(AnalyticalParameters(kappa=0.0)).calibrate(H, L).score(H, L)
    assert np.allclose(a, b)


def test_symbolic_load_matches_closed_form():
    H = np.array([[[0.2, 0.4, 0.5], [0.5, 0.5, 0.9], [0.2, 0.4, 0.9]]])
    ell = np.array([[0.3, -0.1, 0.2]])
    coef = LoadCoefficients()
    c = np.abs(H).sum(-1).sum() / 3
    g = (H**2).sum(-1).sum() / 3
    expected = ell.sum() * c / (1 + g) + 0.1 * 3
    assert np.isclose(symbolic_load(ell, H, coef)[0], expected)


def test_latency_reference_population_std():
    L = np.random.default_rng(7).random((25, 3))
    ref = LatencyReference.fit(L)
    assert np.allclose(ref.std, L.std(axis=0, ddof=0))


def test_parameter_parsing():
    p = AnalyticalParameters.from_mapping({"alpha1": "1/3", "alpha2": "1/log(4)", "lambda3": 0.25})
    assert np.isclose(p.alpha1, 1 / 3) and np.isclose(p.alpha2, 1 / np.log(4)) and p.lambda3 == 0.25
    with pytest.raises(ValueError):
        AnalyticalParameters(omega=0)
