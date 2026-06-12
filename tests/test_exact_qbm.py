import numpy as np
import pytest
from scipy.linalg import expm, logm

from exact_qbm.data import diagonal_density
from exact_qbm.density_observables import (
    density_pca_observables,
    direct_density_operator_observables,
    qbm_density_pca_observables,
    qbm_direct_density_operator_observables,
)
from exact_qbm.energy import tfim_energy_from_log_weights
from exact_qbm.frechet import dexp, dlog
from exact_qbm.hamiltonians import latent_transverse_log_weights, make_model, rbm_log_weights
from exact_qbm.likelihood import (
    qbm_gradient_frechet,
    qbm_likelihood_gradient_visible_marginal,
    qbm_log_likelihood,
    visible_marginal,
)
from exact_qbm.partial_trace import trace_hidden
from tfim_reference import TFIMParameters, solve_ed


def hermitian(seed: int, dimension: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    return 0.5 * (matrix + matrix.conj().T)


def test_frechet_exponential_matches_finite_difference() -> None:
    h = hermitian(1, 4) * 0.1
    e = hermitian(2, 4) * 0.1
    eps = 1.0e-6

    expected = (expm(h + eps * e) - expm(h - eps * e)) / (2.0 * eps)

    assert np.max(np.abs(dexp(h, e) - expected)) < 1.0e-7


def test_frechet_log_matches_finite_difference() -> None:
    h = hermitian(3, 4) * 0.1
    r = expm(h)
    b = hermitian(4, 4) * 0.01
    eps = 1.0e-6

    expected = (logm(r + eps * b) - logm(r - eps * b)) / (2.0 * eps)

    assert np.max(np.abs(dlog(r, b) - expected)) < 1.0e-7


def test_partial_trace_product_operator() -> None:
    av = hermitian(5, 4)
    ah = hermitian(6, 2)
    full = np.kron(ah, av)

    assert np.allclose(trace_hidden(full, 4, 2), av * np.trace(ah))


def test_qbm_gradient_matches_finite_difference() -> None:
    spec = make_model("qbm_all_transverse", 2, 1)
    rng = np.random.default_rng(7)
    theta = 0.03 * rng.normal(size=len(spec.param_names))
    target = rng.random(1 << spec.n_visible)
    target /= target.sum()
    eta = diagonal_density(target)
    gradient = qbm_gradient_frechet(theta, spec.terms, eta, spec.dims)
    eps = 1.0e-6
    fd = np.empty_like(theta)
    for index in range(theta.size):
        step = np.zeros_like(theta)
        step[index] = eps
        fd[index] = (
            qbm_log_likelihood(theta + step, spec.terms, eta, spec.dims)
            - qbm_log_likelihood(theta - step, spec.terms, eta, spec.dims)
        ) / (2.0 * eps)

    assert np.max(np.abs(gradient - fd)) < 1.0e-5


@pytest.mark.parametrize("model_name", ["rbm", "qbm_latent_transverse"])
def test_analytic_visible_gradients_match_finite_difference(model_name: str) -> None:
    spec = make_model(model_name, 3, 2)
    rng = np.random.default_rng(19)
    theta = 0.05 * rng.normal(size=len(spec.param_names))
    target = rng.random(1 << spec.n_visible)
    target /= target.sum()
    gradient = spec.visible_gradient(theta, target)
    eps = 1.0e-6
    fd = np.empty_like(theta)
    for index in range(theta.size):
        step = np.zeros_like(theta)
        step[index] = eps
        logp_plus = spec.log_weights(theta + step)
        logp_plus = logp_plus - np.logaddexp.reduce(logp_plus)
        logp_minus = spec.log_weights(theta - step)
        logp_minus = logp_minus - np.logaddexp.reduce(logp_minus)
        fd[index] = (target @ logp_plus - target @ logp_minus) / (2.0 * eps)

    assert np.max(np.abs(gradient - fd)) < 1.0e-7


def test_latent_transverse_zero_gamma_matches_rbm_log_weights() -> None:
    n_visible = 3
    n_hidden = 2
    theta_rbm = np.linspace(-0.2, 0.2, n_visible + n_hidden + n_visible * n_hidden)
    theta_qbm = np.concatenate([theta_rbm, np.zeros(n_hidden)])

    assert np.allclose(
        latent_transverse_log_weights(theta_qbm, n_visible, n_hidden),
        rbm_log_weights(theta_rbm, n_visible, n_hidden),
    )


def test_latent_transverse_matches_full_qbm_when_visible_transverse_fields_are_zero() -> None:
    n_visible = 3
    n_hidden = 2
    latent_spec = make_model("qbm_latent_transverse", n_visible, n_hidden)
    full_spec = make_model("qbm_all_transverse", n_visible, n_hidden)
    rng = np.random.default_rng(23)
    theta_latent = 0.08 * rng.normal(size=len(latent_spec.param_names))
    theta_full = np.zeros(len(full_spec.param_names))
    for name, value in zip(latent_spec.param_names, theta_latent, strict=True):
        theta_full[full_spec.param_names.index(name)] = value

    analytic_probability = latent_spec.visible_probability(theta_latent)
    rho_visible = visible_marginal(theta_full, full_spec.terms, full_spec.dims)
    full_probability = np.real(np.diag(rho_visible))

    assert np.max(np.abs(analytic_probability - full_probability)) < 1.0e-12


def test_optimized_qbm_gradient_matches_finite_difference_for_larger_visible_system() -> None:
    spec = make_model("qbm_all_transverse", 3, 2)
    rng = np.random.default_rng(29)
    theta = 0.04 * rng.normal(size=len(spec.param_names))
    target = rng.random(1 << spec.n_visible)
    target /= target.sum()
    eta = diagonal_density(target)
    _, gradient, rho_visible = qbm_likelihood_gradient_visible_marginal(
        theta, spec.terms, eta, spec.dims
    )
    assert np.trace(rho_visible) == pytest.approx(1.0)

    eps = 1.0e-6
    fd = np.empty_like(theta)
    for index in range(theta.size):
        step = np.zeros_like(theta)
        step[index] = eps
        fd[index] = (
            qbm_log_likelihood(theta + step, spec.terms, eta, spec.dims)
            - qbm_log_likelihood(theta - step, spec.terms, eta, spec.dims)
        ) / (2.0 * eps)

    assert np.max(np.abs(gradient - fd)) < 1.0e-5


def test_tfim_energy_diagnostic_matches_ed_probability() -> None:
    params = TFIMParameters(n_sites=4, coupling=1.0, field=1.0)
    result = solve_ed(params)
    energy = tfim_energy_from_log_weights(
        np.log(result.probabilities), params.n_sites, params.coupling, params.field
    )

    assert energy["energy"] == pytest.approx(result.energy, abs=1.0e-10)


def test_direct_density_operator_observables_match_known_single_qubit_states() -> None:
    rho_plus_x = np.asarray([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)

    observables = direct_density_operator_observables(
        rho_plus_x, coupling=1.0, field=2.0
    )

    assert observables["x_expectation"] == pytest.approx([1.0])
    assert observables["z_expectation"] == pytest.approx([0.0])
    assert observables["tfim_energy"] == pytest.approx(-2.0)
    assert observables["x_magnetization"] == pytest.approx(1.0)


def test_qbm_direct_density_operator_observables_uses_reduced_density_matrix() -> None:
    spec = make_model("qbm_all_transverse", 1, 1)
    theta = np.zeros(len(spec.param_names))
    theta[spec.param_names.index("Gamma_v0")] = 0.3

    observables = qbm_direct_density_operator_observables(
        theta,
        spec.terms,
        spec.dims,
        coupling=1.0,
        field=1.0,
    )

    assert observables["x_expectation"][0] == pytest.approx(np.tanh(0.3))
    assert observables["tfim_energy"] == pytest.approx(-np.tanh(0.3))


def test_density_pca_observables_use_top_eigenvector() -> None:
    plus_x = np.asarray([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    minus_x = np.asarray([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)
    rho = 0.8 * np.outer(plus_x, plus_x.conj()) + 0.2 * np.outer(minus_x, minus_x.conj())

    observables = density_pca_observables(rho, coupling=1.0, field=1.0)

    assert observables["pca_weight"] == pytest.approx(0.8)
    assert observables["x_expectation"] == pytest.approx([1.0])
    assert observables["tfim_energy"] == pytest.approx(-1.0)


def test_qbm_density_pca_observables_wraps_reduced_density_matrix() -> None:
    spec = make_model("qbm_all_transverse", 1, 1)
    theta = np.zeros(len(spec.param_names))
    theta[spec.param_names.index("Gamma_v0")] = 0.3

    observables = qbm_density_pca_observables(
        theta,
        spec.terms,
        spec.dims,
        coupling=1.0,
        field=1.0,
    )

    assert observables["pca_weight"] > 0.5
    assert observables["x_expectation"][0] == pytest.approx(1.0)
