import numpy as np
import pytest

from exact_qbm.hamiltonians import make_model
from exact_qbm.mean_field import (
    clamped_importance_diagnostics,
    compute_mf_proxy,
    exact_log_partition,
    finite_difference_mf_gradient,
    model_importance_diagnostics,
    solve_clamped_mean_field,
    solve_model_mean_field,
)
from exact_qbm.pauli import z_values


def test_zero_coupling_product_mean_field_is_exact_log_partition() -> None:
    spec = make_model("qbm_all_transverse", 2, 2)
    theta = np.zeros(len(spec.param_names))
    for index, name in enumerate(spec.param_names):
        if name.startswith(("a_", "b_", "Gamma_")):
            theta[index] = 0.2 - 0.04 * index

    state = solve_model_mean_field(spec, theta, seed=1)

    assert state.converged
    assert state.free_energy == pytest.approx(exact_log_partition(spec, theta), abs=1.0e-10)


def test_classical_limit_qbm_mean_field_matches_rbm() -> None:
    n_visible = 3
    n_hidden = 2
    rbm = make_model("rbm", n_visible, n_hidden)
    latent = make_model("qbm_latent_transverse", n_visible, n_hidden)
    rng = np.random.default_rng(2)
    theta_rbm = 0.08 * rng.normal(size=len(rbm.param_names))
    theta_latent = np.concatenate([theta_rbm, np.zeros(n_hidden)])
    target = rng.random(1 << n_visible)
    target /= target.sum()

    rbm_proxy = compute_mf_proxy(rbm, theta_rbm, target, seed=3)
    latent_proxy = compute_mf_proxy(latent, theta_latent, target, seed=3)

    assert np.allclose(rbm_proxy.model_state.mz, latent_proxy.model_state.mz, atol=1.0e-9)
    assert rbm_proxy.metrics["L_MF_proxy"] == pytest.approx(
        latent_proxy.metrics["L_MF_proxy"], abs=1.0e-9
    )
    assert np.allclose(rbm_proxy.gradient, latent_proxy.gradient[: theta_rbm.size], atol=1.0e-9)
    assert np.allclose(latent_proxy.gradient[theta_rbm.size :], 0.0, atol=1.0e-9)


def test_latent_only_matches_full_when_visible_transverse_zero() -> None:
    n_visible = 2
    n_hidden = 2
    latent = make_model("qbm_latent_transverse", n_visible, n_hidden)
    full = make_model("qbm_all_transverse", n_visible, n_hidden)
    rng = np.random.default_rng(4)
    theta_latent = 0.06 * rng.normal(size=len(latent.param_names))
    theta_full = np.zeros(len(full.param_names))
    for name, value in zip(latent.param_names, theta_latent, strict=True):
        theta_full[full.param_names.index(name)] = value
    target = rng.random(1 << n_visible)
    target /= target.sum()

    latent_proxy = compute_mf_proxy(latent, theta_latent, target, seed=5)
    full_proxy = compute_mf_proxy(full, theta_full, target, seed=5)

    assert latent_proxy.metrics["L_MF_proxy"] == pytest.approx(
        full_proxy.metrics["L_MF_proxy"], abs=1.0e-9
    )
    assert np.allclose(latent_proxy.model_state.mz, full_proxy.model_state.mz, atol=1.0e-9)
    assert np.allclose(full_proxy.model_state.mx[:n_visible], 0.0, atol=1.0e-9)


def test_mean_field_log_partition_proxy_is_variational_lower_bound() -> None:
    spec = make_model("qbm_all_transverse", 3, 2)
    rng = np.random.default_rng(6)
    theta = 0.05 * rng.normal(size=len(spec.param_names))

    state = solve_model_mean_field(spec, theta, seed=7)

    assert state.free_energy <= exact_log_partition(spec, theta) + 1.0e-10


@pytest.mark.parametrize("model_name", ["rbm", "qbm_latent_transverse", "qbm_all_transverse"])
def test_mean_field_gradient_matches_finite_difference(model_name: str) -> None:
    spec = make_model(model_name, 2, 1)
    rng = np.random.default_rng(8)
    theta = 0.04 * rng.normal(size=len(spec.param_names))
    target = rng.random(1 << spec.n_visible)
    target /= target.sum()

    proxy = compute_mf_proxy(spec, theta, target, seed=9)
    fd = finite_difference_mf_gradient(spec, theta, target, eps=2.0e-6)

    assert np.max(np.abs(proxy.gradient - fd)) < 3.0e-5


def test_probability_table_and_sample_data_agree_with_sampling_error() -> None:
    spec = make_model("qbm_latent_transverse", 3, 2)
    rng = np.random.default_rng(10)
    theta = 0.05 * rng.normal(size=len(spec.param_names))
    target = rng.random(1 << spec.n_visible)
    target /= target.sum()
    samples = rng.choice(target.size, size=80_000, p=target)
    empirical = np.bincount(samples, minlength=target.size).astype(np.float64)
    empirical /= empirical.sum()

    table_proxy = compute_mf_proxy(spec, theta, target, seed=11)
    empirical_proxy = compute_mf_proxy(spec, theta, empirical, seed=11)

    assert empirical_proxy.metrics["L_MF_proxy"] == pytest.approx(
        table_proxy.metrics["L_MF_proxy"], abs=8.0e-3
    )


def test_importance_sampling_diagnostics_match_exact_diagonal_observables() -> None:
    spec = make_model("qbm_all_transverse", 2, 1)
    rng = np.random.default_rng(12)
    theta = 0.05 * rng.normal(size=len(spec.param_names))
    model_state = solve_model_mean_field(spec, theta, seed=13)

    diagnostics = model_importance_diagnostics(
        spec, theta, model_state, num_samples=60_000, seed=14
    )

    for diagnostic in diagnostics:
        assert diagnostic.ess > 1_000
        assert diagnostic.is_estimate == pytest.approx(
            diagnostic.exact_value, abs=5.0 * diagnostic.is_standard_error + 1.0e-2
        )

    visible_z = z_values(spec.n_visible).astype(np.float64)[0]
    clamped = solve_clamped_mean_field(spec, theta, visible_z, seed=15)
    clamped_diagnostics = clamped_importance_diagnostics(
        spec, theta, visible_z, clamped, num_samples=60_000, seed=16
    )
    for diagnostic in clamped_diagnostics:
        assert diagnostic.ess > 1_000
        assert diagnostic.is_estimate == pytest.approx(
            diagnostic.exact_value, abs=5.0 * diagnostic.is_standard_error + 1.0e-2
        )
