"""Small RBM/QBM Hamiltonian parameterizations."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from exact_qbm.pauli import X, Z, one_site, two_site, z_values


@dataclass(frozen=True)
class ModelSpec:
    """Exact small model with dense Hamiltonian terms."""

    name: str
    n_visible: int
    n_hidden: int
    param_names: list[str]
    terms: list[NDArray[np.complex128]]
    log_weights: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    visible_probability: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    visible_gradient: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]] | None = None

    @property
    def dims(self) -> tuple[int, int]:
        return (1 << self.n_visible, 1 << self.n_hidden)


def make_model(name: str, n_visible: int, n_hidden: int) -> ModelSpec:
    """Construct one of the exact small model parameterizations."""
    if name == "rbm":
        return _make_rbm(n_visible, n_hidden)
    if name == "qbm_latent_transverse":
        return _make_latent_transverse(n_visible, n_hidden)
    if name == "qbm_all_transverse":
        return _make_all_transverse(n_visible, n_hidden)
    raise ValueError("unknown model")


def make_mean_field_model(name: str, n_visible: int, n_hidden: int) -> ModelSpec:
    """Construct a lightweight model spec for mean-field-only runs.

    This keeps the same parameter ordering/conventions as ``make_model`` but
    skips dense Hamiltonian terms, which are not needed by the product
    mean-field fixed-point equations or visible TFIM observable diagnostics.
    """
    names = _common_ising_param_names(n_visible, n_hidden)
    if name == "rbm":
        return ModelSpec(
            name=name,
            n_visible=n_visible,
            n_hidden=n_hidden,
            param_names=names,
            terms=[],
            log_weights=lambda theta: rbm_log_weights(theta, n_visible, n_hidden),
            visible_probability=lambda theta: _softmax_log_weights(
                rbm_log_weights(theta, n_visible, n_hidden)
            ),
            visible_gradient=lambda theta, target: rbm_gradient(
                theta, target, n_visible, n_hidden
            ),
        )
    if name == "qbm_latent_transverse":
        names = names + [f"Gamma_h{j}" for j in range(n_hidden)]
        return ModelSpec(
            name=name,
            n_visible=n_visible,
            n_hidden=n_hidden,
            param_names=names,
            terms=[],
            log_weights=lambda theta: latent_transverse_log_weights(
                theta, n_visible, n_hidden
            ),
            visible_probability=lambda theta: _softmax_log_weights(
                latent_transverse_log_weights(theta, n_visible, n_hidden)
            ),
            visible_gradient=lambda theta, target: latent_transverse_gradient(
                theta, target, n_visible, n_hidden
            ),
        )
    if name == "qbm_all_transverse":
        names = (
            names
            + [f"Gamma_v{i}" for i in range(n_visible)]
            + [f"Gamma_h{j}" for j in range(n_hidden)]
        )
        return ModelSpec(
            name=name,
            n_visible=n_visible,
            n_hidden=n_hidden,
            param_names=names,
            terms=[],
            log_weights=lambda _theta: _unavailable_mean_field_only("log_weights"),
            visible_probability=lambda _theta: _unavailable_mean_field_only(
                "visible_probability"
            ),
        )
    raise ValueError("unknown model")


def _common_ising_param_names(n_visible: int, n_hidden: int) -> list[str]:
    names: list[str] = []
    for i in range(n_visible):
        names.append(f"a_v{i}")
    for j in range(n_hidden):
        names.append(f"b_h{j}")
    for i in range(n_visible):
        for j in range(n_hidden):
            names.append(f"W_v{i}_h{j}")
    return names


def _common_ising_terms(n_visible: int, n_hidden: int) -> tuple[list[str], list[NDArray[np.complex128]]]:
    n_total = n_visible + n_hidden
    names = _common_ising_param_names(n_visible, n_hidden)
    terms: list[NDArray[np.complex128]] = []
    for i in range(n_visible):
        terms.append(one_site(Z, i, n_total))
    for j in range(n_hidden):
        terms.append(one_site(Z, n_visible + j, n_total))
    for i in range(n_visible):
        for j in range(n_hidden):
            terms.append(two_site(Z, i, Z, n_visible + j, n_total))
    return names, terms


def _make_rbm(n_visible: int, n_hidden: int) -> ModelSpec:
    names, terms = _common_ising_terms(n_visible, n_hidden)
    return ModelSpec(
        name="rbm",
        n_visible=n_visible,
        n_hidden=n_hidden,
        param_names=names,
        terms=terms,
        log_weights=lambda theta: rbm_log_weights(theta, n_visible, n_hidden),
        visible_probability=lambda theta: _softmax_log_weights(
            rbm_log_weights(theta, n_visible, n_hidden)
        ),
        visible_gradient=lambda theta, target: rbm_gradient(theta, target, n_visible, n_hidden),
    )


def _make_latent_transverse(n_visible: int, n_hidden: int) -> ModelSpec:
    names, terms = _common_ising_terms(n_visible, n_hidden)
    n_total = n_visible + n_hidden
    for j in range(n_hidden):
        names.append(f"Gamma_h{j}")
        terms.append(one_site(X, n_visible + j, n_total))
    return ModelSpec(
        name="qbm_latent_transverse",
        n_visible=n_visible,
        n_hidden=n_hidden,
        param_names=names,
        terms=terms,
        log_weights=lambda theta: latent_transverse_log_weights(theta, n_visible, n_hidden),
        visible_probability=lambda theta: _softmax_log_weights(
            latent_transverse_log_weights(theta, n_visible, n_hidden)
        ),
        visible_gradient=lambda theta, target: latent_transverse_gradient(
            theta, target, n_visible, n_hidden
        ),
    )


def _make_all_transverse(n_visible: int, n_hidden: int) -> ModelSpec:
    names, terms = _common_ising_terms(n_visible, n_hidden)
    n_total = n_visible + n_hidden
    for i in range(n_visible):
        names.append(f"Gamma_v{i}")
        terms.append(one_site(X, i, n_total))
    for j in range(n_hidden):
        names.append(f"Gamma_h{j}")
        terms.append(one_site(X, n_visible + j, n_total))
    return ModelSpec(
        name="qbm_all_transverse",
        n_visible=n_visible,
        n_hidden=n_hidden,
        param_names=names,
        terms=terms,
        log_weights=lambda theta: qbm_visible_log_weights(theta, _make_all_transverse(n_visible, n_hidden)),
        visible_probability=lambda theta: _softmax_log_weights(
            qbm_visible_log_weights(theta, _make_all_transverse(n_visible, n_hidden))
        ),
    )


def rbm_log_weights(theta: NDArray[np.float64], n_visible: int, n_hidden: int) -> NDArray[np.float64]:
    """Analytic classical RBM unnormalized visible log weights."""
    spins_v = z_values(n_visible).astype(np.float64)
    a, b, w = _split_ising(theta, n_visible, n_hidden)
    fields_h = b[None, :] + spins_v @ w
    return spins_v @ a + np.sum(np.logaddexp(fields_h, -fields_h), axis=1)


def rbm_gradient(
    theta: NDArray[np.float64],
    target_probabilities: NDArray[np.float64],
    n_visible: int,
    n_hidden: int,
) -> NDArray[np.float64]:
    """Exact classical RBM visible-likelihood gradient by enumeration."""
    spins_v = z_values(n_visible).astype(np.float64)
    a, b, w = _split_ising(theta, n_visible, n_hidden)
    fields_h = b[None, :] + spins_v @ w
    hidden_mean = np.tanh(fields_h)
    features = _ising_features(spins_v, hidden_mean)
    model = _softmax_log_weights(rbm_log_weights(theta, n_visible, n_hidden))
    return target_probabilities @ features - model @ features


def latent_transverse_log_weights(
    theta: NDArray[np.float64], n_visible: int, n_hidden: int
) -> NDArray[np.float64]:
    """Analytic restricted latent-transverse QBM visible log weights."""
    spins_v = z_values(n_visible).astype(np.float64)
    a, b, w = _split_ising(theta, n_visible, n_hidden)
    gamma = theta[n_visible + n_hidden + n_visible * n_hidden :]
    fields_h = b[None, :] + spins_v @ w
    radii = np.sqrt(fields_h * fields_h + gamma[None, :] * gamma[None, :])
    return spins_v @ a + np.sum(np.logaddexp(radii, -radii), axis=1)


def latent_transverse_gradient(
    theta: NDArray[np.float64],
    target_probabilities: NDArray[np.float64],
    n_visible: int,
    n_hidden: int,
) -> NDArray[np.float64]:
    """Exact restricted latent-transverse visible-likelihood gradient."""
    spins_v = z_values(n_visible).astype(np.float64)
    a, b, w = _split_ising(theta, n_visible, n_hidden)
    gamma = theta[n_visible + n_hidden + n_visible * n_hidden :]
    fields_h = b[None, :] + spins_v @ w
    radii = np.sqrt(fields_h * fields_h + gamma[None, :] * gamma[None, :])
    scale = np.divide(
        np.tanh(radii),
        radii,
        out=np.ones_like(radii),
        where=radii > 1.0e-12,
    )
    hidden_z_response = scale * fields_h
    hidden_x_response = scale * gamma[None, :]
    features = np.column_stack(
        [
            spins_v,
            hidden_z_response,
            (spins_v[:, :, None] * hidden_z_response[:, None, :]).reshape(spins_v.shape[0], -1),
            hidden_x_response,
        ]
    )
    model = _softmax_log_weights(latent_transverse_log_weights(theta, n_visible, n_hidden))
    return target_probabilities @ features - model @ features


def qbm_visible_log_weights(theta: NDArray[np.float64], spec: ModelSpec) -> NDArray[np.float64]:
    """Diagonal visible probabilities from the full QBM matrix marginal."""
    from exact_qbm.likelihood import visible_marginal

    rho_v = visible_marginal(theta, spec.terms, spec.dims)
    diag = np.maximum(np.real(np.diag(rho_v)), 1.0e-300)
    return np.log(diag)


def _split_ising(
    theta: NDArray[np.float64], n_visible: int, n_hidden: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    a = theta[:n_visible]
    b = theta[n_visible : n_visible + n_hidden]
    w_start = n_visible + n_hidden
    w = theta[w_start : w_start + n_visible * n_hidden].reshape(n_visible, n_hidden)
    return a, b, w


def _ising_features(
    spins_v: NDArray[np.float64], hidden_mean: NDArray[np.float64]
) -> NDArray[np.float64]:
    return np.column_stack(
        [
            spins_v,
            hidden_mean,
            (spins_v[:, :, None] * hidden_mean[:, None, :]).reshape(spins_v.shape[0], -1),
        ]
    )


def _softmax_log_weights(log_weights: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = log_weights - np.max(log_weights)
    weights = np.exp(shifted)
    return weights / weights.sum()


def _unavailable_mean_field_only(name: str):
    raise RuntimeError(f"{name} is unavailable for mean-field-only QBM specs")
