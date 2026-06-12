"""Exact QBM likelihood and Fréchet gradient."""

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from exact_qbm.frechet import (
    dexp_from_eigh,
    dlog,
    dlog_from_eigh,
    exp_frechet_factors,
    hermitian_eigh,
    log_frechet_factors,
)
from exact_qbm.partial_trace import trace_hidden


def qbm_hamiltonian(
    theta: NDArray[np.float64], terms: list[NDArray[np.complex128]], convention: str = "+H"
) -> NDArray[np.complex128]:
    """Build H_theta for the documented exp(+H) convention."""
    sign = 1.0 if convention == "+H" else -1.0
    return sign * sum(value * term for value, term in zip(theta, terms, strict=True))


def visible_marginal(
    theta: NDArray[np.float64],
    terms: list[NDArray[np.complex128]],
    dims: tuple[int, int],
    convention: str = "+H",
) -> NDArray[np.complex128]:
    """Return normalized visible density operator Tr_H exp(H) / Z."""
    d_visible, d_hidden = dims
    hamiltonian = qbm_hamiltonian(theta, terms, convention)
    a_matrix = expm(hamiltonian)
    return trace_hidden(a_matrix, d_visible, d_hidden) / np.trace(a_matrix)


def qbm_log_likelihood(
    theta: NDArray[np.float64],
    terms: list[NDArray[np.complex128]],
    eta_visible: NDArray[np.complex128],
    dims: tuple[int, int],
    convention: str = "+H",
) -> float:
    """Compute Tr[eta log R] - log Z for exp(+H) hidden-unit QBMs."""
    d_visible, d_hidden = dims
    hamiltonian = qbm_hamiltonian(theta, terms, convention)
    a_matrix = expm(hamiltonian)
    r_matrix = trace_hidden(a_matrix, d_visible, d_hidden)
    evals, evecs = np.linalg.eigh(0.5 * (r_matrix + r_matrix.conj().T))
    if np.min(evals) <= 0.0:
        raise ValueError("visible marginal numerator is not positive definite")
    log_r = evecs @ np.diag(np.log(evals)) @ evecs.conj().T
    likelihood = np.trace(eta_visible @ log_r) - np.log(np.trace(a_matrix))
    return float(np.real_if_close(likelihood))


def qbm_gradient_frechet(
    theta: NDArray[np.float64],
    terms: list[NDArray[np.complex128]],
    eta_visible: NDArray[np.complex128],
    dims: tuple[int, int],
    convention: str = "+H",
) -> NDArray[np.float64]:
    """Compute the exact Fréchet-gradient likelihood expression."""
    return qbm_likelihood_and_gradient_frechet(
        theta, terms, eta_visible, dims, convention=convention
    )[1]


def qbm_likelihood_and_gradient_frechet(
    theta: NDArray[np.float64],
    terms: list[NDArray[np.complex128]],
    eta_visible: NDArray[np.complex128],
    dims: tuple[int, int],
    convention: str = "+H",
) -> tuple[float, NDArray[np.float64]]:
    """Compute QBM likelihood and gradient while reusing eigensystems."""
    likelihood, gradient, _ = qbm_likelihood_gradient_visible_marginal(
        theta, terms, eta_visible, dims, convention=convention
    )
    return likelihood, gradient


def qbm_likelihood_gradient_visible_marginal(
    theta: NDArray[np.float64],
    terms: list[NDArray[np.complex128]],
    eta_visible: NDArray[np.complex128],
    dims: tuple[int, int],
    convention: str = "+H",
) -> tuple[float, NDArray[np.float64], NDArray[np.complex128]]:
    """Compute likelihood, gradient, and normalized visible marginal together."""
    d_visible, d_hidden = dims
    sign = 1.0 if convention == "+H" else -1.0
    hamiltonian = qbm_hamiltonian(theta, terms, convention)

    h_evals, h_evecs = hermitian_eigh(hamiltonian)
    exp_evals = np.exp(h_evals)
    z_part = np.sum(exp_evals)
    a_matrix = (h_evecs * exp_evals) @ h_evecs.conj().T
    rho = (h_evecs * (exp_evals / z_part)) @ h_evecs.conj().T
    r_matrix = trace_hidden(a_matrix, d_visible, d_hidden)
    rho_visible = r_matrix / z_part

    r_evals, r_evecs = hermitian_eigh(r_matrix)
    if np.min(r_evals) <= 0.0:
        raise ValueError("visible marginal numerator is not positive definite")
    log_r = r_evecs @ np.diag(np.log(r_evals)) @ r_evecs.conj().T
    likelihood = np.trace(eta_visible @ log_r) - np.log(z_part)

    log_factors = log_frechet_factors(r_evals)
    visible_score = dlog_from_eigh(r_evecs, log_factors, eta_visible)
    lifted_visible_score = np.kron(
        np.eye(d_hidden, dtype=np.complex128), visible_score
    )
    exp_factors = exp_frechet_factors(h_evals)
    visible_gradient_operator = dexp_from_eigh(
        h_evecs, exp_factors, lifted_visible_score
    )
    gradient_operator = visible_gradient_operator - rho
    gradient = np.empty(len(terms), dtype=np.float64)
    for index, term in enumerate(terms):
        signed_term = sign * term
        gradient[index] = float(np.real_if_close(np.trace(gradient_operator @ signed_term)))
    return float(np.real_if_close(likelihood)), gradient, rho_visible
