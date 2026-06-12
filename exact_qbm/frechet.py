"""Dense Fréchet derivatives for matrix exponential and logarithm."""

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh
from scipy.linalg import expm_frechet


def dexp(
    hamiltonian: NDArray[np.complex128], perturbation: NDArray[np.complex128]
) -> NDArray[np.complex128]:
    """Return D exp_H(E) for small dense Hermitian matrices."""
    result = expm_frechet(hamiltonian, perturbation, compute_expm=False)
    return _symmetrize(result)


def hermitian_eigh(matrix: NDArray[np.complex128]) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Diagonalize a Hermitian matrix after numerical symmetrization."""
    return eigh(_symmetrize(matrix), check_finite=False, driver="evd")


def exp_frechet_factors(evals: NDArray[np.float64], tol: float = 1.0e-12) -> NDArray[np.float64]:
    """Divided-difference factors for D exp in an eigenbasis."""
    expvals = np.exp(evals)
    diff = evals[:, None] - evals[None, :]
    factors = np.divide(
        expvals[:, None] - expvals[None, :],
        diff,
        out=np.empty_like(diff),
        where=np.abs(diff) > tol,
    )
    same = np.abs(diff) <= tol
    rows, _ = np.nonzero(same)
    factors[same] = expvals[rows]
    return factors


def log_frechet_factors(
    evals: NDArray[np.float64],
    *,
    floor: float = 1.0e-12,
    tol: float = 1.0e-12,
) -> NDArray[np.float64]:
    """Divided-difference factors for D log in an eigenbasis."""
    if np.min(evals) < floor:
        raise ValueError("Dlog requires a positive-definite matrix")
    diff = evals[:, None] - evals[None, :]
    logdiff = np.log(evals[:, None]) - np.log(evals[None, :])
    factors = np.divide(
        logdiff,
        diff,
        out=np.empty_like(diff),
        where=np.abs(diff) > tol,
    )
    same = np.abs(diff) <= tol
    rows, _ = np.nonzero(same)
    factors[same] = 1.0 / evals[rows]
    return factors


def dexp_from_eigh(
    evecs: NDArray[np.complex128],
    factors: NDArray[np.float64],
    perturbation: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    """Return D exp_H(E) using a cached eigensystem and factors."""
    rotated = evecs.conj().T @ perturbation @ evecs
    return _symmetrize(evecs @ (factors * rotated) @ evecs.conj().T)


def dlog_from_eigh(
    evecs: NDArray[np.complex128],
    factors: NDArray[np.float64],
    perturbation: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    """Return D log_R(B) using a cached eigensystem and factors."""
    rotated = evecs.conj().T @ perturbation @ evecs
    return _symmetrize(evecs @ (factors * rotated) @ evecs.conj().T)


def dlog(
    matrix: NDArray[np.complex128],
    perturbation: NDArray[np.complex128],
    *,
    floor: float = 1.0e-12,
) -> NDArray[np.complex128]:
    """Return D log_R(B) using Hermitian eigenspace divided differences."""
    evals, evecs = np.linalg.eigh(_symmetrize(matrix))
    factors = log_frechet_factors(evals, floor=floor)
    return dlog_from_eigh(evecs, factors, perturbation)


def _symmetrize(matrix: NDArray[np.complex128]) -> NDArray[np.complex128]:
    return 0.5 * (matrix + matrix.conj().T)
