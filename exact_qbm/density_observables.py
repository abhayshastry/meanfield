"""Direct visible density-operator observables for exact QBMs."""

import numpy as np
from numpy.typing import NDArray

from exact_qbm.likelihood import visible_marginal
from exact_qbm.pauli import X, Z, one_site, two_site


def direct_density_operator_observables(
    rho_visible: NDArray[np.complex128],
    *,
    coupling: float,
    field: float,
) -> dict[str, float | list[float]]:
    """Compute TFIM observables directly from a reduced visible density matrix."""
    n_visible = _infer_n_qubits(rho_visible)
    x_expectation = np.asarray(
        [_expectation(rho_visible, one_site(X, site, n_visible)) for site in range(n_visible)]
    )
    z_expectation = np.asarray(
        [_expectation(rho_visible, one_site(Z, site, n_visible)) for site in range(n_visible)]
    )
    zz_nearest = np.asarray(
        [
            _expectation(rho_visible, two_site(Z, site, Z, site + 1, n_visible))
            for site in range(n_visible - 1)
        ]
    )
    diagonal = -coupling * float(np.sum(zz_nearest))
    transverse = -field * float(np.sum(x_expectation))
    return {
        "tfim_energy": diagonal + transverse,
        "tfim_energy_diagonal_part": diagonal,
        "tfim_energy_transverse_part": transverse,
        "x_expectation": x_expectation.tolist(),
        "z_expectation": z_expectation.tolist(),
        "zz_nearest": zz_nearest.tolist(),
        "x_magnetization": float(np.mean(x_expectation)),
        "z_magnetization": float(np.mean(np.abs(z_expectation))),
    }


def qbm_direct_density_operator_observables(
    theta: NDArray[np.float64],
    terms: list[NDArray[np.complex128]],
    dims: tuple[int, int],
    *,
    coupling: float,
    field: float,
    convention: str = "+H",
) -> dict[str, float | list[float]]:
    """Trace hidden units and compute direct observables from rho_visible."""
    rho_visible = visible_marginal(theta, terms, dims, convention=convention)
    return direct_density_operator_observables(
        rho_visible,
        coupling=coupling,
        field=field,
    )


def density_pca_observables(
    rho_visible: NDArray[np.complex128],
    *,
    coupling: float,
    field: float,
) -> dict[str, float | list[float]]:
    """Compute observables from the top eigenvector of a visible density matrix."""
    evals, evecs = np.linalg.eigh(0.5 * (rho_visible + rho_visible.conj().T))
    top_index = int(np.argmax(evals))
    vector = evecs[:, top_index]
    pivot = int(np.argmax(np.abs(vector)))
    if np.abs(vector[pivot]) > 0:
        vector = vector * np.exp(-1j * np.angle(vector[pivot]))
    pure_rho = np.outer(vector, vector.conj())
    observables = direct_density_operator_observables(
        pure_rho,
        coupling=coupling,
        field=field,
    )
    observables["pca_weight"] = float(np.real_if_close(evals[top_index]))
    return observables


def qbm_density_pca_observables(
    theta: NDArray[np.float64],
    terms: list[NDArray[np.complex128]],
    dims: tuple[int, int],
    *,
    coupling: float,
    field: float,
    convention: str = "+H",
) -> dict[str, float | list[float]]:
    """Trace hidden units, take top density eigenvector, and compute observables."""
    rho_visible = visible_marginal(theta, terms, dims, convention=convention)
    return density_pca_observables(
        rho_visible,
        coupling=coupling,
        field=field,
    )


def _expectation(
    rho: NDArray[np.complex128], operator: NDArray[np.complex128]
) -> float:
    return float(np.real_if_close(np.trace(rho @ operator)))


def _infer_n_qubits(rho: NDArray[np.complex128]) -> int:
    dimension = rho.shape[0]
    n_qubits = int(np.log2(dimension))
    if rho.shape != (dimension, dimension) or 1 << n_qubits != dimension:
        raise ValueError("rho_visible must be a square 2**N by 2**N matrix")
    return n_qubits
