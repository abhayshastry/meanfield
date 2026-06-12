"""Observable calculations for TFIM Z-basis datasets."""

import numpy as np
from numpy.typing import NDArray


def empirical_observables(samples_spins: NDArray[np.integer]) -> dict[str, list[float]]:
    """Compute empirical Pauli-Z one- and nearest-neighbor two-point averages."""
    mean_z = samples_spins.mean(axis=0)
    zz_nearest = (samples_spins[:, :-1] * samples_spins[:, 1:]).mean(axis=0)
    return {
        "mean_z": mean_z.tolist(),
        "zz_nearest": zz_nearest.tolist(),
    }


def exact_ed_observables(
    state: NDArray[np.float64] | NDArray[np.complex128],
    probabilities: NDArray[np.float64],
    n_sites: int,
) -> dict[str, list[float]]:
    """Compute exact ED observables in the repository bit convention."""
    basis_states = np.arange(probabilities.size)
    bits = (basis_states[:, None] >> np.arange(n_sites)) & 1
    spins = 1 - 2 * bits
    mean_z = probabilities @ spins
    zz_nearest = probabilities @ (spins[:, :-1] * spins[:, 1:])
    mean_x = np.asarray(
        [
            np.vdot(state, state[basis_states ^ (1 << site)]).real
            for site in range(n_sites)
        ]
    )
    return {
        "mean_z": mean_z.tolist(),
        "mean_x": mean_x.tolist(),
        "zz_nearest": zz_nearest.tolist(),
    }


def nearest_neighbor_from_matrix(
    correlations: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Extract nearest-neighbor entries from a two-point correlation matrix."""
    return np.diag(correlations, k=1)
