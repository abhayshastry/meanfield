"""TFIM energy diagnostics for visible positive-real wavefunctions."""

import numpy as np
from numpy.typing import NDArray

from exact_qbm.pauli import z_values


def tfim_energy_from_log_weights(
    log_unnormalized_p: NDArray[np.float64],
    n_visible: int,
    coupling: float,
    field: float,
    longitudinal_field: float = 0.0,
) -> dict[str, float]:
    """Evaluate the exact small-system TFIM energy diagnostic by enumeration."""
    shifted = log_unnormalized_p - np.max(log_unnormalized_p)
    weights = np.exp(shifted)
    probabilities = weights / weights.sum()
    spins = z_values(n_visible).astype(np.float64)
    diagonal_local = -coupling * np.sum(spins[:, :-1] * spins[:, 1:], axis=1)
    longitudinal_local = -longitudinal_field * np.sum(spins, axis=1)
    states = np.arange(1 << n_visible)
    x_sum = np.zeros_like(probabilities)
    for site in range(n_visible):
        flipped = states ^ (1 << site)
        x_sum += np.exp(0.5 * (log_unnormalized_p[flipped] - log_unnormalized_p))
    diagonal = float(np.sum(probabilities * diagonal_local))
    longitudinal = float(np.sum(probabilities * longitudinal_local))
    transverse_magnetization_sum = float(np.sum(probabilities * x_sum))
    transverse = -field * transverse_magnetization_sum
    return {
        "energy": diagonal + longitudinal + transverse,
        "diagonal": diagonal,
        "longitudinal": longitudinal,
        "transverse": transverse,
        "x_magnetization": transverse_magnetization_sum / n_visible,
    }


def z_magnetization(probabilities: NDArray[np.float64], n_visible: int) -> float:
    """Return site-averaged absolute Z magnetization from visible probabilities."""
    spins = z_values(n_visible).astype(np.float64)
    return float(np.mean(np.abs(probabilities @ spins)))
