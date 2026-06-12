"""Load visible targets from TFIM Z-basis datasets."""

import numpy as np
from numpy.typing import NDArray


def target_distribution_from_npz(path: str, *, use_exact: bool = True) -> NDArray[np.float64]:
    """Return a visible probability vector from exact probabilities or samples."""
    with np.load(path) as data:
        if use_exact and "probabilities" in data:
            probabilities = np.asarray(data["probabilities"], dtype=np.float64)
            return probabilities / probabilities.sum()
        bits = data["samples_bits"]
    states = np.sum(bits.astype(np.int64) << np.arange(bits.shape[1]), axis=1)
    counts = np.bincount(states, minlength=1 << bits.shape[1]).astype(np.float64)
    return counts / counts.sum()


def diagonal_density(probabilities: NDArray[np.float64]) -> NDArray[np.complex128]:
    """Construct a diagonal visible target density matrix."""
    return np.diag(probabilities.astype(np.complex128))
