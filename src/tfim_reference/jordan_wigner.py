"""Jordan-Wigner free-fermion energy for the open TFIM chain."""

import numpy as np

from tfim_reference.model import TFIMParameters


def jw_ground_energy(params: TFIMParameters) -> float:
    """Return the exact open-chain ground-state energy after fermionization."""
    coupling_matrix = np.diag(np.full(params.n_sites, params.field))
    if params.n_sites > 1:
        coupling_matrix += np.diag(
            np.full(params.n_sites - 1, params.coupling), k=-1
        )
    return -float(np.linalg.svd(coupling_matrix, compute_uv=False).sum())

