"""Sparse exact diagonalization for small open TFIM chains."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import eigsh

from tfim_reference.model import TFIMParameters


@dataclass(frozen=True)
class EDResult:
    """Ground-state data in the computational Z basis."""

    energy: float
    state: NDArray[np.float64]
    probabilities: NDArray[np.float64]

    def sample_z(
        self, n_sites: int, n_samples: int, rng: np.random.Generator
    ) -> NDArray[np.int8]:
        """Draw samples encoded as Z eigenvalues, with spin up represented by +1."""
        if n_samples < 1:
            raise ValueError("n_samples must be positive")
        basis_states = rng.choice(
            self.probabilities.size, size=n_samples, p=self.probabilities
        )
        bits = (basis_states[:, None] >> np.arange(n_sites)) & 1
        return (1 - 2 * bits).astype(np.int8)


def build_sparse_hamiltonian(params: TFIMParameters) -> sparse.csr_matrix:
    """Construct the open-boundary TFIM Hamiltonian in the Z basis."""
    n_sites = params.n_sites
    dimension = 1 << n_sites
    basis_states = np.arange(dimension)
    bits = (basis_states[:, None] >> np.arange(n_sites)) & 1
    z_values = 1 - 2 * bits
    diagonal = -params.coupling * np.sum(z_values[:, :-1] * z_values[:, 1:], axis=1)
    diagonal += -params.longitudinal_field * np.sum(z_values, axis=1)

    rows = [basis_states]
    cols = [basis_states]
    data = [diagonal]
    for site in range(n_sites):
        rows.append(basis_states)
        cols.append(basis_states ^ (1 << site))
        data.append(np.full(dimension, -params.field))

    return sparse.coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(dimension, dimension),
    ).tocsr()


def solve_ed(params: TFIMParameters) -> EDResult:
    """Return the small-chain ground state, rejecting chains above the ED cutoff."""
    if params.n_sites > params.ed_cutoff:
        raise ValueError(
            f"ED is disabled for n_sites={params.n_sites}; cutoff={params.ed_cutoff}"
        )

    hamiltonian = build_sparse_hamiltonian(params)
    if hamiltonian.shape == (2, 2):
        eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian.toarray())
        energy = eigenvalues[0]
        state = eigenvectors[:, 0]
    else:
        eigenvalues, eigenvectors = eigsh(hamiltonian, k=1, which="SA")
        energy = eigenvalues[0]
        state = eigenvectors[:, 0]

    probabilities = np.square(np.abs(state))
    probabilities /= probabilities.sum()
    return EDResult(float(energy), state, probabilities)
