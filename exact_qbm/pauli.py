"""Pauli operators on little-endian qubit registers."""

import numpy as np
from numpy.typing import NDArray

I2 = np.eye(2, dtype=np.complex128)
X = np.asarray([[0, 1], [1, 0]], dtype=np.complex128)
Z = np.asarray([[1, 0], [0, -1]], dtype=np.complex128)


def one_site(operator: NDArray[np.complex128], site: int, n_qubits: int) -> NDArray[np.complex128]:
    """Build a one-site operator, with site 0 as the least-significant bit."""
    factors = [operator if q == site else I2 for q in reversed(range(n_qubits))]
    result = factors[0]
    for factor in factors[1:]:
        result = np.kron(result, factor)
    return result


def two_site(
    op_a: NDArray[np.complex128],
    site_a: int,
    op_b: NDArray[np.complex128],
    site_b: int,
    n_qubits: int,
) -> NDArray[np.complex128]:
    """Build a two-site product operator."""
    factors = []
    for q in reversed(range(n_qubits)):
        if q == site_a:
            factors.append(op_a)
        elif q == site_b:
            factors.append(op_b)
        else:
            factors.append(I2)
    result = factors[0]
    for factor in factors[1:]:
        result = np.kron(result, factor)
    return result


def z_values(n_qubits: int) -> NDArray[np.int8]:
    """Return Z eigenvalues for all basis states in little-endian site order."""
    states = np.arange(1 << n_qubits)
    bits = (states[:, None] >> np.arange(n_qubits)) & 1
    return (1 - 2 * bits).astype(np.int8)
