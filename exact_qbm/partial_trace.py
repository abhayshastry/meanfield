"""Partial traces for visible-hidden small-system operators."""

import numpy as np
from numpy.typing import NDArray


def trace_hidden(
    operator: NDArray[np.complex128], d_visible: int, d_hidden: int
) -> NDArray[np.complex128]:
    """Trace hidden units using the repo's little-endian visible-site layout."""
    reshaped = operator.reshape(d_hidden, d_visible, d_hidden, d_visible)
    return np.trace(reshaped, axis1=0, axis2=2)
