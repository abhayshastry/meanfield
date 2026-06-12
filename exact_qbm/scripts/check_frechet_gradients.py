"""Quick exact Fréchet-gradient finite-difference checks."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from exact_qbm.data import diagonal_density
from exact_qbm.hamiltonians import make_model
from exact_qbm.likelihood import qbm_gradient_frechet, qbm_log_likelihood


def main() -> None:
    spec = make_model("qbm_all_transverse", n_visible=2, n_hidden=1)
    rng = np.random.default_rng(4)
    theta = 0.05 * rng.normal(size=len(spec.param_names))
    target = rng.random(1 << spec.n_visible)
    target /= target.sum()
    eta = diagonal_density(target)
    gradient = qbm_gradient_frechet(theta, spec.terms, eta, spec.dims)
    eps = 1.0e-6
    fd = np.empty_like(gradient)
    for index in range(theta.size):
        step = np.zeros_like(theta)
        step[index] = eps
        fd[index] = (
            qbm_log_likelihood(theta + step, spec.terms, eta, spec.dims)
            - qbm_log_likelihood(theta - step, spec.terms, eta, spec.dims)
        ) / (2.0 * eps)
    error = np.max(np.abs(gradient - fd))
    print(f"max gradient finite-difference error: {error:.3e}")
    if error > 1.0e-5:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
