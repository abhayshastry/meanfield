"""Exact small-system likelihood-ascent training."""

from dataclasses import dataclass
import time
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from exact_qbm.data import diagonal_density
from exact_qbm.energy import tfim_energy_from_log_weights, z_magnetization
from exact_qbm.hamiltonians import ModelSpec
from exact_qbm.likelihood import qbm_likelihood_gradient_visible_marginal


@dataclass(frozen=True)
class TrainResult:
    """Result of exact likelihood-ascent training."""

    theta: NDArray[np.float64]
    metrics: list[dict[str, float]]
    theta_history: NDArray[np.float64]


def train_model(
    spec: ModelSpec,
    target_probabilities: NDArray[np.float64],
    *,
    coupling: float,
    field: float,
    energy_reference: float,
    longitudinal_field: float = 0.0,
    epochs: int = 120,
    lr: float = 0.03,
    seed: int = 0,
    theta_scale: float = 0.01,
    epoch_callback: Callable[
        [int, NDArray[np.float64], list[dict[str, float]]], None
    ]
    | None = None,
) -> TrainResult:
    """Train one exact model with full-batch Adam likelihood ascent."""
    rng = np.random.default_rng(seed)
    theta = theta_scale * rng.normal(size=len(spec.param_names))
    eta = diagonal_density(target_probabilities)
    metrics: list[dict[str, float]] = []
    theta_history: list[NDArray[np.float64]] = []
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    beta1 = 0.9
    beta2 = 0.999
    eps = 1.0e-8
    for epoch in range(epochs + 1):
        started = time.perf_counter()
        theta_history.append(theta.copy())
        if spec.visible_gradient is None:
            likelihood, gradient, rho_visible = qbm_likelihood_gradient_visible_marginal(
                theta, spec.terms, eta, spec.dims
            )
            model_prob = np.maximum(np.real(np.diag(rho_visible)), 1.0e-300)
            model_prob = model_prob / model_prob.sum()
            model_log_weights = np.log(model_prob)
        else:
            model_log_weights = spec.log_weights(theta)
            model_log_probabilities = model_log_weights - np.logaddexp.reduce(
                model_log_weights
            )
            likelihood = float(target_probabilities @ model_log_probabilities)
            gradient = spec.visible_gradient(theta, target_probabilities)
            model_prob = spec.visible_probability(theta)
        energy = tfim_energy_from_log_weights(
            model_log_weights,
            spec.n_visible,
            coupling,
            field,
            longitudinal_field=longitudinal_field,
        )
        metrics.append(
            {
                "epoch": float(epoch),
                "train_log_likelihood": likelihood,
                "gradient_norm": float(np.linalg.norm(gradient)),
                "parameter_norm": float(np.linalg.norm(theta)),
                "max_abs_gradient": float(np.max(np.abs(gradient))),
                "tfim_energy_model": energy["energy"],
                "tfim_energy_reference": energy_reference,
                "tfim_energy_error": energy["energy"] - energy_reference,
                "tfim_energy_diagonal_part": energy["diagonal"],
                "tfim_energy_longitudinal_part": energy["longitudinal"],
                "tfim_energy_transverse_part": energy["transverse"],
                "x_magnetization_model": energy["x_magnetization"],
                "z_magnetization_model": z_magnetization(model_prob, spec.n_visible),
                "runtime_seconds": time.perf_counter() - started,
            }
        )
        if epoch_callback is not None:
            epoch_callback(epoch, np.asarray(theta_history), metrics)
        if epoch == epochs:
            break
        m = beta1 * m + (1.0 - beta1) * gradient
        v = beta2 * v + (1.0 - beta2) * gradient * gradient
        m_hat = m / (1.0 - beta1 ** (epoch + 1))
        v_hat = v / (1.0 - beta2 ** (epoch + 1))
        theta = theta + lr * m_hat / (np.sqrt(v_hat) + eps)
    return TrainResult(
        theta=theta,
        metrics=metrics,
        theta_history=np.asarray(theta_history),
    )
