"""Visible-marginal observable estimators for positive TFIM wavefunctions."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


Array = NDArray[np.float64]


def all_spin_states(n_visible: int) -> NDArray[np.float64]:
    states = np.arange(1 << n_visible, dtype=np.uint64)
    bits = ((states[:, None] >> np.arange(n_visible, dtype=np.uint64)) & 1).astype(
        np.int8
    )
    return (1 - 2 * bits).astype(np.float64)


def flip_spin(v: Array, i: int) -> Array:
    flipped = np.array(v, dtype=np.float64, copy=True)
    flipped[..., i] *= -1.0
    return flipped


def zz_correlation_local(v: Array, r: int = 1, periodic: bool = False) -> Array:
    v = np.atleast_2d(v).astype(np.float64, copy=False)
    if periodic:
        return np.mean(v * np.roll(v, shift=-r, axis=1), axis=1)
    if r >= v.shape[1]:
        raise ValueError("r must be smaller than n_visible for open boundaries")
    return np.mean(v[:, :-r] * v[:, r:], axis=1)


def x_magnetization_local(model, v: Array) -> Array:
    v = np.atleast_2d(v).astype(np.float64, copy=False)
    base_logp = model.log_unnormalized_visible_prob(v)
    total = np.zeros(v.shape[0], dtype=np.float64)
    for site in range(v.shape[1]):
        flipped = v.copy()
        flipped[:, site] *= -1.0
        total += np.exp(
            0.5 * (model.log_unnormalized_visible_prob(flipped) - base_logp)
        )
    return total / float(v.shape[1])


def tfim_local_energy(
    model,
    v: Array,
    *,
    coupling: float = 1.0,
    field: float = 1.0,
    periodic: bool = False,
) -> Array:
    v = np.atleast_2d(v).astype(np.float64, copy=False)
    if periodic:
        diagonal = -coupling * np.sum(v * np.roll(v, shift=-1, axis=1), axis=1)
    else:
        diagonal = -coupling * np.sum(v[:, :-1] * v[:, 1:], axis=1)
    return diagonal - field * float(v.shape[1]) * x_magnetization_local(model, v)


def exact_observables(
    model,
    *,
    coupling: float,
    field: float,
    periodic: bool = False,
    chunk_size: int = 32768,
) -> dict[str, float]:
    n_visible = model.n_visible
    n_states = 1 << n_visible
    logp_chunks = []
    for start in range(0, n_states, chunk_size):
        end = min(start + chunk_size, n_states)
        spins = _spin_states_range(start, end, n_visible)
        logp_chunks.append(model.log_unnormalized_visible_prob(spins))
    logp = np.concatenate(logp_chunks)
    shifted_logp = logp - float(np.max(logp))
    prob = np.exp(shifted_logp)
    prob /= float(np.sum(prob))

    energy = 0.0
    mx = 0.0
    zz1 = 0.0
    for start in range(0, n_states, chunk_size):
        end = min(start + chunk_size, n_states)
        spins = _spin_states_range(start, end, n_visible)
        weights = prob[start:end]
        state_indices = np.arange(start, end, dtype=np.int64)
        x_sum = np.zeros(end - start, dtype=np.float64)
        for site in range(n_visible):
            flipped = state_indices ^ (1 << site)
            x_sum += np.exp(0.5 * (logp[flipped] - logp[start:end]))
        if periodic:
            diagonal = -coupling * np.sum(spins * np.roll(spins, shift=-1, axis=1), axis=1)
        else:
            diagonal = -coupling * np.sum(spins[:, :-1] * spins[:, 1:], axis=1)
        energy += float(np.sum(weights * (diagonal - field * x_sum)))
        mx += float(np.sum(weights * (x_sum / float(n_visible))))
        zz1 += float(np.sum(weights * zz_correlation_local(spins, periodic=periodic)))

    return {
        "energy": energy,
        "x_magnetization": mx,
        "zz_nearest": zz1,
    }


def sampled_observables(
    model,
    *,
    coupling: float,
    field: float,
    num_samples: int = 8192,
    burn_in: int = 200,
    thin: int = 10,
    seed: int = 0,
    periodic: bool = False,
    batch_size: int = 1024,
) -> dict[str, float]:
    """Estimate observables from scalable model-generated visible samples."""
    rng = np.random.default_rng(seed)
    sums = {"energy": 0.0, "x_magnetization": 0.0, "zz_nearest": 0.0}
    seen = 0
    for start in range(0, num_samples, batch_size):
        current = min(batch_size, num_samples - start)
        v = rng.choice([-1.0, 1.0], size=(current, model.n_visible))
        v = _model_steps(model, v, burn_in, rng)
        v = _model_steps(model, v, thin, rng)
        energy = tfim_local_energy(
            model,
            v,
            coupling=coupling,
            field=field,
            periodic=periodic,
        )
        sums["energy"] += float(np.sum(energy))
        sums["x_magnetization"] += float(np.sum(x_magnetization_local(model, v)))
        sums["zz_nearest"] += float(np.sum(zz_correlation_local(v, periodic=periodic)))
        seen += current
    return {name: value / float(seen) for name, value in sums.items()}


def roe_and_abs_errors(
    estimates: dict[str, float],
    teacher: dict[str, float],
    *,
    eps: float = 1.0e-12,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, estimate in estimates.items():
        reference = teacher[name]
        abs_error = abs(estimate - reference)
        out[f"{name}_abs_error"] = float(abs_error)
        out[f"{name}_roe"] = float(abs_error / (abs(reference) + eps))
    return out


def _spin_states_range(start: int, end: int, n_visible: int) -> NDArray[np.float64]:
    states = np.arange(start, end, dtype=np.uint64)
    bits = ((states[:, None] >> np.arange(n_visible, dtype=np.uint64)) & 1).astype(
        np.int8
    )
    return (1 - 2 * bits).astype(np.float64)


def _model_steps(model, v: Array, steps: int, rng: np.random.Generator) -> Array:
    if hasattr(model, "qcd_steps"):
        return model.qcd_steps(v, steps, rng)
    return model.cd_steps(v, steps, rng)
