"""Small-system product mean-field proxies for exact RBM/QBM models.

The exact package uses the ``rho = exp(+H) / Z`` convention.  The mean-field
free-energy proxy here therefore maximizes ``<H> + S`` over product states.
At an optimized product state, envelope gradients are just expectation
differences of the Hamiltonian terms.
"""

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from exact_qbm.data import diagonal_density
from exact_qbm.hamiltonians import ModelSpec
from exact_qbm.likelihood import qbm_hamiltonian, qbm_log_likelihood, visible_marginal
from exact_qbm.pauli import z_values


@dataclass(frozen=True)
class MeanFieldState:
    """Product-state moments and fixed-point metadata."""

    mz: NDArray[np.float64]
    mx: NDArray[np.float64]
    entropy: float
    free_energy: float
    energy: float
    iterations: int
    converged: bool
    residual: float


@dataclass(frozen=True)
class MeanFieldProxy:
    """Mean-field likelihood proxy and diagnostics."""

    metrics: dict[str, float]
    gradient: NDArray[np.float64]
    model_state: MeanFieldState
    data_mz: NDArray[np.float64]
    data_mx: NDArray[np.float64]


@dataclass(frozen=True)
class ImportanceDiagnostic:
    """One importance-sampling observable diagnostic."""

    observable: str
    exact_value: float
    mf_deterministic_value: float
    is_estimate: float
    is_standard_error: float
    ess: float
    num_samples: int
    proposal_type: str


@dataclass(frozen=True)
class _Params:
    a: NDArray[np.float64]
    b: NDArray[np.float64]
    w: NDArray[np.float64]
    gamma_v: NDArray[np.float64]
    gamma_h: NDArray[np.float64]


def solve_model_mean_field(
    spec: ModelSpec,
    theta: NDArray[np.float64],
    *,
    init: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    tol: float = 1.0e-10,
    max_iter: int = 10_000,
    damping: float = 0.5,
    seed: int | None = None,
) -> MeanFieldState:
    """Solve unrestricted product mean field for ``exp(+H)/Z`` models."""
    params = _split_params(spec, theta)
    n_total = spec.n_visible + spec.n_hidden
    if init is None:
        rng = np.random.default_rng(seed)
        mz = 0.01 * rng.normal(size=n_total)
        mx = np.zeros(n_total, dtype=np.float64)
    else:
        mz, mx = (np.asarray(init[0], dtype=np.float64).copy(), np.asarray(init[1], dtype=np.float64).copy())
    gamma = np.concatenate([params.gamma_v, params.gamma_h])
    converged = False
    residual = np.inf
    for iteration in range(1, max_iter + 1):
        old_mz = mz.copy()
        old_mx = mx.copy()
        fields_v = params.a + params.w @ mz[spec.n_visible :]
        fields_h = params.b + params.w.T @ mz[: spec.n_visible]
        target_mz, target_mx = _single_site_targets(np.concatenate([fields_v, fields_h]), gamma)
        mz = (1.0 - damping) * mz + damping * target_mz
        mx = (1.0 - damping) * mx + damping * target_mx
        residual = float(max(np.max(np.abs(mz - old_mz)), np.max(np.abs(mx - old_mx))))
        if residual < tol:
            converged = True
            break
    entropy = product_entropy(mz, mx)
    energy = product_energy(spec, theta, mz, mx)
    return MeanFieldState(
        mz=mz,
        mx=mx,
        entropy=entropy,
        free_energy=energy + entropy,
        energy=energy,
        iterations=iteration,
        converged=converged,
        residual=residual,
    )


def solve_clamped_mean_field(
    spec: ModelSpec,
    theta: NDArray[np.float64],
    visible_z: NDArray[np.float64],
    *,
    init: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    tol: float = 1.0e-10,
    max_iter: int = 10_000,
    damping: float = 0.5,
    seed: int | None = None,
) -> MeanFieldState:
    """Solve latent product mean field with classical visible spins clamped.

    Classical visible data are computational-basis states, so their data-side
    transverse moments are zero even for the full-transverse QBM.
    """
    params = _split_params(spec, theta)
    n_hidden = spec.n_hidden
    if init is None:
        rng = np.random.default_rng(seed)
        hidden_mz = 0.01 * rng.normal(size=n_hidden)
        hidden_mx = np.zeros(n_hidden, dtype=np.float64)
    else:
        hidden_mz = np.asarray(init[0], dtype=np.float64).copy()
        hidden_mx = np.asarray(init[1], dtype=np.float64).copy()
    converged = False
    residual = np.inf
    for iteration in range(1, max_iter + 1):
        old_mz = hidden_mz.copy()
        old_mx = hidden_mx.copy()
        fields_h = params.b + visible_z @ params.w
        target_mz, target_mx = _single_site_targets(fields_h, params.gamma_h)
        hidden_mz = (1.0 - damping) * hidden_mz + damping * target_mz
        hidden_mx = (1.0 - damping) * hidden_mx + damping * target_mx
        residual = float(max(np.max(np.abs(hidden_mz - old_mz)), np.max(np.abs(hidden_mx - old_mx))))
        if residual < tol:
            converged = True
            break
    mz = np.concatenate([visible_z, hidden_mz])
    mx = np.concatenate([np.zeros(spec.n_visible, dtype=np.float64), hidden_mx])
    entropy = product_entropy(hidden_mz, hidden_mx)
    energy = product_energy(spec, theta, mz, mx)
    return MeanFieldState(
        mz=mz,
        mx=mx,
        entropy=entropy,
        free_energy=energy + entropy,
        energy=energy,
        iterations=iteration,
        converged=converged,
        residual=residual,
    )


def compute_mf_proxy(
    spec: ModelSpec,
    theta: NDArray[np.float64],
    target_probabilities: NDArray[np.float64],
    *,
    coupling: float = 1.0,
    field: float = 0.0,
    longitudinal_field: float = 0.0,
    tol: float = 1.0e-10,
    max_iter: int = 10_000,
    damping: float = 0.5,
    seed: int | None = 0,
    exact: bool = True,
) -> MeanFieldProxy:
    """Compute ``S_MF``, ``L_MF_proxy``, and envelope-gradient diagnostics."""
    probabilities = np.asarray(target_probabilities, dtype=np.float64)
    probabilities = probabilities / probabilities.sum()
    spins_v = z_values(spec.n_visible).astype(np.float64)
    model = solve_model_mean_field(
        spec, theta, tol=tol, max_iter=max_iter, damping=damping, seed=seed
    )
    data_features = np.zeros(len(spec.param_names), dtype=np.float64)
    data_mz = np.zeros(spec.n_visible + spec.n_hidden, dtype=np.float64)
    data_mx = np.zeros_like(data_mz)
    clamp_free_energy = 0.0
    clamp_energy = 0.0
    hidden_entropy = 0.0
    clamp_iterations = []
    clamp_converged = []
    for state_index, (probability, visible_z) in enumerate(zip(probabilities, spins_v, strict=True)):
        if probability == 0.0:
            continue
        clamped = solve_clamped_mean_field(
            spec,
            theta,
            visible_z,
            tol=tol,
            max_iter=max_iter,
            damping=damping,
            seed=None if seed is None else seed + 10_000 + state_index,
        )
        features = product_features(spec, clamped.mz, clamped.mx)
        data_features += probability * features
        data_mz += probability * clamped.mz
        data_mx += probability * clamped.mx
        clamp_free_energy += probability * clamped.free_energy
        clamp_energy += probability * clamped.energy
        hidden_entropy += probability * clamped.entropy
        clamp_iterations.append(clamped.iterations)
        clamp_converged.append(clamped.converged)
    model_features = product_features(spec, model.mz, model.mx)
    gradient = data_features - model_features
    s_data = entropy_from_probabilities(probabilities)
    s_mf = model.free_energy - clamp_free_energy - s_data
    l_mf_proxy = -s_mf - s_data
    # Equivalent visible-configuration expression, useful for catching entropy
    # shift mistakes: average A_clamp_MF - A_model_MF.
    l_mf_visible_form = clamp_free_energy - model.free_energy
    exact_lq = np.nan
    exact_projective = np.nan
    exact_relative_entropy = np.nan
    if exact:
        eta = diagonal_density(probabilities)
        exact_lq = qbm_log_likelihood(theta, spec.terms, eta, spec.dims)
        rho_v = visible_marginal(theta, spec.terms, spec.dims)
        diag = np.maximum(np.real(np.diag(rho_v)), 1.0e-300)
        exact_projective = float(probabilities @ np.log(diag))
        exact_relative_entropy = -s_data - exact_lq
    visible_observables = visible_tfim_observables(
        model.mz[: spec.n_visible],
        model.mx[: spec.n_visible],
        coupling=coupling,
        field=field,
        longitudinal_field=longitudinal_field,
    )
    metrics = {
        "S_MF": float(s_mf),
        "S_data": float(s_data),
        "L_MF_proxy": float(l_mf_proxy),
        "L_MF_dropconst": float(-s_mf),
        "L_MF_visible_form": float(l_mf_visible_form),
        "mf_proxy_identity_error": float(l_mf_proxy - (-s_mf - s_data)),
        "mf_visible_form_error": float(l_mf_proxy - l_mf_visible_form),
        "A_model_MF": float(model.free_energy),
        "average_A_clamp_MF": float(clamp_free_energy),
        "energy_model_MF": float(model.energy),
        "energy_data_MF": float(clamp_energy),
        "entropy_model_MF": float(model.entropy),
        "entropy_data_MF_full": float(s_data + hidden_entropy),
        "entropy_data_hidden_avg": float(hidden_entropy),
        "exact_L_q": float(exact_lq),
        "exact_projective_L": float(exact_projective),
        "exact_relative_entropy": float(exact_relative_entropy),
        "exact_minus_L_MF_proxy": float(exact_lq - l_mf_proxy) if np.isfinite(exact_lq) else np.nan,
        "gradient_norm": float(np.linalg.norm(gradient)),
        "fixed_point_iterations_model": float(model.iterations),
        "fixed_point_converged_model": float(model.converged),
        "fixed_point_residual_model": float(model.residual),
        "average_fixed_point_iterations_clamped": float(np.mean(clamp_iterations)),
        "fraction_clamped_converged": float(np.mean(clamp_converged)),
    }
    metrics.update(visible_observables)
    return MeanFieldProxy(
        metrics=metrics,
        gradient=gradient,
        model_state=model,
        data_mz=data_mz,
        data_mx=data_mx,
    )


def train_mean_field_model(
    spec: ModelSpec,
    target_probabilities: NDArray[np.float64],
    *,
    coupling: float = 1.0,
    field: float = 0.0,
    epochs: int = 120,
    lr: float = 0.03,
    seed: int = 0,
    theta_scale: float = 0.01,
    tol: float = 1.0e-10,
    max_iter: int = 10_000,
    damping: float = 0.5,
    exact: bool = True,
) -> tuple[NDArray[np.float64], list[dict[str, float]], NDArray[np.float64]]:
    """Small full-batch Adam ascent on ``L_MF_proxy``."""
    rng = np.random.default_rng(seed)
    theta = theta_scale * rng.normal(size=len(spec.param_names))
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    beta1 = 0.9
    beta2 = 0.999
    eps = 1.0e-8
    metrics: list[dict[str, float]] = []
    history: list[NDArray[np.float64]] = []
    for epoch in range(epochs + 1):
        history.append(theta.copy())
        proxy = compute_mf_proxy(
            spec,
            theta,
            target_probabilities,
            coupling=coupling,
            field=field,
            tol=tol,
            max_iter=max_iter,
            damping=damping,
            seed=seed + epoch,
            exact=exact,
        )
        row = {"epoch": float(epoch), "model_type": spec.name}
        row.update(proxy.metrics)
        metrics.append(row)
        if epoch == epochs:
            break
        gradient = proxy.gradient
        m = beta1 * m + (1.0 - beta1) * gradient
        v = beta2 * v + (1.0 - beta2) * gradient * gradient
        m_hat = m / (1.0 - beta1 ** (epoch + 1))
        v_hat = v / (1.0 - beta2 ** (epoch + 1))
        theta = theta + lr * m_hat / (np.sqrt(v_hat) + eps)
    return theta, metrics, np.asarray(history)


def exact_log_partition(
    spec: ModelSpec, theta: NDArray[np.float64], *, convention: str = "+H"
) -> float:
    """Exact ``log Tr exp(H)`` for small-system variational checks."""
    hamiltonian = qbm_hamiltonian(theta, spec.terms, convention=convention)
    evals = np.linalg.eigvalsh(0.5 * (hamiltonian + hamiltonian.conj().T))
    return float(np.logaddexp.reduce(evals))


def finite_difference_mf_gradient(
    spec: ModelSpec,
    theta: NDArray[np.float64],
    target_probabilities: NDArray[np.float64],
    *,
    indices: Iterable[int] | None = None,
    eps: float = 1.0e-6,
) -> NDArray[np.float64]:
    """Central finite differences of the optimized ``L_MF_proxy`` scalar."""
    check_indices = list(range(theta.size)) if indices is None else list(indices)
    fd = np.zeros(theta.size, dtype=np.float64)
    for index in check_indices:
        step = np.zeros_like(theta)
        step[index] = eps
        plus = compute_mf_proxy(spec, theta + step, target_probabilities).metrics["L_MF_proxy"]
        minus = compute_mf_proxy(spec, theta - step, target_probabilities).metrics["L_MF_proxy"]
        fd[index] = (plus - minus) / (2.0 * eps)
    return fd


def model_importance_diagnostics(
    spec: ModelSpec,
    theta: NDArray[np.float64],
    mf_state: MeanFieldState,
    *,
    num_samples: int = 20_000,
    seed: int = 0,
    eps: float = 1.0e-12,
) -> list[ImportanceDiagnostic]:
    """Estimate exact diagonal model observables using the MF product proposal."""
    rng = np.random.default_rng(seed)
    n_total = spec.n_visible + spec.n_hidden
    exact_p = exact_z_diagonal_distribution(spec, theta)
    spins = z_values(n_total).astype(np.float64)
    samples = _sample_product(mf_state.mz, num_samples, rng)
    sample_indices = _spin_indices(samples)
    q = product_probabilities(mf_state.mz)
    weights = exact_p[sample_indices] / np.maximum(q[sample_indices], eps)
    return _diagnostics_from_samples(
        observables=_model_observables(spec, theta, spins),
        exact_probabilities=exact_p,
        proposal_probabilities=q,
        sample_indices=sample_indices,
        weights=weights,
        mf_values={
            "Z_0": mf_state.mz[0],
            "Z_0_Z_1": mf_state.mz[0] * mf_state.mz[1] if n_total > 1 else mf_state.mz[0],
            "diagonal_energy": _diagonal_product_energy(spec, theta, mf_state.mz),
        },
        proposal_type="model",
    )


def clamped_importance_diagnostics(
    spec: ModelSpec,
    theta: NDArray[np.float64],
    visible_z: NDArray[np.float64],
    clamped_state: MeanFieldState,
    *,
    num_samples: int = 20_000,
    seed: int = 0,
    eps: float = 1.0e-12,
) -> list[ImportanceDiagnostic]:
    """Estimate exact hidden conditional diagonal observables for one clamp."""
    rng = np.random.default_rng(seed)
    hidden_mz = clamped_state.mz[spec.n_visible :]
    exact_p = exact_hidden_conditional_z_distribution(spec, theta, visible_z)
    hidden_spins = z_values(spec.n_hidden).astype(np.float64)
    samples = _sample_product(hidden_mz, num_samples, rng)
    sample_indices = _spin_indices(samples)
    q = product_probabilities(hidden_mz)
    weights = exact_p[sample_indices] / np.maximum(q[sample_indices], eps)
    obs = {
        "H_0": hidden_spins[:, 0],
        "V_0_H_0": visible_z[0] * hidden_spins[:, 0],
    }
    if spec.n_hidden > 1:
        obs["H_0_H_1"] = hidden_spins[:, 0] * hidden_spins[:, 1]
    mf_values = {
        "H_0": hidden_mz[0],
        "V_0_H_0": visible_z[0] * hidden_mz[0],
    }
    if spec.n_hidden > 1:
        mf_values["H_0_H_1"] = hidden_mz[0] * hidden_mz[1]
    return _diagnostics_from_samples(
        observables=obs,
        exact_probabilities=exact_p,
        proposal_probabilities=q,
        sample_indices=sample_indices,
        weights=weights,
        mf_values=mf_values,
        proposal_type="clamped",
    )


def product_features(
    spec: ModelSpec, mz: NDArray[np.float64], mx: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Product-state expectations in the existing parameter order."""
    values = []
    for name in spec.param_names:
        if name.startswith("a_v"):
            values.append(mz[int(name[3:])])
        elif name.startswith("b_h"):
            values.append(mz[spec.n_visible + int(name[3:])])
        elif name.startswith("W_v"):
            left, right = name.split("_h")
            i = int(left[3:])
            j = int(right)
            values.append(mz[i] * mz[spec.n_visible + j])
        elif name.startswith("Gamma_v"):
            values.append(mx[int(name[7:])])
        elif name.startswith("Gamma_h"):
            values.append(mx[spec.n_visible + int(name[7:])])
        else:
            raise ValueError(f"unknown parameter name {name!r}")
    return np.asarray(values, dtype=np.float64)


def product_energy(
    spec: ModelSpec,
    theta: NDArray[np.float64],
    mz: NDArray[np.float64],
    mx: NDArray[np.float64],
) -> float:
    """Return ``<H_theta>`` in a product state."""
    return float(theta @ product_features(spec, mz, mx))


def visible_tfim_observables(
    visible_mz: NDArray[np.float64],
    visible_mx: NDArray[np.float64],
    *,
    coupling: float,
    field: float,
    longitudinal_field: float = 0.0,
) -> dict[str, float]:
    """Visible product-state observables matching the exact training metrics."""
    zz = visible_mz[:-1] * visible_mz[1:]
    diagonal = -coupling * float(np.sum(zz))
    longitudinal = -longitudinal_field * float(np.sum(visible_mz))
    transverse = -field * float(np.sum(visible_mx))
    observables: dict[str, float] = {
        "tfim_energy_model": diagonal + longitudinal + transverse,
        "tfim_energy_diagonal_part": diagonal,
        "tfim_energy_longitudinal_part": longitudinal,
        "tfim_energy_transverse_part": transverse,
        "x_magnetization_model": float(np.mean(visible_mx)),
        "z_magnetization_model": float(np.mean(np.abs(visible_mz))),
        "zz_nearest_model": float(np.mean(zz)) if zz.size else np.nan,
    }
    for index, value in enumerate(visible_mz):
        observables[f"z_expectation_v{index}_model"] = float(value)
    for index, value in enumerate(visible_mx):
        observables[f"x_expectation_v{index}_model"] = float(value)
    for index, value in enumerate(zz):
        observables[f"zz_nearest_v{index}_v{index + 1}_model"] = float(value)
    return observables


def product_entropy(mz: NDArray[np.float64], mx: NDArray[np.float64] | None = None) -> float:
    """Additive one-qubit entropy for Bloch vectors in the X-Z plane."""
    if mx is None:
        mx = np.zeros_like(mz)
    radii = np.sqrt(mz * mz + mx * mx)
    radii = np.clip(radii, 0.0, 1.0 - 1.0e-15)
    plus = 0.5 * (1.0 + radii)
    minus = 0.5 * (1.0 - radii)
    return float(-np.sum(_xlogx(plus) + _xlogx(minus)))


def entropy_from_probabilities(probabilities: NDArray[np.float64]) -> float:
    """Shannon/von-Neumann entropy for diagonal visible data."""
    p = np.asarray(probabilities, dtype=np.float64)
    p = p[p > 0.0]
    return float(-np.sum(p * np.log(p)))


def exact_z_diagonal_distribution(
    spec: ModelSpec, theta: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Born distribution over all visible-hidden computational basis states."""
    rho_num = expm(qbm_hamiltonian(theta, spec.terms))
    diagonal = np.maximum(np.real(np.diag(rho_num)), 0.0)
    return diagonal / diagonal.sum()


def exact_hidden_conditional_z_distribution(
    spec: ModelSpec, theta: NDArray[np.float64], visible_z: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Exact diagonal hidden conditional for a fixed visible Z-basis state."""
    joint = exact_z_diagonal_distribution(spec, theta)
    visible_index = _spin_indices(np.asarray([visible_z], dtype=np.float64))[0]
    hidden_prob = np.zeros(1 << spec.n_hidden, dtype=np.float64)
    for hidden_index in range(1 << spec.n_hidden):
        full_index = visible_index | (hidden_index << spec.n_visible)
        hidden_prob[hidden_index] = joint[full_index]
    return hidden_prob / hidden_prob.sum()


def product_probabilities(mz: NDArray[np.float64]) -> NDArray[np.float64]:
    """Enumerate the Z-basis product proposal induced by ``mz``."""
    spins = z_values(len(mz)).astype(np.float64)
    probs = np.prod(0.5 * (1.0 + spins * mz[None, :]), axis=1)
    probs = np.maximum(probs, 0.0)
    return probs / probs.sum()


def _split_params(spec: ModelSpec, theta: NDArray[np.float64]) -> _Params:
    a = np.zeros(spec.n_visible, dtype=np.float64)
    b = np.zeros(spec.n_hidden, dtype=np.float64)
    w = np.zeros((spec.n_visible, spec.n_hidden), dtype=np.float64)
    gamma_v = np.zeros(spec.n_visible, dtype=np.float64)
    gamma_h = np.zeros(spec.n_hidden, dtype=np.float64)
    for name, value in zip(spec.param_names, theta, strict=True):
        if name.startswith("a_v"):
            a[int(name[3:])] = value
        elif name.startswith("b_h"):
            b[int(name[3:])] = value
        elif name.startswith("W_v"):
            left, right = name.split("_h")
            w[int(left[3:]), int(right)] = value
        elif name.startswith("Gamma_v"):
            gamma_v[int(name[7:])] = value
        elif name.startswith("Gamma_h"):
            gamma_h[int(name[7:])] = value
        else:
            raise ValueError(f"unknown parameter name {name!r}")
    return _Params(a=a, b=b, w=w, gamma_v=gamma_v, gamma_h=gamma_h)


def _single_site_targets(
    z_field: NDArray[np.float64], x_field: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    radius = np.sqrt(z_field * z_field + x_field * x_field)
    scale = np.divide(
        np.tanh(radius),
        radius,
        out=np.ones_like(radius),
        where=radius > 1.0e-12,
    )
    return scale * z_field, scale * x_field


def _xlogx(values: NDArray[np.float64]) -> NDArray[np.float64]:
    safe = np.maximum(values, 1.0e-300)
    return values * np.log(safe)


def _sample_product(
    mz: NDArray[np.float64], num_samples: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    p_plus = 0.5 * (1.0 + mz)
    bits_plus = rng.random((num_samples, mz.size)) < p_plus[None, :]
    return np.where(bits_plus, 1.0, -1.0)


def _spin_indices(spins: NDArray[np.float64]) -> NDArray[np.int64]:
    bits = (np.asarray(spins) < 0.0).astype(np.int64)
    return np.sum(bits << np.arange(bits.shape[1]), axis=1)


def _model_observables(
    spec: ModelSpec, theta: NDArray[np.float64], spins: NDArray[np.float64]
) -> dict[str, NDArray[np.float64]]:
    obs = {"Z_0": spins[:, 0]}
    obs["Z_0_Z_1"] = spins[:, 0] * spins[:, 1] if spins.shape[1] > 1 else spins[:, 0]
    diagonal = np.zeros(spins.shape[0], dtype=np.float64)
    for name, value in zip(spec.param_names, theta, strict=True):
        if name.startswith("a_v"):
            diagonal += value * spins[:, int(name[3:])]
        elif name.startswith("b_h"):
            diagonal += value * spins[:, spec.n_visible + int(name[3:])]
        elif name.startswith("W_v"):
            left, right = name.split("_h")
            i = int(left[3:])
            j = spec.n_visible + int(right)
            diagonal += value * spins[:, i] * spins[:, j]
    obs["diagonal_energy"] = diagonal
    return obs


def _diagonal_product_energy(
    spec: ModelSpec, theta: NDArray[np.float64], mz: NDArray[np.float64]
) -> float:
    energy = 0.0
    for name, value in zip(spec.param_names, theta, strict=True):
        if name.startswith("a_v"):
            energy += value * mz[int(name[3:])]
        elif name.startswith("b_h"):
            energy += value * mz[spec.n_visible + int(name[3:])]
        elif name.startswith("W_v"):
            left, right = name.split("_h")
            energy += value * mz[int(left[3:])] * mz[spec.n_visible + int(right)]
    return float(energy)


def _diagnostics_from_samples(
    *,
    observables: dict[str, NDArray[np.float64]],
    exact_probabilities: NDArray[np.float64],
    proposal_probabilities: NDArray[np.float64],
    sample_indices: NDArray[np.int64],
    weights: NDArray[np.float64],
    mf_values: dict[str, float],
    proposal_type: str,
) -> list[ImportanceDiagnostic]:
    del proposal_probabilities
    weight_sum = float(np.sum(weights))
    ess = weight_sum * weight_sum / float(np.sum(weights * weights))
    diagnostics = []
    norm_weights = weights / weight_sum
    for name, values in observables.items():
        sample_values = values[sample_indices]
        estimate = float(np.sum(norm_weights * sample_values))
        exact = float(exact_probabilities @ values)
        variance = float(np.sum(norm_weights * (sample_values - estimate) ** 2))
        stderr = float(np.sqrt(max(variance, 0.0) / max(ess, 1.0)))
        diagnostics.append(
            ImportanceDiagnostic(
                observable=name,
                exact_value=exact,
                mf_deterministic_value=float(mf_values[name]),
                is_estimate=estimate,
                is_standard_error=stderr,
                ess=float(ess),
                num_samples=int(sample_indices.size),
                proposal_type=proposal_type,
            )
        )
    return diagnostics
