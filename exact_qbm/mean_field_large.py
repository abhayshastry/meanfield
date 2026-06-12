"""Large-scale sample-based mean-field training.

This module keeps the exact package conventions (spins are +/-1 and
``rho = exp(+H) / Z``) but avoids probability vectors, dense Hamiltonians, and
density matrices.  Data-side expectations are minibatch averages over visible
Z-basis samples.  The solver is intentionally approximate: it uses warm-started
fixed-point inference with a relaxed stopping tolerance and reports residuals
so callers can judge whether the approximation is good enough for the current
batch.
"""

from dataclasses import dataclass

from scipy.optimize import minimize

import numpy as np
from numpy.typing import NDArray


MODELS = {"rbm", "qbm_latent_transverse", "qbm_all_transverse"}


@dataclass(frozen=True)
class LargeMFParams:
    """Restricted visible-hidden Ising parameters with optional X fields."""

    model: str
    visible_bias: NDArray[np.float64]
    hidden_bias: NDArray[np.float64]
    weights: NDArray[np.float64]
    gamma_visible: NDArray[np.float64]
    gamma_hidden: NDArray[np.float64]


@dataclass(frozen=True)
class LargeMFState:
    mz_visible: NDArray[np.float64]
    mz_hidden: NDArray[np.float64]
    mx_visible: NDArray[np.float64]
    mx_hidden: NDArray[np.float64]
    entropy: float
    energy: float
    free_energy: float
    iterations: int
    converged: bool
    residual: float


@dataclass(frozen=True)
class LargeMFTrainResult:
    params: LargeMFParams
    metrics: list[dict[str, float]]
    theta_history: NDArray[np.float64]


@dataclass(frozen=True)
class ProxyEval:
    metrics: dict[str, float]
    state: LargeMFState


def init_params(
    model: str,
    n_visible: int,
    n_hidden: int,
    *,
    seed: int,
    theta_scale: float,
    gamma_scale: float,
    gamma_mean: float = 0.1,
) -> LargeMFParams:
    """Initialize parameters in the same order/convention as the small code."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    rng = np.random.default_rng(seed)
    gamma_visible = np.zeros(n_visible, dtype=np.float64)
    gamma_hidden = np.zeros(n_hidden, dtype=np.float64)
    if model == "qbm_all_transverse":
        gamma_visible = gamma_mean + gamma_scale * rng.normal(size=n_visible)
        gamma_hidden = gamma_mean + gamma_scale * rng.normal(size=n_hidden)
    elif model == "qbm_latent_transverse":
        gamma_hidden = gamma_mean + gamma_scale * rng.normal(size=n_hidden)
    return LargeMFParams(
        model=model,
        visible_bias=theta_scale * rng.normal(size=n_visible),
        hidden_bias=theta_scale * rng.normal(size=n_hidden),
        weights=theta_scale * rng.normal(size=(n_visible, n_hidden)),
        gamma_visible=gamma_visible,
        gamma_hidden=gamma_hidden,
    )


def param_names(model: str, n_visible: int, n_hidden: int) -> list[str]:
    names = [f"a_v{i}" for i in range(n_visible)]
    names += [f"b_h{j}" for j in range(n_hidden)]
    names += [f"W_v{i}_h{j}" for i in range(n_visible) for j in range(n_hidden)]
    if model == "qbm_all_transverse":
        names += [f"Gamma_v{i}" for i in range(n_visible)]
    if model in {"qbm_all_transverse", "qbm_latent_transverse"}:
        names += [f"Gamma_h{j}" for j in range(n_hidden)]
    return names


def flatten_params(params: LargeMFParams) -> NDArray[np.float64]:
    pieces = [
        params.visible_bias,
        params.hidden_bias,
        params.weights.reshape(-1),
    ]
    if params.model == "qbm_all_transverse":
        pieces.append(params.gamma_visible)
    if params.model in {"qbm_all_transverse", "qbm_latent_transverse"}:
        pieces.append(params.gamma_hidden)
    return np.concatenate(pieces)


def unflatten_params(
    model: str, theta: NDArray[np.float64], n_visible: int, n_hidden: int
) -> LargeMFParams:
    cursor = 0
    visible_bias = theta[cursor : cursor + n_visible]
    cursor += n_visible
    hidden_bias = theta[cursor : cursor + n_hidden]
    cursor += n_hidden
    weights = theta[cursor : cursor + n_visible * n_hidden].reshape(n_visible, n_hidden)
    cursor += n_visible * n_hidden
    gamma_visible = np.zeros(n_visible, dtype=np.float64)
    gamma_hidden = np.zeros(n_hidden, dtype=np.float64)
    if model == "qbm_all_transverse":
        gamma_visible = theta[cursor : cursor + n_visible]
        cursor += n_visible
    if model in {"qbm_all_transverse", "qbm_latent_transverse"}:
        gamma_hidden = theta[cursor : cursor + n_hidden]
    return LargeMFParams(
        model=model,
        visible_bias=visible_bias.copy(),
        hidden_bias=hidden_bias.copy(),
        weights=weights.copy(),
        gamma_visible=gamma_visible.copy(),
        gamma_hidden=gamma_hidden.copy(),
    )


def solve_model_mean_field_large(
    params: LargeMFParams,
    *,
    tol: float = 1.0e-6,
    max_iter: int = 250,
    damping: float = 0.7,
    init: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    seed: int = 0,
) -> LargeMFState:
    """Solve unrestricted product mean field in O(NH) per iteration.

    The iteration stops when the max change in any Z/X moment is below ``tol``
    or when ``max_iter`` is reached.  Reaching ``max_iter`` is treated as
    approximate inference, not a hard failure.
    """
    rng = np.random.default_rng(seed)
    n_visible, n_hidden = params.weights.shape
    if init is None:
        mz_visible = 0.01 * rng.normal(size=n_visible)
        mz_hidden = 0.01 * rng.normal(size=n_hidden)
    else:
        mz_visible = init[0].copy()
        mz_hidden = init[1].copy()
    mx_visible = np.zeros(n_visible, dtype=np.float64)
    mx_hidden = np.zeros(n_hidden, dtype=np.float64)
    residual = np.inf
    converged = False
    for iteration in range(1, max_iter + 1):
        old_v = mz_visible.copy()
        old_h = mz_hidden.copy()
        old_xv = mx_visible.copy()
        old_xh = mx_hidden.copy()
        field_v = params.visible_bias + params.weights @ mz_hidden
        field_h = params.hidden_bias + params.weights.T @ mz_visible
        target_v, target_xv = _single_site_targets(field_v, params.gamma_visible)
        target_h, target_xh = _single_site_targets(field_h, params.gamma_hidden)
        mz_visible = (1.0 - damping) * mz_visible + damping * target_v
        mz_hidden = (1.0 - damping) * mz_hidden + damping * target_h
        mx_visible = (1.0 - damping) * mx_visible + damping * target_xv
        mx_hidden = (1.0 - damping) * mx_hidden + damping * target_xh
        residual = float(
            max(
                np.max(np.abs(mz_visible - old_v)),
                np.max(np.abs(mz_hidden - old_h)),
                np.max(np.abs(mx_visible - old_xv)),
                np.max(np.abs(mx_hidden - old_xh)),
            )
        )
        if residual < tol:
            converged = True
            break
    entropy = product_entropy(
        np.concatenate([mz_visible, mz_hidden]),
        np.concatenate([mx_visible, mx_hidden]),
    )
    energy = product_energy(params, mz_visible, mz_hidden, mx_visible, mx_hidden)
    return LargeMFState(
        mz_visible=mz_visible,
        mz_hidden=mz_hidden,
        mx_visible=mx_visible,
        mx_hidden=mx_hidden,
        entropy=entropy,
        energy=energy,
        free_energy=energy + entropy,
        iterations=iteration,
        converged=converged,
        residual=residual,
    )


def clamped_hidden_moments(
    params: LargeMFParams, visible_spins: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return hidden Z/X moments, fields, and entropies for a batch."""
    fields = params.hidden_bias[None, :] + visible_spins @ params.weights
    mz_hidden, mx_hidden = _single_site_targets(fields, params.gamma_hidden[None, :])
    entropy = site_entropy(mz_hidden, mx_hidden)
    return mz_hidden, mx_hidden, fields, entropy


def minibatch_proxy_and_gradient(
    params: LargeMFParams,
    visible_spins: NDArray[np.float64],
    *,
    coupling: float,
    field: float,
    longitudinal_field: float,
    fp_tol: float,
    fp_max_iter: int,
    fp_damping: float,
    seed: int,
    model_init: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> tuple[dict[str, float], NDArray[np.float64], LargeMFState]:
    """Compute a stochastic MF proxy gradient from one visible minibatch."""
    batch = visible_spins.astype(np.float64, copy=False)
    model_state = solve_model_mean_field_large(
        params,
        tol=fp_tol,
        max_iter=fp_max_iter,
        damping=fp_damping,
        init=model_init,
        seed=seed,
    )
    hidden_z, hidden_x, _fields, hidden_entropy = clamped_hidden_moments(params, batch)
    bsz = batch.shape[0]

    data_visible = np.mean(batch, axis=0)
    data_hidden = np.mean(hidden_z, axis=0)
    data_weights = batch.T @ hidden_z / bsz
    data_gamma_visible = np.zeros_like(params.gamma_visible)
    data_gamma_hidden = np.mean(hidden_x, axis=0)

    model_weights = np.outer(model_state.mz_visible, model_state.mz_hidden)
    gradient_pieces = [
        data_visible - model_state.mz_visible,
        data_hidden - model_state.mz_hidden,
        (data_weights - model_weights).reshape(-1),
    ]
    if params.model == "qbm_all_transverse":
        gradient_pieces.append(data_gamma_visible - model_state.mx_visible)
    if params.model in {"qbm_all_transverse", "qbm_latent_transverse"}:
        gradient_pieces.append(data_gamma_hidden - model_state.mx_hidden)
    gradient = np.concatenate(gradient_pieces)

    clamp_energy = (
        batch @ params.visible_bias
        + hidden_z @ params.hidden_bias
        + np.sum((batch @ params.weights) * hidden_z, axis=1)
        + hidden_x @ params.gamma_hidden
    )
    avg_clamp_free_energy = float(np.mean(clamp_energy + np.sum(hidden_entropy, axis=1)))
    l_mf_dropdata = avg_clamp_free_energy - model_state.free_energy
    observables = visible_tfim_observables(
        model_state.mz_visible,
        model_state.mx_visible,
        coupling=coupling,
        field=field,
        longitudinal_field=longitudinal_field,
    )
    metrics = {
        "L_MF_dropdata": float(l_mf_dropdata),
        "A_model_MF": float(model_state.free_energy),
        "average_A_clamp_MF_batch": avg_clamp_free_energy,
        "energy_model_MF": float(model_state.energy),
        "entropy_model_MF": float(model_state.entropy),
        "entropy_data_hidden_avg_batch": float(np.mean(np.sum(hidden_entropy, axis=1))),
        "gradient_norm": float(np.linalg.norm(gradient)),
        "max_abs_gradient": float(np.max(np.abs(gradient))),
        "fixed_point_iterations_model": float(model_state.iterations),
        "fixed_point_converged_model": float(model_state.converged),
        "fixed_point_residual_model": float(model_state.residual),
    }
    metrics.update(observables)
    return metrics, gradient, model_state


def evaluate_proxy(
    theta: NDArray[np.float64],
    visible_spins: NDArray[np.float64],
    *,
    model: str,
    n_hidden: int,
    coupling: float,
    field: float,
    longitudinal_field: float,
    fp_tol: float,
    fp_max_iter: int,
    fp_damping: float,
    seed: int,
) -> ProxyEval:
    """Deterministically evaluate the MF proxy on a fixed visible batch."""
    n_visible = visible_spins.shape[1]
    params = unflatten_params(model, theta, n_visible, n_hidden)
    metrics, _gradient, state = minibatch_proxy_and_gradient(
        params,
        visible_spins,
        coupling=coupling,
        field=field,
        longitudinal_field=longitudinal_field,
        fp_tol=fp_tol,
        fp_max_iter=fp_max_iter,
        fp_damping=fp_damping,
        seed=seed,
        model_init=None,
    )
    return ProxyEval(metrics=metrics, state=state)


def minimize_lbfgs(
    theta0: NDArray[np.float64],
    samples_spins: NDArray[np.float64],
    *,
    model: str,
    n_hidden: int,
    coupling: float,
    field: float,
    longitudinal_field: float,
    fp_tol: float,
    fp_max_iter: int,
    fp_damping: float,
    seed: int,
    maxiter: int,
    gtol: float,
    ftol: float,
) -> tuple[NDArray[np.float64], dict[str, float], LargeMFState, dict[str, float]]:
    """Optional full-batch L-BFGS polishing for moderate-sized problems."""
    samples = samples_spins.astype(np.float64, copy=False)
    n_visible = samples.shape[1]
    last_state: LargeMFState | None = None
    last_metrics: dict[str, float] | None = None

    def objective(theta_vec: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        nonlocal last_state, last_metrics
        params = unflatten_params(model, theta_vec, n_visible, n_hidden)
        init = None
        if last_state is not None:
            init = (last_state.mz_visible, last_state.mz_hidden)
        metrics, gradient, model_state = minibatch_proxy_and_gradient(
            params,
            samples,
            coupling=coupling,
            field=field,
            longitudinal_field=longitudinal_field,
            fp_tol=fp_tol,
            fp_max_iter=fp_max_iter,
            fp_damping=fp_damping,
            seed=seed,
            model_init=init,
        )
        last_state = model_state
        last_metrics = metrics
        return -metrics["L_MF_dropdata"], -gradient

    result = minimize(
        objective,
        theta0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "gtol": gtol, "ftol": ftol},
    )
    theta = np.asarray(result.x, dtype=np.float64)
    params = unflatten_params(model, theta, n_visible, n_hidden)
    init = None if last_state is None else (last_state.mz_visible, last_state.mz_hidden)
    metrics, gradient, model_state = minibatch_proxy_and_gradient(
        params,
        samples,
        coupling=coupling,
        field=field,
        longitudinal_field=longitudinal_field,
        fp_tol=fp_tol,
        fp_max_iter=fp_max_iter,
        fp_damping=fp_damping,
        seed=seed,
        model_init=init,
    )
    metrics = {
        **metrics,
        "lbfgs_success": float(result.success),
        "lbfgs_status": float(result.status),
        "lbfgs_nit": float(result.nit),
        "lbfgs_nfev": float(result.nfev),
        "lbfgs_final_objective": float(result.fun),
        "lbfgs_gradient_norm": float(np.linalg.norm(gradient)),
        "lbfgs_optimizer_result_flag": float(result.success),
    }
    return theta, metrics, model_state, {
        "success": float(result.success),
        "status": float(result.status),
        "nit": float(result.nit),
        "nfev": float(result.nfev),
    }


def train_large_mean_field(
    samples_spins: NDArray[np.float64],
    *,
    model: str,
    n_hidden: int,
    coupling: float,
    field: float,
    longitudinal_field: float = 0.0,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    theta_scale: float,
    gamma_scale: float,
    gamma_mean: float = 0.1,
    weight_decay: float = 1.0e-4,
    stop_ma_window: int = 10,
    stop_patience: int = 12,
    stop_min_delta: float = 1.0e-4,
    stop_min_epochs: int = 20,
    monitor_size: int = 4096,
    polish_lbfgs: bool = False,
    lbfgs_maxiter: int = 50,
    lbfgs_gtol: float = 1.0e-6,
    lbfgs_ftol: float = 1.0e-9,
    fp_tol: float = 1.0e-6,
    fp_max_iter: int = 500,
    fp_damping: float = 0.7,
    enforce_monitor_ascent: bool = True,
    ascent_line_search_trials: int = 8,
    ascent_shrink: float = 0.5,
    ascent_min_delta: float = 0.0,
    audit_fp_tol: float | None = None,
    audit_fp_max_iter: int | None = None,
    audit_fp_damping: float | None = None,
) -> LargeMFTrainResult:
    """Train with minibatch AdamW proposals using only visible samples.

    When ``enforce_monitor_ascent`` is true, each AdamW proposal is accepted
    only if a backtracked step improves ``L_MF_dropdata`` on the fixed monitor
    subset under the audit fixed-point settings.
    """
    rng = np.random.default_rng(seed)
    samples = samples_spins.astype(np.float64, copy=False)
    n_visible = samples.shape[1]
    params = init_params(
        model,
        n_visible,
        n_hidden,
        seed=seed,
        theta_scale=theta_scale,
        gamma_scale=gamma_scale,
        gamma_mean=gamma_mean,
    )
    theta = flatten_params(params)
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    beta1 = 0.9
    beta2 = 0.999
    eps = 1.0e-8
    steps_per_epoch = max(1, int(np.ceil(samples.shape[0] / batch_size)))
    metrics: list[dict[str, float]] = []
    theta_history = []
    step = 0
    model_init: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
    proxy_history: list[float] = []
    fp_total = 0
    fp_converged = 0
    fp_residual_sum = 0.0
    fp_iterations_sum = 0.0
    best_ma = -np.inf
    stale_epochs = 0
    monitor_size = min(int(monitor_size), samples.shape[0])
    monitor_indices = rng.choice(samples.shape[0], size=monitor_size, replace=False)
    monitor_samples = samples[monitor_indices]
    audit_fp_tol = fp_tol if audit_fp_tol is None else audit_fp_tol
    audit_fp_max_iter = fp_max_iter if audit_fp_max_iter is None else audit_fp_max_iter
    audit_fp_damping = fp_damping if audit_fp_damping is None else audit_fp_damping
    accepted_steps_total = 0
    rejected_steps_total = 0
    line_search_trials_total = 0
    current_monitor_proxy: float | None = None
    current_monitor_state: LargeMFState | None = None
    audit_seed = seed + 1_000_000
    for epoch in range(epochs + 1):
        theta_history.append(theta.copy())
        params = unflatten_params(model, theta, n_visible, n_hidden)
        row, gradient, model_state = minibatch_proxy_and_gradient(
            params,
            monitor_samples,
            coupling=coupling,
            field=field,
            longitudinal_field=longitudinal_field,
            fp_tol=fp_tol,
            fp_max_iter=fp_max_iter,
            fp_damping=fp_damping,
            seed=seed + epoch,
            model_init=model_init,
        )
        model_init = (model_state.mz_visible, model_state.mz_hidden)
        fp_total += 1
        fp_converged += int(model_state.converged)
        fp_residual_sum += float(model_state.residual)
        fp_iterations_sum += float(model_state.iterations)
        if enforce_monitor_ascent:
            audit_eval = evaluate_proxy(
                theta,
                monitor_samples,
                model=model,
                n_hidden=n_hidden,
                coupling=coupling,
                field=field,
                longitudinal_field=longitudinal_field,
                fp_tol=audit_fp_tol,
                fp_max_iter=audit_fp_max_iter,
                fp_damping=audit_fp_damping,
                seed=audit_seed,
            )
            current_monitor_proxy = float(audit_eval.metrics["L_MF_dropdata"])
            current_monitor_state = audit_eval.state
            proxy_for_stopping = current_monitor_proxy
            row["L_MF_dropdata_monitor_audit"] = current_monitor_proxy
            row["fixed_point_converged_monitor_audit"] = float(audit_eval.state.converged)
            row["fixed_point_residual_monitor_audit"] = float(audit_eval.state.residual)
            row["fixed_point_iterations_monitor_audit"] = float(audit_eval.state.iterations)
        else:
            proxy_for_stopping = float(row["L_MF_dropdata"])
        proxy_history.append(proxy_for_stopping)
        window = min(stop_ma_window, len(proxy_history))
        moving_average = float(np.mean(proxy_history[-window:]))
        row = {
            "epoch": float(epoch),
            "model_type": model,
            "batch_size": float(batch_size),
            "monitor_size": float(monitor_size),
            "L_MF_dropdata_ma": moving_average,
            "inner_fixed_point_convergence_fraction": float(fp_converged / fp_total),
            "inner_fixed_point_residual_mean": float(fp_residual_sum / fp_total),
            "inner_fixed_point_iterations_mean": float(fp_iterations_sum / fp_total),
            "accepted_steps_total": float(accepted_steps_total),
            "rejected_steps_total": float(rejected_steps_total),
            "line_search_trials_total": float(line_search_trials_total),
            "monitor_ascent_enabled": float(enforce_monitor_ascent),
            **row,
        }
        metrics.append(row)
        if epoch == epochs:
            break
        if epoch >= stop_min_epochs:
            if moving_average > best_ma + stop_min_delta:
                best_ma = moving_average
                stale_epochs = 0
            else:
                stale_epochs += 1
            if stale_epochs >= stop_patience:
                break
        order = rng.permutation(samples.shape[0])
        for chunk in np.array_split(order, steps_per_epoch):
            step += 1
            params = unflatten_params(model, theta, n_visible, n_hidden)
            _, gradient, model_state = minibatch_proxy_and_gradient(
                params,
                samples[chunk],
                coupling=coupling,
                field=field,
                longitudinal_field=longitudinal_field,
                fp_tol=fp_tol,
                fp_max_iter=fp_max_iter,
                fp_damping=fp_damping,
                seed=seed + epoch + step,
                model_init=model_init,
            )
            model_init = (model_state.mz_visible, model_state.mz_hidden)
            fp_total += 1
            fp_converged += int(model_state.converged)
            fp_residual_sum += float(model_state.residual)
            fp_iterations_sum += float(model_state.iterations)
            m = beta1 * m + (1.0 - beta1) * gradient
            v = beta2 * v + (1.0 - beta2) * gradient * gradient
            m_hat = m / (1.0 - beta1**step)
            v_hat = v / (1.0 - beta2**step)
            update = lr * m_hat / (np.sqrt(v_hat) + eps) - lr * weight_decay * theta
            if not enforce_monitor_ascent:
                theta = theta + update
                accepted_steps_total += 1
                continue

            if current_monitor_proxy is None or current_monitor_state is None:
                audit_eval = evaluate_proxy(
                    theta,
                    monitor_samples,
                    model=model,
                    n_hidden=n_hidden,
                    coupling=coupling,
                    field=field,
                    longitudinal_field=longitudinal_field,
                    fp_tol=audit_fp_tol,
                    fp_max_iter=audit_fp_max_iter,
                    fp_damping=audit_fp_damping,
                    seed=audit_seed,
                )
                current_monitor_proxy = float(audit_eval.metrics["L_MF_dropdata"])
                current_monitor_state = audit_eval.state
            proxy_before = current_monitor_proxy
            accepted = False
            accepted_theta = theta
            accepted_state = current_monitor_state
            trials_used = 0
            scale = 1.0
            for trial in range(max(1, int(ascent_line_search_trials))):
                trials_used = trial + 1
                candidate_theta = theta + scale * update
                after = evaluate_proxy(
                    candidate_theta,
                    monitor_samples,
                    model=model,
                    n_hidden=n_hidden,
                    coupling=coupling,
                    field=field,
                    longitudinal_field=longitudinal_field,
                    fp_tol=audit_fp_tol,
                    fp_max_iter=audit_fp_max_iter,
                    fp_damping=audit_fp_damping,
                    seed=audit_seed,
                )
                proxy_after = float(after.metrics["L_MF_dropdata"])
                if proxy_after >= proxy_before + ascent_min_delta:
                    accepted = True
                    accepted_theta = candidate_theta
                    accepted_state = after.state
                    current_monitor_proxy = proxy_after
                    current_monitor_state = after.state
                    break
                scale *= ascent_shrink
            line_search_trials_total += trials_used
            if accepted:
                theta = accepted_theta
                model_init = (accepted_state.mz_visible, accepted_state.mz_hidden)
                accepted_steps_total += 1
            else:
                model_init = (
                    current_monitor_state.mz_visible,
                    current_monitor_state.mz_hidden,
                )
                rejected_steps_total += 1
    lbfgs_info: dict[str, float] = {"success": 0.0, "status": 0.0, "nit": 0.0, "nfev": 0.0}
    if polish_lbfgs:
        theta, polish_metrics, model_state, lbfgs_info = minimize_lbfgs(
            theta,
            samples,
            model=model,
            n_hidden=n_hidden,
            coupling=coupling,
            field=field,
            longitudinal_field=longitudinal_field,
            fp_tol=fp_tol,
            fp_max_iter=fp_max_iter,
            fp_damping=fp_damping,
            seed=seed + 10_000,
            maxiter=lbfgs_maxiter,
            gtol=lbfgs_gtol,
            ftol=lbfgs_ftol,
        )
        params = unflatten_params(model, theta, n_visible, n_hidden)
        theta_history.append(theta.copy())
        fp_total += 1
        fp_converged += int(model_state.converged)
        fp_residual_sum += float(model_state.residual)
        fp_iterations_sum += float(model_state.iterations)
        proxy_history.append(float(polish_metrics["L_MF_dropdata"]))
        moving_average = float(np.mean(proxy_history[-min(stop_ma_window, len(proxy_history)) :]))
        polish_row = {
            "epoch": float(len(metrics)),
            "model_type": model,
            "batch_size": float(samples.shape[0]),
            "L_MF_dropdata_ma": moving_average,
            "inner_fixed_point_convergence_fraction": float(fp_converged / fp_total),
            "inner_fixed_point_residual_mean": float(fp_residual_sum / fp_total),
            "inner_fixed_point_iterations_mean": float(fp_iterations_sum / fp_total),
            "polish_applied": 1.0,
            "polish_success": float(lbfgs_info["success"]),
            "polish_status": float(lbfgs_info["status"]),
            "polish_nit": float(lbfgs_info["nit"]),
            "polish_nfev": float(lbfgs_info["nfev"]),
            **polish_metrics,
        }
        metrics.append(polish_row)
    return LargeMFTrainResult(
        params=unflatten_params(model, theta, n_visible, n_hidden),
        metrics=metrics,
        theta_history=np.asarray(theta_history),
    )


def visible_tfim_observables(
    visible_mz: NDArray[np.float64],
    visible_mx: NDArray[np.float64],
    *,
    coupling: float,
    field: float,
    longitudinal_field: float = 0.0,
) -> dict[str, float]:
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
        "z_magnetization_signed_model": float(np.mean(visible_mz)),
        "zz_nearest_model": float(np.mean(zz)) if zz.size else np.nan,
    }
    for index, value in enumerate(visible_mz):
        observables[f"z_expectation_v{index}_model"] = float(value)
    for index, value in enumerate(visible_mx):
        observables[f"x_expectation_v{index}_model"] = float(value)
    for index, value in enumerate(zz):
        observables[f"zz_nearest_v{index}_v{index + 1}_model"] = float(value)
    return observables


def product_energy(
    params: LargeMFParams,
    mz_visible: NDArray[np.float64],
    mz_hidden: NDArray[np.float64],
    mx_visible: NDArray[np.float64],
    mx_hidden: NDArray[np.float64],
) -> float:
    return float(
        params.visible_bias @ mz_visible
        + params.hidden_bias @ mz_hidden
        + mz_visible @ params.weights @ mz_hidden
        + params.gamma_visible @ mx_visible
        + params.gamma_hidden @ mx_hidden
    )


def product_entropy(mz: NDArray[np.float64], mx: NDArray[np.float64]) -> float:
    return float(np.sum(site_entropy(mz, mx)))


def site_entropy(mz: NDArray[np.float64], mx: NDArray[np.float64]) -> NDArray[np.float64]:
    radii = np.sqrt(mz * mz + mx * mx)
    radii = np.clip(radii, 0.0, 1.0 - 1.0e-15)
    plus = 0.5 * (1.0 + radii)
    minus = 0.5 * (1.0 - radii)
    return -_xlogx(plus) - _xlogx(minus)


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
