"""CD/QCD training loops with observable checkpoints."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from qucumber_qcd.models import LatentTransverseQBMSpin, RBMSpin
from qucumber_qcd.observables import exact_observables, roe_and_abs_errors, sampled_observables


Array = NDArray[np.float64]


def train_cd(
    samples: Array,
    *,
    model: RBMSpin,
    coupling: float,
    field: float,
    teacher_observables: dict[str, float],
    epochs: int,
    batch_size: int,
    lr: float,
    k: int,
    seed: int,
    checkpoint_interval: int,
    output_dir: Path,
    weight_decay: float = 0.0,
    observable_estimator: str = "sampled",
    num_observable_samples: int = 8192,
    observable_burn_in: int = 200,
    observable_thin: int = 10,
    estimation_seed: int = 0,
) -> list[dict[str, float | str]]:
    return _train(
        samples,
        model=model,
        model_name="rbm_cd",
        coupling=coupling,
        field=field,
        teacher_observables=teacher_observables,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        k=k,
        seed=seed,
        checkpoint_interval=checkpoint_interval,
        output_dir=output_dir,
        weight_decay=weight_decay,
        gamma_lr_scale=1.0,
        gamma_weight_decay=0.0,
        observable_estimator=observable_estimator,
        num_observable_samples=num_observable_samples,
        observable_burn_in=observable_burn_in,
        observable_thin=observable_thin,
        estimation_seed=estimation_seed,
    )


def train_qcd(
    samples: Array,
    *,
    model: LatentTransverseQBMSpin,
    coupling: float,
    field: float,
    teacher_observables: dict[str, float],
    epochs: int,
    batch_size: int,
    lr: float,
    k: int,
    seed: int,
    checkpoint_interval: int,
    output_dir: Path,
    weight_decay: float = 0.0,
    gamma_lr_scale: float = 0.1,
    gamma_weight_decay: float = 1.0e-4,
    observable_estimator: str = "sampled",
    num_observable_samples: int = 8192,
    observable_burn_in: int = 200,
    observable_thin: int = 10,
    estimation_seed: int = 0,
) -> list[dict[str, float | str]]:
    return _train(
        samples,
        model=model,
        model_name="qbm_qcd",
        coupling=coupling,
        field=field,
        teacher_observables=teacher_observables,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        k=k,
        seed=seed,
        checkpoint_interval=checkpoint_interval,
        output_dir=output_dir,
        weight_decay=weight_decay,
        gamma_lr_scale=gamma_lr_scale,
        gamma_weight_decay=gamma_weight_decay,
        observable_estimator=observable_estimator,
        num_observable_samples=num_observable_samples,
        observable_burn_in=observable_burn_in,
        observable_thin=observable_thin,
        estimation_seed=estimation_seed,
    )


def _train(
    samples: Array,
    *,
    model,
    model_name: str,
    coupling: float,
    field: float,
    teacher_observables: dict[str, float],
    epochs: int,
    batch_size: int,
    lr: float,
    k: int,
    seed: int,
    checkpoint_interval: int,
    output_dir: Path,
    weight_decay: float,
    gamma_lr_scale: float,
    gamma_weight_decay: float,
    observable_estimator: str,
    num_observable_samples: int,
    observable_burn_in: int,
    observable_thin: int,
    estimation_seed: int,
) -> list[dict[str, float | str]]:
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics: list[dict[str, float | str]] = []
    started = time.time()
    _append_checkpoint(
        metrics,
        model=model,
        model_name=model_name,
        epoch=0,
        coupling=coupling,
        field=field,
        teacher_observables=teacher_observables,
        started=started,
        observable_estimator=observable_estimator,
        num_observable_samples=num_observable_samples,
        observable_burn_in=observable_burn_in,
        observable_thin=observable_thin,
        estimation_seed=estimation_seed,
    )

    n_samples = samples.shape[0]
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n_samples)
        for batch_start in range(0, n_samples, batch_size):
            batch = samples[perm[batch_start : batch_start + batch_size]]
            pos = model.sufficient_statistics(batch)
            if isinstance(model, LatentTransverseQBMSpin):
                neg_v = model.qcd_steps(batch, k, rng)
            else:
                neg_v = model.cd_steps(batch, k, rng)
            neg = model.sufficient_statistics(neg_v)
            if isinstance(model, LatentTransverseQBMSpin):
                model.apply_update(
                    pos,
                    neg,
                    lr=lr,
                    weight_decay=weight_decay,
                    gamma_lr_scale=gamma_lr_scale,
                    gamma_weight_decay=gamma_weight_decay,
                )
            else:
                model.apply_update(pos, neg, lr=lr, weight_decay=weight_decay)

        if epoch % checkpoint_interval == 0 or epoch == epochs:
            _append_checkpoint(
                metrics,
                model=model,
                model_name=model_name,
                epoch=epoch,
                coupling=coupling,
                field=field,
                teacher_observables=teacher_observables,
                started=started,
                observable_estimator=observable_estimator,
                num_observable_samples=num_observable_samples,
                observable_burn_in=observable_burn_in,
                observable_thin=observable_thin,
                estimation_seed=estimation_seed + epoch,
            )
            _write_metrics(output_dir / "checkpoints.csv", metrics)

    _write_metrics(output_dir / "checkpoints.csv", metrics)
    _save_params(output_dir / "params_final.npz", model)
    return metrics


def _append_checkpoint(
    metrics: list[dict[str, float | str]],
    *,
    model,
    model_name: str,
    epoch: int,
    coupling: float,
    field: float,
    teacher_observables: dict[str, float],
    started: float,
    observable_estimator: str,
    num_observable_samples: int,
    observable_burn_in: int,
    observable_thin: int,
    estimation_seed: int,
) -> None:
    if observable_estimator == "exact":
        estimates = exact_observables(model, coupling=coupling, field=field)
    elif observable_estimator == "sampled":
        estimates = sampled_observables(
            model,
            coupling=coupling,
            field=field,
            num_samples=num_observable_samples,
            burn_in=observable_burn_in,
            thin=observable_thin,
            seed=estimation_seed,
        )
    else:
        raise ValueError("observable_estimator must be 'sampled' or 'exact'")
    row: dict[str, float | str] = {
        "model": model_name,
        "epoch": int(epoch),
        "field": float(field),
        "observable_estimator": observable_estimator,
        "num_observable_samples": int(num_observable_samples),
        "observable_burn_in": int(observable_burn_in),
        "observable_thin": int(observable_thin),
        "energy": estimates["energy"],
        "x_magnetization": estimates["x_magnetization"],
        "zz_nearest": estimates["zz_nearest"],
        "teacher_energy": teacher_observables["energy"],
        "teacher_x_magnetization": teacher_observables["x_magnetization"],
        "teacher_zz_nearest": teacher_observables["zz_nearest"],
        "elapsed_sec": float(time.time() - started),
    }
    row.update(roe_and_abs_errors(estimates, teacher_observables))
    row.update(model.parameter_summary())
    metrics.append(row)


def _write_metrics(path: Path, rows: list[dict[str, float | str]]) -> None:
    import csv

    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _save_params(path: Path, model) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, LatentTransverseQBMSpin):
        np.savez(
            path,
            a=model.a,
            b=model.b,
            w=model.w,
            gamma=model.gamma,
            model="qbm_qcd",
        )
    else:
        np.savez(path, a=model.a, b=model.b, w=model.w, model="rbm_cd")
