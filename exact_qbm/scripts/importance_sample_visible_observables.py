"""Visible-observable importance sampling from MF product proposals."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from exact_qbm.hamiltonians import make_mean_field_model
from exact_qbm.pauli import z_values
from exact_qbm.scripts.train_mean_field_small import write_csv, write_metrics_npz


SUPPORTED_MODELS = ["rbm", "qbm_latent_transverse"]
MODEL_LABELS = {
    "rbm": "RBM",
    "qbm_latent_transverse": "QBM, X on latent sites",
}


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--n-visible", type=int, default=8)
    parser.add_argument("--n-hidden", type=int, default=8)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--hz", type=float, default=0.0)
    parser.add_argument("--g-values", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--M", type=int, default=10_000)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--proposal",
        choices=["product", "symmetrized_mixture"],
        default="symmetrized_mixture",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/mean_field_hidden_sweep"),
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=Path("results/mean_field_hidden_sweep/N008_H008_visible_is"),
    )
    return parser.parse_args()


def model_run_dir(args, model: str, field: float) -> Path:
    hz_part = f"_hz{args.hz:.3f}" if abs(args.hz) > 1.0e-15 else ""
    return args.results_dir / (
        f"N{args.n_visible:03d}_H{args.n_hidden:03d}_"
        f"J{args.J:.3f}_g{field:.3f}{hz_part}_{model}"
    )


def teacher_metadata(args, field: float) -> dict:
    for solver in ["dmrg", "ed"]:
        if abs(args.hz) > 1.0e-15:
            stem = (
                f"ltfim_obc_N{args.n_visible:03d}_J{args.J:.3f}_g{field:.3f}_"
                f"hz{args.hz:.3f}_M{args.M:06d}_seed{args.data_seed:03d}_{solver}"
            )
        else:
            stem = (
                f"tfim_obc_N{args.n_visible:03d}_J{args.J:.3f}_g{field:.3f}_"
                f"M{args.M:06d}_seed{args.data_seed:03d}_{solver}"
            )
        path = Path("data/tfim_z_measurements") / f"{stem}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        "missing TFIM teacher metadata for "
        f"N={args.n_visible}, J={args.J}, g={field}, M={args.M}, seed={args.data_seed}"
    )


def normalized_log_weights(log_weights: np.ndarray) -> np.ndarray:
    return log_weights - np.logaddexp.reduce(log_weights)


def product_log_probabilities(mz: np.ndarray) -> np.ndarray:
    spins = z_values(len(mz)).astype(np.float64)
    probs = 0.5 * (1.0 + spins * mz[None, :])
    return np.sum(np.log(np.maximum(probs, 1.0e-300)), axis=1)


def symmetrized_product_log_probabilities(mz: np.ndarray) -> np.ndarray:
    plus = product_log_probabilities(mz)
    minus = product_log_probabilities(-mz)
    return np.logaddexp(plus, minus) - np.log(2.0)


def sample_from_visible_product(
    mz: np.ndarray, num_samples: int, rng: np.random.Generator
) -> np.ndarray:
    p_plus = 0.5 * (1.0 + mz)
    plus = rng.random((num_samples, mz.size)) < p_plus[None, :]
    bits = (~plus).astype(np.int64)
    return np.sum(bits << np.arange(mz.size), axis=1)


def sample_from_symmetrized_visible_product(
    mz: np.ndarray, num_samples: int, rng: np.random.Generator
) -> np.ndarray:
    signs = np.where(rng.random(num_samples) < 0.5, 1.0, -1.0)
    component_mz = signs[:, None] * mz[None, :]
    p_plus = 0.5 * (1.0 + component_mz)
    plus = rng.random((num_samples, mz.size)) < p_plus
    bits = (~plus).astype(np.int64)
    return np.sum(bits << np.arange(mz.size), axis=1)


def visible_observable_values(
    log_probabilities: np.ndarray, n_visible: int
) -> dict[str, np.ndarray]:
    spins = z_values(n_visible).astype(np.float64)
    states = np.arange(1 << n_visible)
    values: dict[str, np.ndarray] = {}
    for i in range(n_visible):
        values[f"z_v{i}"] = spins[:, i]
        flipped = states ^ (1 << i)
        values[f"x_v{i}"] = np.exp(
            0.5 * (log_probabilities[flipped] - log_probabilities)
        )
    for i in range(n_visible - 1):
        values[f"zz_v{i}_v{i + 1}"] = spins[:, i] * spins[:, i + 1]
    return values


def exact_expectations(
    probabilities: np.ndarray, values: dict[str, np.ndarray], n_visible: int
) -> dict[str, float]:
    out = {name: float(probabilities @ value) for name, value in values.items()}
    out["x_magnetization"] = float(np.mean([out[f"x_v{i}"] for i in range(n_visible)]))
    out["z_magnetization_abs_mean"] = float(
        np.mean(np.abs([out[f"z_v{i}"] for i in range(n_visible)]))
    )
    out["z_magnetization_mean"] = float(
        np.mean([out[f"z_v{i}"] for i in range(n_visible)])
    )
    out["zz_nearest_mean"] = float(
        np.mean([out[f"zz_v{i}_v{i + 1}"] for i in range(n_visible - 1)])
    )
    return out


def deterministic_mf_expectations(metrics_path: Path, n_visible: int) -> dict[str, float]:
    with np.load(metrics_path) as data:
        out = {
            f"z_v{i}": float(data[f"z_expectation_v{i}_model"][-1])
            for i in range(n_visible)
        }
        out.update(
            {
                f"x_v{i}": float(data[f"x_expectation_v{i}_model"][-1])
                for i in range(n_visible)
            }
        )
        out.update(
            {
                f"zz_v{i}_v{i + 1}": float(data[f"zz_nearest_v{i}_v{i + 1}_model"][-1])
                for i in range(n_visible - 1)
            }
        )
        out["x_magnetization"] = float(data["x_magnetization_model"][-1])
        out["z_magnetization_abs_mean"] = float(data["z_magnetization_model"][-1])
        out["z_magnetization_mean"] = float(
            np.mean([out[f"z_v{i}"] for i in range(n_visible)])
        )
        out["zz_nearest_mean"] = float(data["zz_nearest_model"][-1])
    return out


def self_normalized_is(
    *,
    sample_indices: np.ndarray,
    log_target: np.ndarray,
    log_proposal: np.ndarray,
    values: dict[str, np.ndarray],
    n_visible: int,
) -> tuple[dict[str, float], dict[str, float], float]:
    logw = log_target[sample_indices] - log_proposal[sample_indices]
    shifted = logw - np.max(logw)
    weights = np.exp(shifted)
    weight_sum = float(np.sum(weights))
    normalized = weights / weight_sum
    ess = weight_sum * weight_sum / float(np.sum(weights * weights))
    estimates = {}
    stderr = {}
    for name, value in values.items():
        sample_values = value[sample_indices]
        estimate = float(np.sum(normalized * sample_values))
        variance = float(np.sum(normalized * (sample_values - estimate) ** 2))
        estimates[name] = estimate
        stderr[name] = float(np.sqrt(max(variance, 0.0) / max(ess, 1.0)))
    estimates["x_magnetization"] = float(
        np.mean([estimates[f"x_v{i}"] for i in range(n_visible)])
    )
    estimates["z_magnetization_abs_mean"] = float(
        np.mean(np.abs([estimates[f"z_v{i}"] for i in range(n_visible)]))
    )
    estimates["z_magnetization_mean"] = float(
        np.mean([estimates[f"z_v{i}"] for i in range(n_visible)])
    )
    estimates["zz_nearest_mean"] = float(
        np.mean([estimates[f"zz_v{i}_v{i + 1}"] for i in range(n_visible - 1)])
    )
    stderr["x_magnetization"] = float(
        np.sqrt(np.sum([stderr[f"x_v{i}"] ** 2 for i in range(n_visible)])) / n_visible
    )
    stderr["z_magnetization_abs_mean"] = float(
        np.sqrt(np.sum([stderr[f"z_v{i}"] ** 2 for i in range(n_visible)])) / n_visible
    )
    stderr["z_magnetization_mean"] = stderr["z_magnetization_abs_mean"]
    stderr["zz_nearest_mean"] = float(
        np.sqrt(np.sum([stderr[f"zz_v{i}_v{i + 1}"] ** 2 for i in range(n_visible - 1)]))
        / (n_visible - 1)
    )
    return estimates, stderr, ess


def squared_error(
    values: dict[str, float], reference: dict[str, float], names: list[str]
) -> float:
    return float(np.mean([(values[name] - reference[name]) ** 2 for name in names]))


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []
    aggregate_names = (
        [f"x_v{i}" for i in range(args.n_visible)]
        + [f"z_v{i}" for i in range(args.n_visible)]
        + [f"zz_v{i}_v{i + 1}" for i in range(args.n_visible - 1)]
    )
    for field in args.g_values:
        metadata = teacher_metadata(args, field)
        observables = metadata.get("observables_reference") or metadata["observables_exact"]
        teacher = {
            **{f"x_v{i}": float(v) for i, v in enumerate(observables["mean_x"])},
            **{f"z_v{i}": float(v) for i, v in enumerate(observables["mean_z"])},
            **{
                f"zz_v{i}_v{i + 1}": float(v)
                for i, v in enumerate(observables["zz_nearest"])
            },
        }
        teacher["x_magnetization"] = float(np.mean(observables["mean_x"]))
        teacher["z_magnetization_abs_mean"] = float(
            np.mean(np.abs(observables["mean_z"]))
        )
        teacher["z_magnetization_mean"] = float(np.mean(observables["mean_z"]))
        teacher["zz_nearest_mean"] = float(np.mean(observables["zz_nearest"]))
        for model in SUPPORTED_MODELS:
            spec = make_mean_field_model(model, args.n_visible, args.n_hidden)
            directory = model_run_dir(args, model, field)
            theta_path = directory / "params_final.npz"
            metrics_path = directory / "metrics.npz"
            with np.load(theta_path) as data:
                theta = np.asarray(data["theta"], dtype=np.float64)
            mf = deterministic_mf_expectations(metrics_path, args.n_visible)
            visible_mz = np.asarray([mf[f"z_v{i}"] for i in range(args.n_visible)])
            log_target = normalized_log_weights(spec.log_weights(theta))
            target = np.exp(log_target)
            if args.proposal == "product":
                log_proposal = product_log_probabilities(visible_mz)
                samples = sample_from_visible_product(visible_mz, args.num_samples, rng)
            else:
                log_proposal = symmetrized_product_log_probabilities(visible_mz)
                samples = sample_from_symmetrized_visible_product(
                    visible_mz, args.num_samples, rng
                )
            values = visible_observable_values(log_target, args.n_visible)
            exact_model = exact_expectations(target, values, args.n_visible)
            is_estimates, is_stderr, ess = self_normalized_is(
                sample_indices=samples,
                log_target=log_target,
                log_proposal=log_proposal,
                values=values,
                n_visible=args.n_visible,
            )
            mf_vs_model = squared_error(mf, exact_model, aggregate_names)
            is_vs_model = squared_error(is_estimates, exact_model, aggregate_names)
            mf_vs_teacher = squared_error(mf, teacher, aggregate_names)
            is_vs_teacher = squared_error(is_estimates, teacher, aggregate_names)
            rows.append(
                {
                    "g": field,
                    "model": model,
                    "proposal": args.proposal,
                    "num_samples": args.num_samples,
                    "ess": ess,
                    "ess_fraction": ess / args.num_samples,
                    "mf_mse_vs_exact_model": mf_vs_model,
                    "is_mse_vs_exact_model": is_vs_model,
                    "is_improvement_vs_exact_model": mf_vs_model / max(is_vs_model, 1.0e-300),
                    "mf_mse_vs_teacher": mf_vs_teacher,
                    "is_mse_vs_teacher": is_vs_teacher,
                    "is_improvement_vs_teacher": mf_vs_teacher / max(is_vs_teacher, 1.0e-300),
                    "mf_xbar": mf["x_magnetization"],
                    "is_xbar": is_estimates["x_magnetization"],
                    "is_xbar_stderr": is_stderr["x_magnetization"],
                    "exact_model_xbar": exact_model["x_magnetization"],
                    "teacher_xbar": teacher["x_magnetization"],
                    "mf_zbar": mf["z_magnetization_abs_mean"],
                    "is_zbar": is_estimates["z_magnetization_abs_mean"],
                    "is_zbar_stderr": is_stderr["z_magnetization_abs_mean"],
                    "exact_model_zbar": exact_model["z_magnetization_abs_mean"],
                    "teacher_zbar": teacher["z_magnetization_abs_mean"],
                    "mf_signed_zbar": mf["z_magnetization_mean"],
                    "is_signed_zbar": is_estimates["z_magnetization_mean"],
                    "is_signed_zbar_stderr": is_stderr["z_magnetization_mean"],
                    "exact_model_signed_zbar": exact_model["z_magnetization_mean"],
                    "teacher_signed_zbar": teacher["z_magnetization_mean"],
                    "mf_zzbar": mf["zz_nearest_mean"],
                    "is_zzbar": is_estimates["zz_nearest_mean"],
                    "is_zzbar_stderr": is_stderr["zz_nearest_mean"],
                    "exact_model_zzbar": exact_model["zz_nearest_mean"],
                    "teacher_zzbar": teacher["zz_nearest_mean"],
                }
            )
            print(
                f"g={field:.1f}, {MODEL_LABELS[model]}: "
                f"ESS={ess:.0f}/{args.num_samples}, "
                f"MSE vs exact model MF={mf_vs_model:.3e}, IS={is_vs_model:.3e}, "
                f"MSE vs teacher MF={mf_vs_teacher:.3e}, IS={is_vs_teacher:.3e}",
                flush=True,
            )
    csv_path = args.output_stem.with_suffix(".csv")
    npz_path = args.output_stem.with_suffix(".npz")
    write_csv(csv_path, rows)
    write_metrics_npz(npz_path, rows)
    print(csv_path)
    print(npz_path)


if __name__ == "__main__":
    main()
