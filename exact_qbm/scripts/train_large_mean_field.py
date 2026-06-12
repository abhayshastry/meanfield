"""Train sample-based large-scale mean-field RBM/QBM models."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from exact_qbm.mean_field_large import (
    MODELS,
    flatten_params,
    param_names,
    train_large_mean_field,
)
from exact_qbm.scripts.train_mean_field_small import write_csv, write_metrics_npz
from tfim_data_generation.io import save_dataset
from tfim_data_generation.sampling import generate_dataset


RESULTS_DIR = Path("results/mean_field_large")


def relative_error(estimate: float, reference: float, eps: float = 1.0e-3) -> float:
    if abs(reference) <= eps:
        return float("nan")
    return abs(estimate - reference) / abs(reference)


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--n-visible", type=int, default=20)
    parser.add_argument("--n-hidden", type=int, default=50)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--g-values", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--hz", type=float, default=0.0)
    parser.add_argument("--M", type=int, default=20_000)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--train-seed", type=int, default=11)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--stop-ma-window", type=int, default=10)
    parser.add_argument("--stop-patience", type=int, default=12)
    parser.add_argument("--stop-min-delta", type=float, default=1.0e-4)
    parser.add_argument("--stop-min-epochs", type=int, default=100)
    parser.add_argument("--monitor-size", type=int, default=4096)
    parser.add_argument("--polish-lbfgs", action="store_true")
    parser.add_argument("--lbfgs-maxiter", type=int, default=50)
    parser.add_argument("--lbfgs-gtol", type=float, default=1.0e-6)
    parser.add_argument("--lbfgs-ftol", type=float, default=1.0e-9)
    parser.add_argument("--theta-scale", type=float, default=0.01)
    parser.add_argument("--gamma-scale", type=float, default=0.001)
    parser.add_argument("--gamma-mean", type=float, default=0.01)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODELS),
        default=["rbm", "qbm_latent_transverse"],
    )
    parser.add_argument("--fp-tol", type=float, default=1.0e-6)
    parser.add_argument("--fp-max-iter", type=int, default=500)
    parser.add_argument("--fp-damping", type=float, default=0.7)
    parser.add_argument("--no-monitor-ascent", action="store_true")
    parser.add_argument("--ascent-line-search-trials", type=int, default=8)
    parser.add_argument("--ascent-shrink", type=float, default=0.5)
    parser.add_argument("--ascent-min-delta", type=float, default=0.0)
    parser.add_argument("--audit-fp-tol", type=float, default=None)
    parser.add_argument("--audit-fp-max-iter", type=int, default=None)
    parser.add_argument("--audit-fp-damping", type=float, default=None)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
    )
    return parser.parse_args()


def load_samples(path: Path) -> np.ndarray:
    with np.load(path) as data:
        return np.asarray(data["samples_spins"], dtype=np.float64)


def dataset_paths(args, field: float) -> tuple[Path, Path]:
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
        npz = Path("data/tfim_z_measurements") / f"{stem}.npz"
        js = npz.with_suffix(".json")
        if npz.exists() and js.exists():
            return npz, js
    result = generate_dataset(
        n_sites=args.n_visible,
        coupling=args.J,
        field=field,
        longitudinal_field=args.hz,
        n_samples=args.M,
        seed=args.data_seed,
        solver="auto",
    )
    paths = save_dataset(result, "data/tfim_z_measurements")
    return paths.npz, paths.json


def teacher_values(metadata: dict) -> dict[str, float]:
    observables = metadata.get("observables_reference") or metadata.get("observables_exact")
    return {
        "tfim_energy_teacher": float(metadata["energy_dmrg"]),
        "x_magnetization_teacher": float(np.mean(observables["mean_x"])),
        "z_magnetization_teacher": float(np.mean(np.abs(observables["mean_z"]))),
        "zz_nearest_teacher": float(np.mean(observables["zz_nearest"])),
    }


def run_dir(args, field: float, model: str) -> Path:
    hz_part = f"_hz{args.hz:.3f}" if abs(args.hz) > 1.0e-15 else ""
    return args.results_dir / (
        f"N{args.n_visible:03d}_H{args.n_hidden:03d}_"
        f"J{args.J:.3f}_g{field:.3f}{hz_part}_{model}"
    )


def plot_summary(args, rows: list[dict]) -> None:
    if args.plot is None:
        return
    panels = [
        ("tfim_energy_model", "tfim_energy_teacher", "TFIM energy"),
        ("rel_energy_error", None, "relative energy error"),
        ("L_MF_dropdata_ma", None, "smoothed MF proxy"),
        ("x_magnetization_model", "x_magnetization_teacher", "mean <X>"),
        ("z_magnetization_model", "z_magnetization_teacher", "mean |<Z>|"),
        ("zz_nearest_model", "zz_nearest_teacher", "mean <ZZ>"),
    ]
    colors = {
        "rbm": "#2f80ed",
        "qbm_all_transverse": "#d65f9e",
        "qbm_latent_transverse": "#2fbf71",
    }
    labels = {
        "rbm": "RBM",
        "qbm_all_transverse": "QBM all-X",
        "qbm_latent_transverse": "QBM latent-X",
    }
    fields = np.asarray(args.g_values, dtype=np.float64)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for model in args.models:
        model_rows = sorted([row for row in rows if row["model"] == model], key=lambda r: r["g"])
        for ax, (metric, teacher_metric, title) in zip(axes.flat, panels, strict=False):
            ax.plot(
                fields,
                [row[metric] for row in model_rows],
                marker="o",
                color=colors[model],
                label=labels[model],
            )
            if teacher_metric is not None:
                ax.plot(
                    fields,
                    [row[teacher_metric] for row in model_rows],
                    "k--",
                    label="DMRG teacher" if model == args.models[0] else None,
                )
            ax.set_title(title)
            ax.set_xlabel("teacher field g")
            ax.grid(alpha=0.25)
    for ax in axes.flat[len(panels) :]:
        ax.axis("off")
    for ax in axes.flat[: len(panels)]:
        ax.legend(fontsize=8)
    fig.suptitle(f"Large sample-based mean-field training, N={args.n_visible}, H={args.n_hidden}")
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=180)
    plt.close(fig)
    print(args.plot)


def main() -> None:
    args = parse_args()
    summary_rows = []
    for field in args.g_values:
        data_path, metadata_path = dataset_paths(args, field)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        samples = load_samples(data_path)
        teacher = teacher_values(metadata)
        for model in args.models:
            directory = run_dir(args, field, model)
            directory.mkdir(parents=True, exist_ok=True)
            result = train_large_mean_field(
                samples,
                model=model,
                n_hidden=args.n_hidden,
                coupling=args.J,
                field=field,
                longitudinal_field=args.hz,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.train_seed,
                theta_scale=args.theta_scale,
                gamma_scale=args.gamma_scale,
                gamma_mean=args.gamma_mean,
                weight_decay=args.weight_decay,
                stop_ma_window=args.stop_ma_window,
                stop_patience=args.stop_patience,
                stop_min_delta=args.stop_min_delta,
                stop_min_epochs=args.stop_min_epochs,
                monitor_size=args.monitor_size,
                polish_lbfgs=args.polish_lbfgs,
                lbfgs_maxiter=args.lbfgs_maxiter,
                lbfgs_gtol=args.lbfgs_gtol,
                lbfgs_ftol=args.lbfgs_ftol,
                fp_tol=args.fp_tol,
                fp_max_iter=args.fp_max_iter,
                fp_damping=args.fp_damping,
                enforce_monitor_ascent=not args.no_monitor_ascent,
                ascent_line_search_trials=args.ascent_line_search_trials,
                ascent_shrink=args.ascent_shrink,
                ascent_min_delta=args.ascent_min_delta,
                audit_fp_tol=args.audit_fp_tol,
                audit_fp_max_iter=args.audit_fp_max_iter,
                audit_fp_damping=args.audit_fp_damping,
            )
            for row in result.metrics:
                row["rel_energy_error"] = relative_error(
                    row["tfim_energy_model"], teacher["tfim_energy_teacher"]
                )
                row["rel_x_error"] = relative_error(
                    row["x_magnetization_model"], teacher["x_magnetization_teacher"]
                )
                row["rel_z_error"] = relative_error(
                    row["z_magnetization_model"], teacher["z_magnetization_teacher"]
                )
                row["rel_zz_error"] = relative_error(
                    row["zz_nearest_model"], teacher["zz_nearest_teacher"]
                )
            write_csv(directory / "metrics.csv", result.metrics)
            write_metrics_npz(directory / "metrics.npz", result.metrics)
            names = np.asarray(param_names(model, args.n_visible, args.n_hidden))
            np.savez_compressed(
                directory / "params_final.npz",
                theta=flatten_params(result.params),
                param_names=names,
            )
            np.savez_compressed(
                directory / "params_history.npz",
                theta_history=result.theta_history,
                epochs=np.asarray([row["epoch"] for row in result.metrics]),
                param_names=names,
            )
            (directory / "run_config.json").write_text(
                json.dumps(
                    {
                        "model": model,
                        "n_visible": args.n_visible,
                        "n_hidden": args.n_hidden,
                        "J": args.J,
                        "g": field,
                        "hz": args.hz,
                        "M": args.M,
                        "optimizer": "adamw",
                        "epochs": args.epochs,
                        "batch_size": args.batch_size,
                        "lr": args.lr,
                        "weight_decay": args.weight_decay,
                        "stop_ma_window": args.stop_ma_window,
                        "stop_patience": args.stop_patience,
                        "stop_min_delta": args.stop_min_delta,
                        "stop_min_epochs": args.stop_min_epochs,
                        "monitor_size": args.monitor_size,
                        "polish_lbfgs": args.polish_lbfgs,
                        "lbfgs_maxiter": args.lbfgs_maxiter,
                        "lbfgs_gtol": args.lbfgs_gtol,
                        "lbfgs_ftol": args.lbfgs_ftol,
                        "theta_scale": args.theta_scale,
                        "gamma_scale": args.gamma_scale,
                        "gamma_mean": args.gamma_mean,
                        "monitor_ascent": not args.no_monitor_ascent,
                        "ascent_line_search_trials": args.ascent_line_search_trials,
                        "ascent_shrink": args.ascent_shrink,
                        "ascent_min_delta": args.ascent_min_delta,
                        "audit_fp_tol": args.audit_fp_tol,
                        "audit_fp_max_iter": args.audit_fp_max_iter,
                        "audit_fp_damping": args.audit_fp_damping,
                        "seed": args.train_seed,
                        "data": str(data_path),
                        "model_convention": "exp(+H) / Z",
                        "training_data": "samples_spins",
                        "probability_table": False,
                        "density_matrix": False,
                        "teacher": teacher,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            final = result.metrics[-1]
            row = {
                "g": field,
                "model": model,
                **teacher,
                **{
                    key: final[key]
                    for key in [
                        "tfim_energy_model",
                        "tfim_energy_diagonal_part",
                        "tfim_energy_transverse_part",
                        "tfim_energy_longitudinal_part",
                        "x_magnetization_model",
                        "z_magnetization_model",
                        "z_magnetization_signed_model",
                        "zz_nearest_model",
                        "L_MF_dropdata_ma",
                        "inner_fixed_point_convergence_fraction",
                        "inner_fixed_point_residual_mean",
                        "inner_fixed_point_iterations_mean",
                        "gradient_norm",
                        "L_MF_dropdata",
                        "accepted_steps_total",
                        "rejected_steps_total",
                        "line_search_trials_total",
                        "monitor_ascent_enabled",
                    ]
                },
            }
            row["abs_energy_error"] = abs(row["tfim_energy_model"] - row["tfim_energy_teacher"])
            row["rel_energy_error"] = relative_error(
                row["tfim_energy_model"], row["tfim_energy_teacher"]
            )
            row["abs_x_error"] = abs(row["x_magnetization_model"] - row["x_magnetization_teacher"])
            row["rel_x_error"] = relative_error(
                row["x_magnetization_model"], row["x_magnetization_teacher"]
            )
            row["abs_z_error"] = abs(row["z_magnetization_model"] - row["z_magnetization_teacher"])
            row["rel_z_error"] = relative_error(
                row["z_magnetization_model"], row["z_magnetization_teacher"]
            )
            row["abs_zz_error"] = abs(row["zz_nearest_model"] - row["zz_nearest_teacher"])
            row["rel_zz_error"] = relative_error(
                row["zz_nearest_model"], row["zz_nearest_teacher"]
            )
            summary_rows.append(row)
            print(
                f"g={field:.3f}, {model}: "
                f"E={row['tfim_energy_model']:.4f}/{row['tfim_energy_teacher']:.4f}, "
                f"X={row['x_magnetization_model']:.4f}/{row['x_magnetization_teacher']:.4f}, "
                f"|Z|={row['z_magnetization_model']:.4f}/{row['z_magnetization_teacher']:.4f}, "
                f"ZZ={row['zz_nearest_model']:.4f}/{row['zz_nearest_teacher']:.4f}, "
                f"|grad|={row['gradient_norm']:.3e}, "
                f"ma={row['L_MF_dropdata_ma']:.4f}, "
                f"relE={row['rel_energy_error']:.3e}, "
                f"fp_conv={row['inner_fixed_point_convergence_fraction']:.3f}",
                flush=True,
            )
    write_csv(args.results_dir / "summary.csv", summary_rows)
    write_metrics_npz(args.results_dir / "summary.npz", summary_rows)
    plot_summary(args, summary_rows)
    print(args.results_dir / "summary.csv")


if __name__ == "__main__":
    main()
