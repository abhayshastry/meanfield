"""Mean-field hidden-unit sweep with teacher-observable error plots."""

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

from exact_qbm.data import target_distribution_from_npz
from exact_qbm.hamiltonians import make_mean_field_model
from exact_qbm.mean_field import train_mean_field_model
from exact_qbm.scripts.train_compare_tfim_sweep import ensure_teacher_dataset
from exact_qbm.scripts.train_mean_field_small import write_csv, write_metrics_npz


MODELS = ["rbm", "qbm_all_transverse", "qbm_latent_transverse"]
MODEL_LABELS = {
    "rbm": "RBM",
    "qbm_all_transverse": "QBM, X on all sites",
    "qbm_latent_transverse": "QBM, X on latent sites",
}
COLORS = {
    "rbm": "#2f80ed",
    "qbm_all_transverse": "#d65f9e",
    "qbm_latent_transverse": "#2fbf71",
}
MARKERS = {"rbm": "o", "qbm_all_transverse": "s", "qbm_latent_transverse": "^"}
RESULTS_DIR = Path("results/mean_field_hidden_sweep")


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--n-visible", type=int, default=8)
    parser.add_argument("--hidden-values", type=int, nargs="+", default=[2, 4, 6, 8])
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--g-values", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--M", type=int, default=10_000)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--train-seed", type=int, default=11)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--theta-scale", type=float, default=0.01)
    parser.add_argument("--mf-tol", type=float, default=1.0e-7)
    parser.add_argument("--mf-max-iter", type=int, default=1_000)
    parser.add_argument("--mf-damping", type=float, default=0.7)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("artifacts/mean_field_hidden_sweep_N008.png"),
    )
    return parser.parse_args()


def teacher_observables(metadata: dict) -> dict[str, float]:
    return {
        "tfim_energy_model": metadata["energy_exact_diagonalization"],
        "x_magnetization_model": float(np.mean(metadata["observables_exact"]["mean_x"])),
        "z_magnetization_model": float(np.mean(np.abs(metadata["observables_exact"]["mean_z"]))),
        "zz_nearest_model": float(np.mean(metadata["observables_exact"]["zz_nearest"])),
    }


def run_dir(
    results_dir: Path,
    *,
    n_visible: int,
    n_hidden: int,
    coupling: float,
    field: float,
    model: str,
) -> Path:
    return results_dir / (
        f"N{n_visible:03d}_H{n_hidden:03d}_J{coupling:.3f}_g{field:.3f}_{model}"
    )


def read_final_metrics(path: Path) -> dict[str, float]:
    with np.load(path) as data:
        return {
            key: float(np.asarray(data[key])[-1])
            for key in data.files
            if np.asarray(data[key]).dtype.kind in "fiu"
        }


def plot_closeness(args, rows: list[dict]) -> None:
    panels = [
        ("abs_energy_error", "Energy error", "|E_MF - E_teacher|"),
        ("abs_x_error", "Transverse magnetization error", "|<X>_MF - <X>_teacher|"),
        ("abs_z_error", "Visible Z magnetization error", "||<Z>|_MF - |<Z>|_teacher|"),
        ("abs_zz_error", "Nearest-neighbor ZZ error", "|<ZZ>_MF - <ZZ>_teacher|"),
        ("aggregate_observable_error", "Aggregate observable error", "RMS normalized error"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    hidden_values = np.asarray(args.hidden_values, dtype=np.float64)
    for model in args.models:
        model_rows = [row for row in rows if row["model"] == model]
        by_hidden = []
        for hidden in args.hidden_values:
            hidden_rows = [row for row in model_rows if int(row["n_hidden"]) == hidden]
            by_hidden.append(
                {
                    metric: float(np.mean([row[metric] for row in hidden_rows]))
                    for metric, _, _ in panels
                }
            )
        for ax, (metric, title, ylabel) in zip(axes.flat, panels, strict=False):
            ax.plot(
                hidden_values,
                [row[metric] for row in by_hidden],
                color=COLORS[model],
                marker=MARKERS[model],
                linewidth=1.8,
                label=MODEL_LABELS[model],
            )
            ax.set_title(title)
            ax.set_xlabel("hidden units")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
    for ax in axes.flat[len(panels) :]:
        ax.axis("off")
    fig.suptitle(f"Mean-field closeness to TFIM teacher, N={args.n_visible}")
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=180)
    plt.close(fig)
    print(args.plot)


def main() -> None:
    args = parse_args()
    summary_rows = []
    for field in args.g_values:
        data_path, metadata = ensure_teacher_dataset(
            n_visible=args.n_visible,
            coupling=args.J,
            field=field,
            n_samples=args.M,
            data_seed=args.data_seed,
        )
        target = target_distribution_from_npz(str(data_path), use_exact=True)
        teacher = teacher_observables(metadata)
        for n_hidden in args.hidden_values:
            for model_name in args.models:
                spec = make_mean_field_model(model_name, args.n_visible, n_hidden)
                directory = run_dir(
                    args.results_dir,
                    n_visible=args.n_visible,
                    n_hidden=n_hidden,
                    coupling=args.J,
                    field=field,
                    model=model_name,
                )
                directory.mkdir(parents=True, exist_ok=True)
                metrics_npz = directory / "metrics.npz"
                if metrics_npz.exists() and read_final_metrics(metrics_npz).get("epoch", -1.0) >= args.epochs:
                    final = read_final_metrics(metrics_npz)
                    action = "reused"
                else:
                    theta, metrics, history = train_mean_field_model(
                        spec,
                        target,
                        coupling=args.J,
                        field=field,
                        epochs=args.epochs,
                        lr=args.lr,
                        seed=args.train_seed,
                        theta_scale=args.theta_scale,
                        tol=args.mf_tol,
                        max_iter=args.mf_max_iter,
                        damping=args.mf_damping,
                        exact=False,
                    )
                    write_csv(directory / "metrics.csv", metrics)
                    write_metrics_npz(metrics_npz, metrics)
                    np.savez_compressed(
                        directory / "params_final.npz",
                        theta=theta,
                        param_names=np.asarray(spec.param_names),
                    )
                    np.savez_compressed(
                        directory / "params_history.npz",
                        theta_history=history,
                        epochs=np.asarray([row["epoch"] for row in metrics]),
                        param_names=np.asarray(spec.param_names),
                    )
                    (directory / "run_config.json").write_text(
                        json.dumps(
                            {
                                "model": model_name,
                                "n_visible": args.n_visible,
                                "n_hidden": n_hidden,
                                "J": args.J,
                                "g": field,
                                "epochs": args.epochs,
                                "lr": args.lr,
                                "theta_scale": args.theta_scale,
                                "seed": args.train_seed,
                                "data": str(data_path),
                                "model_convention": "exp(+H) / Z",
                                "exact_diagnostics": False,
                                "teacher": teacher,
                            },
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    final = metrics[-1]
                    action = "ran"
                abs_energy = abs(final["tfim_energy_model"] - teacher["tfim_energy_model"])
                abs_x = abs(final["x_magnetization_model"] - teacher["x_magnetization_model"])
                abs_z = abs(final["z_magnetization_model"] - teacher["z_magnetization_model"])
                abs_zz = abs(final["zz_nearest_model"] - teacher["zz_nearest_model"])
                normalized = np.asarray(
                    [
                        abs_energy / max(abs(teacher["tfim_energy_model"]), 1.0e-12),
                        abs_x / max(abs(teacher["x_magnetization_model"]), 1.0e-12),
                        abs_z,
                        abs_zz / max(abs(teacher["zz_nearest_model"]), 1.0e-12),
                    ]
                )
                row = {
                    "g": field,
                    "n_hidden": n_hidden,
                    "model": model_name,
                    "tfim_energy_model": final["tfim_energy_model"],
                    "tfim_energy_teacher": teacher["tfim_energy_model"],
                    "x_magnetization_model": final["x_magnetization_model"],
                    "x_magnetization_teacher": teacher["x_magnetization_model"],
                    "z_magnetization_model": final["z_magnetization_model"],
                    "z_magnetization_teacher": teacher["z_magnetization_model"],
                    "zz_nearest_model": final["zz_nearest_model"],
                    "zz_nearest_teacher": teacher["zz_nearest_model"],
                    "abs_energy_error": abs_energy,
                    "abs_x_error": abs_x,
                    "abs_z_error": abs_z,
                    "abs_zz_error": abs_zz,
                    "aggregate_observable_error": float(np.sqrt(np.mean(normalized * normalized))),
                    "gradient_norm": final["gradient_norm"],
                }
                summary_rows.append(row)
                print(
                    f"{action}: H={n_hidden:02d}, g={field:.3f}, {model_name}: "
                    f"Eerr={abs_energy:.4f}, Xerr={abs_x:.4f}, "
                    f"Zerr={abs_z:.4f}, ZZerr={abs_zz:.4f}, "
                    f"agg={row['aggregate_observable_error']:.4f}",
                    flush=True,
                )
    write_csv(args.results_dir / "hidden_sweep_summary.csv", summary_rows)
    write_metrics_npz(args.results_dir / "hidden_sweep_summary.npz", summary_rows)
    plot_closeness(args, summary_rows)
    print(args.results_dir / "hidden_sweep_summary.csv")


if __name__ == "__main__":
    main()
