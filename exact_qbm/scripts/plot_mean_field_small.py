"""Plot small-scale mean-field RBM/QBM diagnostics."""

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


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--n-visible", type=int, required=True)
    parser.add_argument("--n-hidden", type=int, required=True)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--g-values", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--M", type=int, default=10_000)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_LABELS),
        default=list(MODEL_LABELS),
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results/mean_field_small"))
    parser.add_argument(
        "--sweep-output",
        type=Path,
        default=Path("artifacts/mean_field_small_sweep_N004_H002.png"),
    )
    parser.add_argument(
        "--history-output",
        type=Path,
        default=Path("artifacts/mean_field_small_training_histories_N004_H002.png"),
    )
    return parser.parse_args()


def run_dir(
    results_dir: Path, n_visible: int, n_hidden: int, coupling: float, field: float, model: str
) -> Path:
    return results_dir / (
        f"N{n_visible:03d}_H{n_hidden:03d}_J{coupling:.3f}_g{field:.3f}_{model}"
    )


def read_metrics(path: Path) -> dict[str, np.ndarray]:
    npz_path = path.with_suffix(".npz")
    if npz_path.exists():
        with np.load(npz_path) as data:
            return {
                key: np.asarray(data[key], dtype=np.float64)
                for key in data.files
                if key != "model_type"
            }
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        key: np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        for key in rows[0]
        if key != "model_type"
    }


def load_runs(args) -> list[dict]:
    runs = []
    for field in args.g_values:
        for model in args.models:
            directory = run_dir(
                args.results_dir, args.n_visible, args.n_hidden, args.J, field, model
            )
            metrics_path = directory / "metrics.csv"
            if not metrics_path.exists() and not metrics_path.with_suffix(".npz").exists():
                metrics_path = directory / "mf_metrics.csv"
            runs.append(
                {
                    "field": field,
                    "model": model,
                    "metrics": read_metrics(metrics_path),
                }
            )
    return runs


def data_stem(n_visible: int, coupling: float, field: float, n_samples: int, seed: int) -> str:
    return (
        f"tfim_obc_N{n_visible:03d}_J{coupling:.3f}_g{field:.3f}_"
        f"M{n_samples:06d}_seed{seed:03d}_ed"
    )


def teacher_values(args, field: float) -> dict[str, float]:
    stem = data_stem(args.n_visible, args.J, field, args.M, args.data_seed)
    npz_path = Path("data/tfim_z_measurements") / f"{stem}.npz"
    json_path = Path("data/tfim_z_measurements") / f"{stem}.json"
    target = target_distribution_from_npz(str(npz_path), use_exact=True)
    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    return {
        "L_MF_proxy": float(np.sum(target * np.log(np.maximum(target, 1.0e-300)))),
        "tfim_energy_model": metadata["energy_exact_diagonalization"],
        "x_magnetization_model": float(np.mean(metadata["observables_exact"]["mean_x"])),
        "z_magnetization_model": float(np.mean(np.abs(metadata["observables_exact"]["mean_z"]))),
        "zz_nearest_model": float(np.mean(metadata["observables_exact"]["zz_nearest"])),
    }


def plot_sweep(args, runs: list[dict]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    panels = [
        ("L_MF_proxy", "Mean-field likelihood proxy", "L_MF_proxy"),
        ("tfim_energy_model", "TFIM energy diagnostic", "energy"),
        ("x_magnetization_model", "Transverse magnetization diagnostic", "site-averaged <X>"),
        ("z_magnetization_model", "Visible Z magnetization diagnostic", "site-averaged |<Z>|"),
        ("zz_nearest_model", "Nearest-neighbor ZZ diagnostic", "bond-averaged <Z_i Z_i+1>"),
        ("exact_minus_L_MF_proxy", "Exact likelihood minus MF proxy", "exact_L_q - L_MF_proxy"),
    ]
    fields = np.asarray(args.g_values, dtype=np.float64)
    teacher_rows = [teacher_values(args, field) for field in args.g_values]
    for model in args.models:
        model_runs = [run for run in runs if run["model"] == model]
        model_runs.sort(key=lambda run: run["field"])
        finals = [run["metrics"] for run in model_runs]
        for ax, (metric, title, ylabel) in zip(axes.flat, panels, strict=True):
            ax.plot(
                fields,
                [row[metric][-1] for row in finals],
                marker=MARKERS[model],
                color=COLORS[model],
                label=MODEL_LABELS[model],
                linewidth=1.9,
            )
            if metric == "L_MF_proxy":
                ax.plot(
                    fields,
                    [row["exact_L_q"][-1] for row in finals],
                    linestyle="--",
                    color=COLORS[model],
                    alpha=0.55,
                    linewidth=1.4,
                )
            ax.set_title(title)
            ax.set_xlabel("teacher field g, with J=1")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
    for ax, (metric, _, _) in zip(axes.flat, panels, strict=True):
        if metric in teacher_rows[0]:
            ax.plot(fields, [row[metric] for row in teacher_rows], "k--", label="TFIM teacher")
    axes[0, 0].plot([], [], "k-", label="MF proxy")
    axes[0, 0].plot([], [], "k--", alpha=0.55, label="exact/teacher reference")
    for ax in axes.flat:
        ax.legend(fontsize=8)
    fig.suptitle(
        f"Small-scale mean-field diagnostics on TFIM Z data, N={args.n_visible}, hidden={args.n_hidden}"
    )
    args.sweep_output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.sweep_output, dpi=180)
    plt.close(fig)
    print(args.sweep_output)


def plot_histories(args, runs: list[dict]) -> None:
    rows = [
        ("L_MF_proxy", "Mean-field likelihood proxy", "L_MF"),
        ("tfim_energy_model", "TFIM energy diagnostic", "energy"),
        ("x_magnetization_model", "Transverse magnetization <X>", "<X>"),
        ("z_magnetization_model", "Visible Z magnetization |<Z>|", "|<Z>|"),
        ("zz_nearest_model", "Nearest-neighbor <ZZ>", "<ZZ>"),
    ]
    fig, axes = plt.subplots(
        len(rows), len(args.g_values), figsize=(14, 11), constrained_layout=True
    )
    if len(args.g_values) == 1:
        axes = axes[:, None]
    for col, field in enumerate(args.g_values):
        teacher = teacher_values(args, field)
        for model in args.models:
            run = next(run for run in runs if run["field"] == field and run["model"] == model)
            metrics = run["metrics"]
            for row_index, (metric, title, ylabel) in enumerate(rows):
                ax = axes[row_index, col]
                ax.plot(
                    metrics["epoch"],
                    metrics[metric],
                    color=COLORS[model],
                    label=MODEL_LABELS[model],
                    linewidth=1.8,
                    )
                if metric == "L_MF_proxy":
                    ax.plot(
                        metrics["epoch"],
                        metrics["exact_L_q"],
                        color=COLORS[model],
                        linestyle="--",
                        alpha=0.55,
                        linewidth=1.2,
                    )
                if metric in teacher:
                    ax.axhline(teacher[metric], color="black", linestyle="--", linewidth=1.1)
                ax.set_title(f"{title}, g={field:.1f}")
                ax.set_xlabel("training epoch")
                ax.grid(alpha=0.25)
                if col == 0:
                    ax.set_ylabel(ylabel)
                if row_index == 0 and col == len(args.g_values) - 1:
                    ax.legend(fontsize=8)
    fig.suptitle(
        f"Mean-field training histories on TFIM Z data, N={args.n_visible}, hidden={args.n_hidden}"
    )
    args.history_output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.history_output, dpi=180)
    plt.close(fig)
    print(args.history_output)


def main() -> None:
    args = parse_args()
    runs = load_runs(args)
    plot_sweep(args, runs)
    plot_histories(args, runs)


if __name__ == "__main__":
    main()
