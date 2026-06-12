"""Plot exact RBM/QBM training histories with TFIM teacher benchmarks."""

import argparse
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


MODELS = [
    ("rbm", "RBM"),
    ("qbm_all_transverse", "QBM, X on all sites"),
    ("qbm_latent_transverse", "QBM, X on latent sites"),
]
MODEL_LABELS = dict(MODELS)
COLORS = {
    "rbm": "#2f80ed",
    "qbm_all_transverse": "#d65f9e",
    "qbm_latent_transverse": "#2fbf71",
}


def parse_args() -> argparse.Namespace:
    parser = ArgumentParser()
    parser.add_argument("--n-visible", type=int, default=6)
    parser.add_argument("--n-hidden", type=int, default=4)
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
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/exact_qbm_training_histories_N006_H004.png"),
    )
    return parser.parse_args()


def data_stem(n_visible: int, coupling: float, field: float, n_samples: int, seed: int) -> str:
    return (
        f"tfim_obc_N{n_visible:03d}_J{coupling:.3f}_g{field:.3f}_"
        f"M{n_samples:06d}_seed{seed:03d}_ed"
    )


def run_dir(n_visible: int, n_hidden: int, coupling: float, field: float, model: str) -> Path:
    return Path("results/exact_qbm") / (
        f"N{n_visible:03d}_H{n_hidden:03d}_J{coupling:.3f}_g{field:.3f}_{model}"
    )


def read_metrics(path: Path) -> dict[str, np.ndarray]:
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    keys = rows[0].keys()
    metrics = {key: np.asarray([float(row[key]) for row in rows]) for key in keys}
    return metrics


def teacher_values(
    *, n_visible: int, coupling: float, field: float, n_samples: int, seed: int
) -> dict[str, float]:
    stem = data_stem(n_visible, coupling, field, n_samples, seed)
    npz_path = Path("data/tfim_z_measurements") / f"{stem}.npz"
    json_path = Path("data/tfim_z_measurements") / f"{stem}.json"
    target = target_distribution_from_npz(str(npz_path), use_exact=True)
    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    return {
        "train_log_likelihood": float(np.sum(target * np.log(np.maximum(target, 1.0e-300)))),
        "tfim_energy_model": metadata["energy_exact_diagonalization"],
        "x_magnetization_model": float(np.mean(metadata["observables_exact"]["mean_x"])),
        "z_magnetization_model": float(np.mean(np.abs(metadata["observables_exact"]["mean_z"]))),
        "zz_nearest_model": float(np.mean(metadata["observables_exact"]["zz_nearest"])),
    }


def main() -> None:
    args = parse_args()
    rows = [
        ("train_log_likelihood", "Log-likelihood"),
        ("tfim_energy_model", "TFIM energy diagnostic"),
        ("x_magnetization_model", "Transverse magnetization <X>"),
        ("z_magnetization_model", "Visible Z magnetization |<Z>|"),
        ("zz_nearest_model", "Nearest-neighbor <ZZ>"),
    ]
    fig, axes = plt.subplots(
        len(rows), len(args.g_values), figsize=(14, 10), constrained_layout=True
    )
    for col, field in enumerate(args.g_values):
        teacher = teacher_values(
            n_visible=args.n_visible,
            coupling=args.J,
            field=field,
            n_samples=args.M,
            seed=args.data_seed,
        )
        for model in args.models:
            label = MODEL_LABELS[model]
            metrics_path = run_dir(
                args.n_visible, args.n_hidden, args.J, field, model
            ) / "metrics.csv"
            metrics = read_metrics(metrics_path)
            metrics["zz_nearest_model"] = -metrics["tfim_energy_diagonal_part"] / (
                args.J * (args.n_visible - 1)
            )
            for row_index, (metric, title) in enumerate(rows):
                ax = axes[row_index, col]
                ax.plot(
                    metrics["epoch"],
                    metrics[metric],
                    color=COLORS[model],
                    label=label,
                    linewidth=1.8,
                )
                ax.axhline(teacher[metric], color="black", linestyle="--", linewidth=1.2)
                ax.set_title(f"{title}, g={field:.1f}")
                ax.set_xlabel("training epoch")
                ax.grid(alpha=0.25)
                if col == 0:
                    ax.set_ylabel(title)
                if row_index == 0 and col == len(args.g_values) - 1:
                    ax.legend(fontsize=8)
    fig.suptitle(
        f"Exact training histories with TFIM teacher benchmarks, N={args.n_visible}, hidden={args.n_hidden}"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    print(args.output)


if __name__ == "__main__":
    main()
