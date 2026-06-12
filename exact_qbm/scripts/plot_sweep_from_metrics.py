"""Plot final sweep diagnostics from existing exact-QBM metric files."""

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
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def metrics_path(n_visible: int, n_hidden: int, coupling: float, field: float, model: str) -> Path:
    return Path("results/exact_qbm") / (
        f"N{n_visible:03d}_H{n_hidden:03d}_J{coupling:.3f}_g{field:.3f}_{model}"
    ) / "metrics.csv"


def data_stem(n_visible: int, coupling: float, field: float, n_samples: int, seed: int) -> str:
    return (
        f"tfim_obc_N{n_visible:03d}_J{coupling:.3f}_g{field:.3f}_"
        f"M{n_samples:06d}_seed{seed:03d}_ed"
    )


def read_final(path: Path) -> dict[str, float]:
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    final = {key: float(value) for key, value in rows[-1].items()}
    n_bonds = int(round(final.get("n_bonds", 0.0))) if "n_bonds" in final else None
    if n_bonds is None or n_bonds <= 0:
        # Existing metric files predate this diagnostic. For OBC TFIM,
        # E_ZZ = -J * sum_i <Z_i Z_{i+1}>.
        n_bonds = None
    return final


def teacher(args, field: float) -> dict[str, float]:
    stem = data_stem(args.n_visible, args.J, field, args.M, args.data_seed)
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
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    panels = [
        ("train_log_likelihood", "Exact target log-likelihood", "log likelihood"),
        ("tfim_energy_model", "TFIM energy diagnostic", "energy"),
        ("x_magnetization_model", "Transverse magnetization diagnostic", "site-averaged <X>"),
        ("z_magnetization_model", "Visible Z magnetization diagnostic", "site-averaged |<Z>|"),
        ("zz_nearest_model", "Nearest-neighbor ZZ diagnostic", r"bond-averaged $\langle Z_i Z_{i+1}\rangle$"),
    ]
    fields = np.asarray(args.g_values)
    teacher_rows = [teacher(args, field) for field in args.g_values]
    for model in args.models:
        finals = [
            read_final(metrics_path(args.n_visible, args.n_hidden, args.J, field, model))
            for field in args.g_values
        ]
        for row in finals:
            row["zz_nearest_model"] = -row["tfim_energy_diagonal_part"] / (
                args.J * (args.n_visible - 1)
            )
        for ax, (metric, title, ylabel) in zip(axes.flat, panels):
            ax.plot(
                fields,
                [row[metric] for row in finals],
                marker=MARKERS[model],
                color=COLORS[model],
                label=MODEL_LABELS[model],
            )
            ax.set_title(title)
            ax.set_xlabel("teacher field g, with J=1")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
    for ax, (metric, _, _) in zip(axes.flat, panels):
        ax.plot(fields, [row[metric] for row in teacher_rows], "k--", label="TFIM teacher")
        ax.legend(fontsize=8)
    for ax in axes.flat[len(panels) :]:
        ax.axis("off")
    fig.suptitle(
        f"Exact small-model training on TFIM Z data, N={args.n_visible}, hidden={args.n_hidden}"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    print(args.output)


if __name__ == "__main__":
    main()
