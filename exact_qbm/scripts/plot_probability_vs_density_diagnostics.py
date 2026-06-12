"""Compare probability-wavefunction and direct density-operator diagnostics."""

from argparse import ArgumentParser
from pathlib import Path
import json
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from exact_qbm.density_observables import (
    qbm_density_pca_observables,
    qbm_direct_density_operator_observables,
)
from exact_qbm.energy import tfim_energy_from_log_weights, z_magnetization
from exact_qbm.hamiltonians import make_model


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--n-visible", type=int, default=4)
    parser.add_argument("--n-hidden", type=int, default=2)
    parser.add_argument("--model", default="qbm_all_transverse")
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--g-values", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/probability_vs_density_diagnostics_N004_H002.png"),
    )
    return parser.parse_args()


def run_dir(n_visible: int, n_hidden: int, coupling: float, field: float, model: str) -> Path:
    return Path("results/exact_qbm") / (
        f"N{n_visible:03d}_H{n_hidden:03d}_J{coupling:.3f}_g{field:.3f}_{model}"
    )


def teacher_metadata(n_visible: int, coupling: float, field: float) -> dict:
    path = Path("data/tfim_z_measurements") / (
        f"tfim_obc_N{n_visible:03d}_J{coupling:.3f}_g{field:.3f}_"
        "M010000_seed000_ed.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    probability_rows = []
    density_rows = []
    pca_rows = []
    teacher_rows = []
    for field in args.g_values:
        directory = run_dir(args.n_visible, args.n_hidden, args.J, field, args.model)
        config = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
        theta = np.load(directory / "params_final.npz")["theta"]
        spec = make_model(config["model"], config["n_visible"], config["n_hidden"])

        probability_energy = tfim_energy_from_log_weights(
            spec.log_weights(theta), args.n_visible, args.J, field
        )
        probability_model = spec.visible_probability(theta)
        probability_rows.append(
            {
                "field": field,
                "energy": probability_energy["energy"],
                "diagonal": probability_energy["diagonal"],
                "transverse": probability_energy["transverse"],
                "x": probability_energy["x_magnetization"],
                "z": z_magnetization(probability_model, args.n_visible),
            }
        )

        density = qbm_direct_density_operator_observables(
            theta,
            spec.terms,
            spec.dims,
            coupling=args.J,
            field=field,
        )
        density_rows.append(
            {
                "field": field,
                "energy": density["tfim_energy"],
                "diagonal": density["tfim_energy_diagonal_part"],
                "transverse": density["tfim_energy_transverse_part"],
                "x": density["x_magnetization"],
                "z": density["z_magnetization"],
            }
        )

        pca = qbm_density_pca_observables(
            theta,
            spec.terms,
            spec.dims,
            coupling=args.J,
            field=field,
        )
        pca_rows.append(
            {
                "field": field,
                "energy": pca["tfim_energy"],
                "diagonal": pca["tfim_energy_diagonal_part"],
                "transverse": pca["tfim_energy_transverse_part"],
                "x": pca["x_magnetization"],
                "z": pca["z_magnetization"],
                "weight": pca["pca_weight"],
            }
        )

        metadata = teacher_metadata(args.n_visible, args.J, field)
        teacher_rows.append(
            {
                "field": field,
                "energy": metadata["energy_exact_diagonalization"],
                "x": float(np.mean(metadata["observables_exact"]["mean_x"])),
                "z": float(np.mean(np.abs(metadata["observables_exact"]["mean_z"]))),
            }
        )

    plot(args, probability_rows, density_rows, pca_rows, teacher_rows)
    print(args.output)
    for p_row, d_row, pca_row in zip(probability_rows, density_rows, pca_rows, strict=True):
        print(
            f"g={p_row['field']:.1f}: "
            f"prob E={p_row['energy']:.6f}, direct E={d_row['energy']:.6f}, "
            f"PCA E={pca_row['energy']:.6f}; "
            f"prob X={p_row['x']:.6f}, direct X={d_row['x']:.6f}, "
            f"PCA X={pca_row['x']:.6f}; "
            f"PCA weight={pca_row['weight']:.6f}"
        )


def plot(
    args,
    probability_rows: list[dict],
    density_rows: list[dict],
    pca_rows: list[dict],
    teacher_rows: list[dict],
) -> None:
    fields = np.asarray([row["field"] for row in probability_rows])
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    panels = [
        ("energy", "TFIM energy"),
        ("diagonal", "Diagonal energy part"),
        ("transverse", "Transverse energy part"),
        ("x", "Site-averaged <X>"),
    ]
    for ax, (key, title) in zip(axes.flat, panels, strict=True):
        ax.plot(
            fields,
            [row[key] for row in probability_rows],
            "o-",
            label="probability route",
            color="#2f80ed",
        )
        ax.plot(
            fields,
            [row[key] for row in density_rows],
            "s-",
            label="direct density operator",
            color="#d65f9e",
        )
        ax.plot(
            fields,
            [row[key] for row in pca_rows],
            "^-",
            label="density PCA",
            color="#2fbf71",
        )
        if key in {"energy", "x"}:
            ax.plot(
                fields,
                [row[key] for row in teacher_rows],
                "k--",
                label="TFIM teacher",
            )
        ax.set_title(title)
        ax.set_xlabel("teacher field g, with J=1")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(
        f"Probability vs density diagnostics, {args.model}, N={args.n_visible}, hidden={args.n_hidden}"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
