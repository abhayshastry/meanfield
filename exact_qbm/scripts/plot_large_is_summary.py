"""Plot scalable large-system IS summary CSVs."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np


MODELS = ["rbm", "qbm_latent_transverse"]
LABELS = {"rbm": "RBM", "qbm_latent_transverse": "latent-QBM"}
COLORS = {"rbm": "#2f80ed", "qbm_latent_transverse": "#2fbf71"}


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        rows = []
        for row in csv.DictReader(handle):
            converted = {}
            for key, value in row.items():
                if key == "model" or key == "proposal":
                    converted[key] = value
                else:
                    converted[key] = float(value)
            rows.append(converted)
    return rows


def main() -> None:
    args = parse_args()
    rows = read_rows(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = sorted({row["g"] for row in rows})
    fig, axes = plt.subplots(1, len(fields), figsize=(5 * len(fields), 4), constrained_layout=True)
    if len(fields) == 1:
        axes = [axes]
    for ax, field in zip(axes, fields, strict=True):
        for model in MODELS:
            selected = sorted(
                [row for row in rows if row["g"] == field and row["model"] == model],
                key=lambda row: row["n_hidden"],
            )
            ax.plot(
                [row["n_hidden"] for row in selected],
                [row["is_rel_energy_error"] for row in selected],
                marker="o",
                color=COLORS[model],
                label=LABELS[model],
            )
        ax.set_title(f"g={field:g}")
        ax.set_xlabel("hidden units")
        ax.set_ylabel("IS relative energy error")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(args.output_dir / "visible_is_energy_error_by_field.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(fields), figsize=(5 * len(fields), 4), constrained_layout=True)
    if len(fields) == 1:
        axes = [axes]
    for ax, field in zip(axes, fields, strict=True):
        for model in MODELS:
            selected = sorted(
                [row for row in rows if row["g"] == field and row["model"] == model],
                key=lambda row: row["n_hidden"],
            )
            ax.plot(
                [row["n_hidden"] for row in selected],
                [row["is_mse_vs_teacher"] for row in selected],
                marker="o",
                color=COLORS[model],
                label=LABELS[model],
            )
        ax.set_title(f"g={field:g}")
        ax.set_xlabel("hidden units")
        ax.set_ylabel("IS MSE vs teacher")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(args.output_dir / "visible_is_mse_by_field.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(fields), figsize=(5 * len(fields), 4), constrained_layout=True)
    if len(fields) == 1:
        axes = [axes]
    for ax, field in zip(axes, fields, strict=True):
        for model in MODELS:
            selected = sorted(
                [row for row in rows if row["g"] == field and row["model"] == model],
                key=lambda row: row["n_hidden"],
            )
            ax.plot(
                [row["n_hidden"] for row in selected],
                [row["ess_fraction"] for row in selected],
                marker="o",
                color=COLORS[model],
                label=LABELS[model],
            )
        ax.set_title(f"g={field:g}")
        ax.set_xlabel("hidden units")
        ax.set_ylabel("ESS fraction")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(args.output_dir / "visible_is_ess_by_field.png", dpi=180)
    plt.close(fig)
    print(args.output_dir / "visible_is_energy_error_by_field.png")
    print(args.output_dir / "visible_is_mse_by_field.png")
    print(args.output_dir / "visible_is_ess_by_field.png")


if __name__ == "__main__":
    main()
