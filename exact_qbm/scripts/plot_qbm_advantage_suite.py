"""Collect and plot the QBM advantage suite outputs."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np


RUN_RE = re.compile(
    r"N(?P<n_visible>\d+)_H(?P<n_hidden>\d+)_J(?P<J>\d+\.\d+)_g(?P<g>\d+\.\d+)"
    r"(?:_hz(?P<hz>\d+\.\d+))?_(?P<model>.+)"
)
MODELS = ["rbm", "qbm_latent_transverse"]
LABELS = {"rbm": "RBM", "qbm_latent_transverse": "latent-QBM"}
COLORS = {"rbm": "#2f80ed", "qbm_latent_transverse": "#2fbf71"}


def parse_args():
    parser = ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/qbm_advantage_suite/mean_field_large"),
    )
    parser.add_argument("--n-visible", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/qbm_advantage_suite"),
    )
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def final_metrics(path: Path) -> dict[str, float]:
    with np.load(path) as data:
        return {
            key: float(np.asarray(data[key])[-1])
            for key in data.files
            if np.asarray(data[key]).dtype.kind in "fiu"
        }


def collect_capacity_rows(results_dir: Path, n_visible: int | None) -> list[dict]:
    rows = []
    pattern = f"N{n_visible:03d}_H*_J*_g*_*" if n_visible is not None else "N*_H*_J*_g*_*"
    for directory in sorted(results_dir.glob(pattern)):
        match = RUN_RE.fullmatch(directory.name)
        if match is None:
            continue
        model = match.group("model")
        if model not in MODELS:
            continue
        metrics_path = directory / "metrics.npz"
        config_path = directory / "run_config.json"
        if not metrics_path.exists() or not config_path.exists():
            continue
        metrics = final_metrics(metrics_path)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        teacher = config["teacher"]
        rel_energy = metrics.get("rel_energy_error", np.nan)
        rel_x = metrics.get("rel_x_error", np.nan)
        rel_z = metrics.get("rel_z_error", np.nan)
        rel_zz = metrics.get("rel_zz_error", np.nan)
        rel_values = np.asarray([rel_energy, rel_x, rel_z, rel_zz], dtype=np.float64)
        finite_rel = rel_values[np.isfinite(rel_values)]
        rows.append(
            {
                "n_visible": int(match.group("n_visible")),
                "n_hidden": int(match.group("n_hidden")),
                "g": float(match.group("g")),
                "hz": float(match.group("hz") or 0.0),
                "model": model,
                "tfim_energy_model": metrics["tfim_energy_model"],
                "tfim_energy_teacher": teacher["tfim_energy_teacher"],
                "x_magnetization_model": metrics["x_magnetization_model"],
                "x_magnetization_teacher": teacher["x_magnetization_teacher"],
                "z_magnetization_model": metrics["z_magnetization_model"],
                "z_magnetization_teacher": teacher["z_magnetization_teacher"],
                "zz_nearest_model": metrics["zz_nearest_model"],
                "zz_nearest_teacher": teacher["zz_nearest_teacher"],
                "gradient_norm": metrics["gradient_norm"],
                "rel_energy_error": rel_energy,
                "rel_x_error": rel_x,
                "rel_z_error": rel_z,
                "rel_zz_error": rel_zz,
                "aggregate_relative_observable_error": float(
                    np.sqrt(np.mean(finite_rel * finite_rel)) if finite_rel.size else np.nan
                ),
            }
        )
    return sorted(rows, key=lambda row: (row["n_hidden"], row["g"], row["model"]))


def plot_capacity(output_dir: Path, rows: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    hidden_values = sorted({row["n_hidden"] for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for model in MODELS:
        model_rows = [row for row in rows if row["model"] == model]
        mean_error = []
        mean_grad = []
        for hidden in hidden_values:
            selected = [row for row in model_rows if row["n_hidden"] == hidden]
            mean_error.append(np.nanmean([row["aggregate_relative_observable_error"] for row in selected]))
            mean_grad.append(np.mean([row["gradient_norm"] for row in selected]))
        axes[0].plot(hidden_values, mean_error, marker="o", color=COLORS[model], label=LABELS[model])
        axes[1].plot(hidden_values, mean_grad, marker="o", color=COLORS[model], label=LABELS[model])
    axes[0].set_title("Mean relative observable error")
    axes[0].set_xlabel("hidden units")
    axes[0].set_ylabel("average over g")
    axes[1].set_title("Gradient norm")
    axes[1].set_xlabel("hidden units")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(output_dir / "mean_field_large_capacity_summary.png", dpi=180)
    plt.close(fig)

    fields = sorted({row["g"] for row in rows})
    fig, axes = plt.subplots(1, len(fields), figsize=(5 * len(fields), 4), constrained_layout=True)
    if len(fields) == 1:
        axes = [axes]
    for ax, field in zip(axes, fields, strict=True):
        for model in MODELS:
            selected = [
                row for row in rows if row["model"] == model and row["g"] == field
            ]
            ax.plot(
                [row["n_hidden"] for row in selected],
                [row["aggregate_relative_observable_error"] for row in selected],
                marker="o",
                color=COLORS[model],
                label=LABELS[model],
            )
        ax.set_title(f"g={field:g}")
        ax.set_xlabel("hidden units")
        ax.set_ylabel("aggregate relative error")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(output_dir / "mean_field_large_capacity_by_field.png", dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rows = collect_capacity_rows(args.results_dir, args.n_visible)
    if not rows:
        raise SystemExit(f"no suite runs found in {args.results_dir}")
    write_csv(args.results_dir / "capacity_summary.csv", rows)
    plot_capacity(args.output_dir, rows)
    print(args.results_dir / "capacity_summary.csv")
    print(args.output_dir / "mean_field_large_capacity_summary.png")
    print(args.output_dir / "mean_field_large_capacity_by_field.png")


if __name__ == "__main__":
    main()
