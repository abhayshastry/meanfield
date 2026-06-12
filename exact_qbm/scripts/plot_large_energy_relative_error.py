"""Plot relative energy error across epochs for large mean-field sweeps."""

from argparse import ArgumentParser
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np


MODELS = ["rbm", "qbm_latent_transverse"]
LABELS = {"rbm": "RBM", "qbm_latent_transverse": "latent-QBM"}
COLORS = {"rbm": "#2f80ed", "qbm_latent_transverse": "#2fbf71"}
LINESTYLES = {20: "-", 40: "--", 60: "-.", 80: ":"}


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-visible", type=int, required=True)
    return parser.parse_args()


def load_metrics(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def find_runs(results_dir: Path, n_visible: int) -> list[Path]:
    return sorted(results_dir.glob(f"N{n_visible:03d}_H*_J*_g*_*"))


def parse_run_name(name: str) -> dict[str, str] | None:
    parts = name.split("_")
    try:
        n_hidden = int(parts[1][1:])
        g = float(parts[3][1:])
    except (IndexError, ValueError):
        return None
    model = "_".join(parts[4:])
    if model not in MODELS:
        return None
    return {"n_hidden": n_hidden, "g": g, "model": model}


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for directory in find_runs(args.results_dir, args.n_visible):
        parsed = parse_run_name(directory.name)
        if parsed is None:
            continue
        metrics_path = directory / "metrics.npz"
        if not metrics_path.exists():
            continue
        metrics = load_metrics(metrics_path)
        if "rel_energy_error" not in metrics or "epoch" not in metrics:
            continue
        runs.append({**parsed, "metrics": metrics})
    if not runs:
        raise SystemExit(f"no runs with rel_energy_error found in {args.results_dir}")

    fields = sorted({run["g"] for run in runs})
    fig, axes = plt.subplots(1, len(fields), figsize=(5 * len(fields), 4), constrained_layout=True)
    if len(fields) == 1:
        axes = [axes]
    for ax, field in zip(axes, fields, strict=True):
        for model in MODELS:
            model_runs = sorted(
                [run for run in runs if run["g"] == field and run["model"] == model],
                key=lambda run: run["n_hidden"],
            )
            for run in model_runs:
                hidden = run["n_hidden"]
                ax.plot(
                    run["metrics"]["epoch"],
                    run["metrics"]["rel_energy_error"],
                    color=COLORS[model],
                    linestyle=LINESTYLES.get(hidden, "-"),
                    label=f"{LABELS[model]} H={hidden}",
                )
        ax.set_title(f"relative energy error, g={field:g}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("relative energy error")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.savefig(args.output_dir / "relative_energy_error_by_epoch_by_g.png", dpi=180)
    plt.close(fig)

    for field in fields:
        fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
        for model in MODELS:
            model_runs = sorted(
                [run for run in runs if run["g"] == field and run["model"] == model],
                key=lambda run: run["n_hidden"],
            )
            for run in model_runs:
                hidden = run["n_hidden"]
                ax.plot(
                    run["metrics"]["epoch"],
                    run["metrics"]["rel_energy_error"],
                    color=COLORS[model],
                    linestyle=LINESTYLES.get(hidden, "-"),
                    label=f"{LABELS[model]} H={hidden}",
                )
        ax.set_title(f"relative energy error across epochs, g={field:g}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("relative energy error")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
        out = args.output_dir / f"relative_energy_error_by_epoch_g{field:0.3f}.png"
        fig.savefig(out, dpi=180)
        plt.close(fig)
        print(out)

    print(args.output_dir / "relative_energy_error_by_epoch_by_g.png")


if __name__ == "__main__":
    main()
