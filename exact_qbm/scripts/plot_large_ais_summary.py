"""Plot large-system AIS rows against the corresponding IS diagnostics."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt


MODELS = ["rbm", "qbm_latent_transverse"]
LABELS = {"rbm": "RBM", "qbm_latent_transverse": "latent-QBM"}
COLORS = {"rbm": "#2f80ed", "qbm_latent_transverse": "#2fbf71"}
MARKERS = {"is": "o", "ais": "s"}


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--trace-input", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        rows = []
        for row in csv.DictReader(handle):
            converted = {}
            for key, value in row.items():
                if key in {"model", "proposal", "method"}:
                    converted[key] = value
                else:
                    converted[key] = float(value)
            rows.append(converted)
    return rows


def plot_metric_by_field(rows: list[dict], output: Path, *, metric_is: str, metric_ais: str, ylabel: str, logy: bool) -> None:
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
            if not selected:
                continue
            hidden = [row["n_hidden"] for row in selected]
            ax.plot(
                hidden,
                [row[metric_is] for row in selected],
                linestyle="--",
                marker=MARKERS["is"],
                color=COLORS[model],
                label=f"{LABELS[model]} IS",
            )
            ax.plot(
                hidden,
                [row[metric_ais] for row in selected],
                linestyle="-",
                marker=MARKERS["ais"],
                color=COLORS[model],
                label=f"{LABELS[model]} AIS",
            )
        ax.set_title(f"g={field:g}")
        ax.set_xlabel("hidden units")
        ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale("log")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_observables(rows: list[dict], output: Path) -> None:
    metrics = [
        ("x_magnetization", "<X>"),
        ("z_magnetization_mean", "<Z>"),
        ("zz_nearest_mean", "<ZZ>"),
    ]
    fields = sorted({row["g"] for row in rows})
    fig, axes = plt.subplots(len(metrics), len(fields), figsize=(5 * len(fields), 9), constrained_layout=True)
    if len(fields) == 1:
        axes = [[ax] for ax in axes]
    for row_index, (metric, ylabel) in enumerate(metrics):
        for col, field in enumerate(fields):
            ax = axes[row_index][col]
            for model in MODELS:
                selected = sorted(
                    [row for row in rows if row["g"] == field and row["model"] == model],
                    key=lambda row: row["n_hidden"],
                )
                if not selected:
                    continue
                hidden = [row["n_hidden"] for row in selected]
                ax.plot(
                    hidden,
                    [row[f"is_{metric}"] for row in selected],
                    linestyle="--",
                    marker=MARKERS["is"],
                    color=COLORS[model],
                    label=f"{LABELS[model]} IS",
                )
                ax.plot(
                    hidden,
                    [row[f"ais_{metric}"] for row in selected],
                    linestyle="-",
                    marker=MARKERS["ais"],
                    color=COLORS[model],
                    label=f"{LABELS[model]} AIS",
                )
            teacher = next(row[f"teacher_{metric}"] for row in rows if row["g"] == field)
            ax.axhline(teacher, color="black", linestyle=":", linewidth=1.4, label="teacher")
            ax.set_title(f"{ylabel}, g={field:g}")
            ax.set_xlabel("hidden units")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
            if row_index == 0:
                ax.legend(fontsize=7)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_trace(trace_rows: list[dict], output: Path) -> None:
    if not trace_rows:
        return
    fields = sorted({row["g"] for row in trace_rows})
    fig, axes = plt.subplots(1, len(fields), figsize=(5 * len(fields), 4), constrained_layout=True)
    if len(fields) == 1:
        axes = [axes]
    for ax, field in zip(axes, fields, strict=True):
        for model in MODELS:
            hidden_values = sorted({row["n_hidden"] for row in trace_rows if row["g"] == field and row["model"] == model})
            for n_hidden in hidden_values:
                selected = sorted(
                    [
                        row
                        for row in trace_rows
                        if row["g"] == field and row["model"] == model and row["n_hidden"] == n_hidden
                    ],
                    key=lambda row: row["beta"],
                )
                ax.plot(
                    [row["beta"] for row in selected],
                    [row["ess_fraction"] for row in selected],
                    color=COLORS[model],
                    alpha=0.4,
                    label=f"{LABELS[model]} H={n_hidden:g}",
                )
        ax.set_title(f"g={field:g}")
        ax.set_xlabel("beta")
        ax.set_ylabel("AIS ESS fraction")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=6)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rows = read_rows(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_metric_by_field(
        rows,
        args.output_dir / "visible_ais_vs_is_energy_error_by_field.png",
        metric_is="is_rel_energy_error",
        metric_ais="ais_rel_energy_error",
        ylabel="relative energy error",
        logy=True,
    )
    plot_metric_by_field(
        rows,
        args.output_dir / "visible_ais_vs_is_mse_by_field.png",
        metric_is="is_mse_vs_teacher",
        metric_ais="ais_mse_vs_teacher",
        ylabel="MSE vs teacher",
        logy=True,
    )
    plot_metric_by_field(
        rows,
        args.output_dir / "visible_ais_vs_is_ess_by_field.png",
        metric_is="is_ess_fraction",
        metric_ais="ess_fraction",
        ylabel="ESS fraction",
        logy=True,
    )
    plot_observables(rows, args.output_dir / "visible_ais_vs_is_observables.png")
    if args.trace_input is not None and args.trace_input.exists():
        plot_trace(read_rows(args.trace_input), args.output_dir / "visible_ais_trace_ess.png")
    print(args.output_dir / "visible_ais_vs_is_energy_error_by_field.png")
    print(args.output_dir / "visible_ais_vs_is_mse_by_field.png")
    print(args.output_dir / "visible_ais_vs_is_ess_by_field.png")
    print(args.output_dir / "visible_ais_vs_is_observables.png")
    if args.trace_input is not None:
        print(args.output_dir / "visible_ais_trace_ess.png")


if __name__ == "__main__":
    main()
