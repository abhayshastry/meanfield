"""Plot RBM-CD vs latent-transverse QBM-QCD checkpoint ROE comparisons."""

from __future__ import annotations

from argparse import ArgumentParser
import csv
from pathlib import Path

import matplotlib.pyplot as plt


LABELS = {"rbm_cd": "RBM-CD", "qbm_qcd": "latent-QBM QCD"}
COLORS = {"rbm_cd": "#2f80ed", "qbm_qcd": "#2fbf71"}
MARKERS = {"rbm_cd": "o", "qbm_qcd": "s"}


def parse_args():
    parser = ArgumentParser()
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("results/qucumber_qcd/tfim_N020_g070_g100_g200/summary_checkpoints.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/qucumber_qcd/tfim_N020_g070_g100_g200"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_rows(args.summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metrics = [
        ("energy_roe", "Energy ROE"),
        ("x_magnetization_roe", "Transverse magnetization ROE"),
        ("zz_nearest_roe", "Nearest-neighbor ZZ ROE"),
    ]
    fields = sorted({row["field"] for row in rows})
    fig, axes = plt.subplots(
        len(metrics),
        len(fields),
        figsize=(4.5 * len(fields), 3.2 * len(metrics)),
        sharex=True,
        constrained_layout=True,
    )
    if len(metrics) == 1:
        axes = axes[None, :]
    if len(fields) == 1:
        axes = axes[:, None]

    for col, field in enumerate(fields):
        field_rows = [row for row in rows if row["field"] == field]
        for row, (metric, title) in enumerate(metrics):
            ax = axes[row, col]
            for model in ["rbm_cd", "qbm_qcd"]:
                sub = sorted(
                    [item for item in field_rows if item["model"] == model],
                    key=lambda item: item["epoch"],
                )
                ax.plot(
                    [item["epoch"] for item in sub],
                    [item[metric] for item in sub],
                    marker=MARKERS[model],
                    color=COLORS[model],
                    label=LABELS[model],
                )
            ax.set_yscale("log")
            ax.grid(alpha=0.25)
            ax.set_title(f"g={field:g}: {title}")
            ax.set_xlabel("epoch")
            ax.set_ylabel("relative observable error")
            ax.legend(fontsize=8)

    out = args.output_dir / "roe_vs_epoch_by_field.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)

    final_rows = []
    for field in fields:
        for model in ["rbm_cd", "qbm_qcd"]:
            sub = sorted(
                [
                    item
                    for item in rows
                    if item["field"] == field and item["model"] == model
                ],
                key=lambda item: item["epoch"],
            )
            if sub:
                final_rows.append(sub[-1])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for ax, (metric, title) in zip(axes, metrics, strict=True):
        for model in ["rbm_cd", "qbm_qcd"]:
            sub = sorted(
                [item for item in final_rows if item["model"] == model],
                key=lambda item: item["field"],
            )
            ax.plot(
                [item["field"] for item in sub],
                [item[metric] for item in sub],
                marker=MARKERS[model],
                color=COLORS[model],
                label=LABELS[model],
            )
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
        ax.set_title(f"Final {title}")
        ax.set_xlabel("teacher field g")
        ax.set_ylabel("relative observable error")
        ax.legend(fontsize=8)
    final_out = args.output_dir / "final_roe_vs_field.png"
    fig.savefig(final_out, dpi=180)
    plt.close(fig)

    print(out)
    print(final_out)


def read_rows(path: Path) -> list[dict[str, float | str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            parsed: dict[str, float | str] = {}
            for key, value in row.items():
                if value is None or value == "":
                    parsed[key] = value
                    continue
                try:
                    parsed[key] = float(value)
                except ValueError:
                    parsed[key] = value
            rows.append(parsed)
    return rows

if __name__ == "__main__":
    main()
