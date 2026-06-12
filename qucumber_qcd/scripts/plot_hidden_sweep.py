"""Plot final RBM-CD vs QBM-QCD ROE as a function of hidden units."""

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
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_rows(args.summary)
    final_rows = []
    for n_hidden in sorted({int(row["n_hidden"]) for row in rows}):
        for model in ["rbm_cd", "qbm_qcd"]:
            sub = sorted(
                [
                    row
                    for row in rows
                    if int(row["n_hidden"]) == n_hidden and row["model"] == model
                ],
                key=lambda row: row["epoch"],
            )
            if sub:
                final_rows.append(sub[-1])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    panels = [
        ("energy_roe", "Energy ROE"),
        ("x_magnetization_roe", "Transverse magnetization ROE"),
        ("zz_nearest_roe", "Nearest-neighbor ZZ ROE"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for ax, (metric, title) in zip(axes, panels, strict=True):
        for model in ["rbm_cd", "qbm_qcd"]:
            sub = sorted(
                [row for row in final_rows if row["model"] == model],
                key=lambda row: row["n_hidden"],
            )
            ax.plot(
                [row["n_hidden"] for row in sub],
                [row[metric] for row in sub],
                marker=MARKERS[model],
                color=COLORS[model],
                label=LABELS[model],
            )
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
        ax.set_xlabel("hidden units H")
        ax.set_ylabel("relative observable error")
        ax.set_title(title)
        ax.legend(fontsize=8)
    out = args.output_dir / "final_roe_vs_hidden_g1_mf_warmstart.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(out)


def read_rows(path: Path) -> list[dict[str, float | str]]:
    rows = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            parsed: dict[str, float | str] = {}
            for key, value in row.items():
                if key in {"model", "warm_start_path", "observable_estimator"}:
                    parsed[key] = value
                else:
                    parsed[key] = float(value)
            rows.append(parsed)
    return rows


if __name__ == "__main__":
    main()
