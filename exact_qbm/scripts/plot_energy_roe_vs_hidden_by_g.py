"""Plot relative energy ROE versus hidden units, split by field value g."""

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


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--capacity-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = parse_args()
    rows = load_rows(args.capacity_csv)
    if not rows:
        raise SystemExit(f"no rows found in {args.capacity_csv}")

    fields = sorted({float(row["g"]) for row in rows})
    fig, axes = plt.subplots(1, len(fields), figsize=(5.2 * len(fields), 4.2), constrained_layout=True)
    if len(fields) == 1:
        axes = [axes]

    for ax, field in zip(axes, fields, strict=True):
        field_rows = [row for row in rows if abs(float(row["g"]) - field) < 1.0e-12]
        hidden_values = sorted({int(row["n_hidden"]) for row in field_rows})
        for model in MODELS:
            xs = []
            ys = []
            for hidden in hidden_values:
                match = [row for row in field_rows if int(row["n_hidden"]) == hidden and row["model"] == model]
                if not match:
                    continue
                xs.append(hidden)
                ys.append(float(match[0]["rel_energy_error"]))
            if xs:
                ax.plot(xs, ys, marker="o", color=COLORS[model], label=LABELS[model])
        ax.set_title(f"g={field:g}")
        ax.set_xlabel("hidden units")
        ax.set_ylabel("relative energy error")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
