"""Plot relative energy error versus hidden units for a fixed-field sweep."""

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
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--g", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = parse_args()
    rows = load_rows(args.summary_csv)
    rows = [row for row in rows if abs(float(row["g"]) - args.g) < 1.0e-12]
    if not rows:
        raise SystemExit(f"no rows found for g={args.g} in {args.summary_csv}")

    hidden_values = sorted({int(row["n_hidden"]) for row in rows})
    fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    for model in MODELS:
        xs = []
        ys = []
        for hidden in hidden_values:
            match = [row for row in rows if int(row["n_hidden"]) == hidden and row["model"] == model]
            if not match:
                continue
            xs.append(hidden)
            ys.append(float(match[0]["rel_energy_error"]))
        if xs:
            ax.plot(xs, ys, marker="o", color=COLORS[model], label=LABELS[model])

    ax.set_xlabel("hidden units")
    ax.set_ylabel("relative energy error")
    ax.set_title(f"N={int(rows[0]['n_visible'])}, g={args.g:g}: relative energy error vs hidden units")
    ax.grid(alpha=0.25)
    ax.legend()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
