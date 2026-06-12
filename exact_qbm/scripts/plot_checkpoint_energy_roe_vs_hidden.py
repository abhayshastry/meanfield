"""Plot checkpointed relative energy error versus hidden units."""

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
    parser.add_argument("--checkpoint-csv", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--g", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = parse_args()
    rows = load_rows(args.checkpoint_csv)
    rows = [row for row in rows if abs(float(row["g"]) - args.g) < 1.0e-12]
    if not rows:
        raise SystemExit(f"no rows found for g={args.g} in {args.checkpoint_csv}")
    rows = [row for row in rows if int(float(row["epoch"])) == args.epoch]
    if not rows:
        raise SystemExit(f"no rows found for epoch={args.epoch} and g={args.g}")

    hidden_values = sorted({int(row["n_hidden"]) for row in rows})
    fig, ax = plt.subplots(figsize=(7.0, 4.8), constrained_layout=True)

    for model in MODELS:
        chunk = [row for row in rows if row["model"] == model]
        if not chunk:
            continue
        chunk = sorted(chunk, key=lambda row: int(row["n_hidden"]))
        xs = [int(row["n_hidden"]) for row in chunk]
        ys = [float(row["selected_rel_energy_error"]) for row in chunk]
        ax.plot(xs, ys, marker="o", color=COLORS[model], label=LABELS[model])

    ax.set_xlabel("hidden units")
    ax.set_ylabel("relative energy error")
    ax.set_title(
        f"N={int(rows[0]['n_visible'])}, g={args.g:g}: energy ROE vs hidden, epoch {args.epoch}"
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
