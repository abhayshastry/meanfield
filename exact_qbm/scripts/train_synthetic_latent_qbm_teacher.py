"""Synthetic latent-QBM teacher experiment for RBM vs latent-QBM students."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from exact_qbm.hamiltonians import make_model
from exact_qbm.train_exact import train_model


MODELS = ["rbm", "qbm_latent_transverse"]


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--n-visible", type=int, default=6)
    parser.add_argument("--n-hidden", type=int, default=4)
    parser.add_argument("--teacher-seed", type=int, default=2026)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[11, 12, 13])
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--theta-scale", type=float, default=0.04)
    parser.add_argument("--teacher-scale", type=float, default=0.35)
    parser.add_argument("--teacher-gamma-scale", type=float, default=0.8)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/qbm_advantage_suite/synthetic_latent_teacher"),
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("artifacts/qbm_advantage_suite/synthetic_latent_teacher.png"),
    )
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_teacher_theta(args, spec) -> np.ndarray:
    rng = np.random.default_rng(args.teacher_seed)
    theta = args.teacher_scale * rng.normal(size=len(spec.param_names))
    for index, name in enumerate(spec.param_names):
        if name.startswith("Gamma_h"):
            theta[index] = args.teacher_gamma_scale * abs(rng.normal()) + 0.2
    return theta


def plot_results(args, rows: list[dict], teacher_ll: float) -> None:
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    x = np.arange(len(args.train_seeds), dtype=np.float64)
    width = 0.36
    for offset, model in [(-0.5 * width, "rbm"), (0.5 * width, "qbm_latent_transverse")]:
        model_rows = [row for row in rows if row["model"] == model]
        ax.bar(
            x + offset,
            [row["final_train_log_likelihood"] for row in model_rows],
            width=width,
            label=model,
        )
    ax.axhline(teacher_ll, color="black", linestyle="--", linewidth=1.2, label="teacher entropy limit")
    ax.set_xticks(x, [str(seed) for seed in args.train_seeds])
    ax.set_xlabel("training seed")
    ax.set_ylabel("final visible log-likelihood")
    ax.set_title(f"Synthetic latent-QBM teacher, N={args.n_visible}, H={args.n_hidden}")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    teacher_spec = make_model("qbm_latent_transverse", args.n_visible, args.n_hidden)
    teacher_theta = make_teacher_theta(args, teacher_spec)
    target = teacher_spec.visible_probability(teacher_theta)
    teacher_ll = float(target @ np.log(np.maximum(target, 1.0e-300)))
    args.results_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.results_dir / "teacher.npz",
        theta=teacher_theta,
        target=target,
        param_names=np.asarray(teacher_spec.param_names),
    )
    (args.results_dir / "teacher_config.json").write_text(
        json.dumps(
            {
                "teacher_model": "qbm_latent_transverse",
                "n_visible": args.n_visible,
                "n_hidden": args.n_hidden,
                "teacher_seed": args.teacher_seed,
                "teacher_scale": args.teacher_scale,
                "teacher_gamma_scale": args.teacher_gamma_scale,
                "teacher_log_likelihood_limit": teacher_ll,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    rows = []
    for seed in args.train_seeds:
        for model_name in MODELS:
            spec = make_model(model_name, args.n_visible, args.n_hidden)
            result = train_model(
                spec,
                target,
                coupling=1.0,
                field=1.0,
                energy_reference=np.nan,
                epochs=args.epochs,
                lr=args.lr,
                seed=seed,
                theta_scale=args.theta_scale,
            )
            run_dir = args.results_dir / f"seed{seed:03d}_{model_name}"
            run_dir.mkdir(parents=True, exist_ok=True)
            write_csv(run_dir / "metrics.csv", result.metrics)
            np.savez_compressed(
                run_dir / "params_final.npz",
                theta=result.theta,
                param_names=np.asarray(spec.param_names),
            )
            np.savez_compressed(
                run_dir / "params_history.npz",
                theta_history=result.theta_history,
                epochs=np.asarray([row["epoch"] for row in result.metrics]),
                param_names=np.asarray(spec.param_names),
            )
            final = result.metrics[-1]
            rows.append(
                {
                    "train_seed": seed,
                    "model": model_name,
                    "teacher_log_likelihood_limit": teacher_ll,
                    "final_train_log_likelihood": final["train_log_likelihood"],
                    "likelihood_gap_to_teacher": teacher_ll - final["train_log_likelihood"],
                    "gradient_norm": final["gradient_norm"],
                }
            )
            print(
                f"seed={seed}, {model_name}: "
                f"LL={final['train_log_likelihood']:.6f}, "
                f"gap={teacher_ll - final['train_log_likelihood']:.6f}",
                flush=True,
            )
    write_csv(args.results_dir / "summary.csv", rows)
    plot_results(args, rows, teacher_ll)
    print(args.results_dir / "summary.csv")
    print(args.plot)


if __name__ == "__main__":
    main()
