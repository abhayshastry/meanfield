"""Train exact small RBM/QBM models across a TFIM field sweep."""

from pathlib import Path
from argparse import ArgumentParser
import csv
import json
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from exact_qbm.data import target_distribution_from_npz
from exact_qbm.hamiltonians import make_model
from exact_qbm.train_exact import train_model
from tfim_data_generation.io import save_dataset
from tfim_data_generation.sampling import generate_dataset


MODELS = [
    ("rbm", "RBM"),
    ("qbm_all_transverse", "QBM, X on all sites"),
    ("qbm_latent_transverse", "QBM, X on latent sites"),
]
MODEL_LABELS = dict(MODELS)
DEFAULT_FIELDS = [0.5, 1.0, 2.0]
DATA_DIR = Path("data/tfim_z_measurements")
RESULTS_DIR = Path("results/exact_qbm")


def dataset_path(
    *,
    n_visible: int,
    coupling: float,
    field: float,
    longitudinal_field: float = 0.0,
    n_samples: int,
    data_seed: int,
) -> Path:
    if abs(longitudinal_field) > 1.0e-15:
        stem = (
            f"ltfim_obc_N{n_visible:03d}_J{coupling:.3f}_g{field:.3f}_"
            f"hz{longitudinal_field:.3f}_M{n_samples:06d}_seed{data_seed:03d}_ed"
        )
    else:
        stem = (
            f"tfim_obc_N{n_visible:03d}_J{coupling:.3f}_g{field:.3f}_"
            f"M{n_samples:06d}_seed{data_seed:03d}_ed"
        )
    return DATA_DIR / f"{stem}.npz"


def ensure_teacher_dataset(
    *,
    n_visible: int,
    coupling: float,
    field: float,
    longitudinal_field: float = 0.0,
    n_samples: int,
    data_seed: int,
) -> tuple[Path, dict]:
    npz_path = dataset_path(
        n_visible=n_visible,
        coupling=coupling,
        field=field,
        longitudinal_field=longitudinal_field,
        n_samples=n_samples,
        data_seed=data_seed,
    )
    json_path = npz_path.with_suffix(".json")
    if not npz_path.exists() or not json_path.exists():
        result = generate_dataset(
            n_sites=n_visible,
            coupling=coupling,
            field=field,
            longitudinal_field=longitudinal_field,
            n_samples=n_samples,
            seed=data_seed,
            solver="ed",
        )
        paths = save_dataset(result, DATA_DIR)
        npz_path = paths.npz
        json_path = paths.json
    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    return npz_path, metadata


def write_metrics(path: Path, metrics: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0].keys()))
        writer.writeheader()
        writer.writerows(metrics)


def parse_args() -> ArgumentParser:
    parser = ArgumentParser()
    parser.add_argument("--n-visible", type=int, default=4)
    parser.add_argument("--n-hidden", type=int, default=2)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--hz", type=float, default=0.0)
    parser.add_argument("--g-values", type=float, nargs="+", default=DEFAULT_FIELDS)
    parser.add_argument("--M", type=int, default=10_000)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--train-seed", type=int, default=11)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--all-transverse-epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--theta-scale", type=float, default=0.01)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_LABELS),
        default=list(MODEL_LABELS),
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--plot", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_path = args.plot or Path(
        f"artifacts/exact_qbm_tfim_sweep_N{args.n_visible:03d}_H{args.n_hidden:03d}.png"
    )
    all_runs = []
    for field in args.g_values:
        npz_path, metadata = ensure_teacher_dataset(
            n_visible=args.n_visible,
            coupling=args.J,
            field=field,
            longitudinal_field=args.hz,
            n_samples=args.M,
            data_seed=args.data_seed,
        )
        target = target_distribution_from_npz(str(npz_path), use_exact=True)
        energy_reference = metadata["energy_exact_diagonalization"]
        teacher_likelihood = float(np.sum(target * np.log(np.maximum(target, 1.0e-300))))
        teacher_x = float(np.mean(metadata["observables_exact"]["mean_x"]))
        teacher_z = float(np.mean(np.abs(metadata["observables_exact"]["mean_z"])))
        for model_name in args.models:
            model_label = MODEL_LABELS[model_name]
            spec = make_model(model_name, args.n_visible, args.n_hidden)
            epochs = (
                args.all_transverse_epochs
                if model_name == "qbm_all_transverse"
                and args.all_transverse_epochs is not None
                else args.epochs
            )
            hz_part = f"_hz{args.hz:.3f}" if abs(args.hz) > 1.0e-15 else ""
            run_dir = args.results_dir / (
                f"N{args.n_visible:03d}_H{args.n_hidden:03d}_"
                f"J{args.J:.3f}_g{field:.3f}{hz_part}_{model_name}"
            )
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "run_config.json").write_text(
                json.dumps(
                    {
                        "model": model_name,
                        "model_label": model_label,
                        "n_visible": args.n_visible,
                        "n_hidden": args.n_hidden,
                        "J": args.J,
                        "g": field,
                        "hz": args.hz,
                        "epochs": epochs,
                        "lr": args.lr,
                        "theta_scale": args.theta_scale,
                        "seed": args.train_seed,
                        "data": str(npz_path),
                        "target": "exact_ed_probabilities",
                        "model_convention": "exp(+H) / Z",
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            def save_epoch_checkpoint(
                _epoch: int,
                theta_history: np.ndarray,
                metrics: list[dict[str, float]],
            ) -> None:
                write_metrics(run_dir / "metrics.csv", metrics)
                np.savez_compressed(
                    run_dir / "params_history.npz",
                    theta_history=theta_history,
                    epochs=np.asarray([row["epoch"] for row in metrics]),
                    param_names=np.asarray(spec.param_names),
                )

            result = train_model(
                spec,
                target,
                coupling=args.J,
                field=field,
                energy_reference=energy_reference,
                longitudinal_field=args.hz,
                epochs=epochs,
                lr=args.lr,
                seed=args.train_seed,
                theta_scale=args.theta_scale,
                epoch_callback=save_epoch_checkpoint,
            )
            write_metrics(run_dir / "metrics.csv", result.metrics)
            np.savez_compressed(
                run_dir / "params_final.npz",
                theta=result.theta,
                param_names=np.asarray(spec.param_names),
            )
            save_epoch_checkpoint(
                int(result.metrics[-1]["epoch"]), result.theta_history, result.metrics
            )
            all_runs.append(
                {
                    "field": field,
                    "model": model_name,
                    "label": model_label,
                    "metrics": result.metrics,
                    "energy_reference": energy_reference,
                    "teacher_likelihood": teacher_likelihood,
                    "teacher_x_magnetization": teacher_x,
                    "teacher_z_magnetization": teacher_z,
                }
            )
            final = result.metrics[-1]
            print(
                f"g={field:.1f}, {model_label}: "
                f"LL={final['train_log_likelihood']:.6f}, "
                f"E={final['tfim_energy_model']:.6f}, "
                f"Xbar={final['x_magnetization_model']:.6f}, "
                f"Zbar={final['z_magnetization_model']:.6f}"
            )
    plot_runs(
        all_runs,
        fields=args.g_values,
        n_visible=args.n_visible,
        n_hidden=args.n_hidden,
        plot_path=plot_path,
    )
    print(plot_path)


def plot_runs(
    all_runs: list[dict],
    *,
    fields: list[float],
    n_visible: int,
    n_hidden: int,
    plot_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    colors = {
        "rbm": "#2f80ed",
        "qbm_all_transverse": "#d65f9e",
        "qbm_latent_transverse": "#2fbf71",
    }
    markers = {"rbm": "o", "qbm_all_transverse": "s", "qbm_latent_transverse": "^"}
    for model_name in sorted({run["model"] for run in all_runs}, key=list(MODEL_LABELS).index):
        model_label = MODEL_LABELS[model_name]
        rows = [run for run in all_runs if run["model"] == model_name]
        fields = np.asarray([run["field"] for run in rows])
        finals = [run["metrics"][-1] for run in rows]
        likelihood = np.asarray([row["train_log_likelihood"] for row in finals])
        energy = np.asarray([row["tfim_energy_model"] for row in finals])
        xmag = np.asarray([row["x_magnetization_model"] for row in finals])
        zmag = np.asarray([row["z_magnetization_model"] for row in finals])
        axes[0, 0].plot(fields, likelihood, marker=markers[model_name], color=colors[model_name], label=model_label)
        axes[0, 1].plot(fields, energy, marker=markers[model_name], color=colors[model_name], label=model_label)
        axes[1, 0].plot(fields, xmag, marker=markers[model_name], color=colors[model_name], label=model_label)
        axes[1, 1].plot(fields, zmag, marker=markers[model_name], color=colors[model_name], label=model_label)

    fields = np.asarray(fields)
    reference_energy = np.asarray([
        next(run["energy_reference"] for run in all_runs if run["field"] == field)
        for field in fields
    ])
    reference_likelihood = np.asarray([
        next(run["teacher_likelihood"] for run in all_runs if run["field"] == field)
        for field in fields
    ])
    reference_x = np.asarray([
        next(run["teacher_x_magnetization"] for run in all_runs if run["field"] == field)
        for field in fields
    ])
    reference_z = np.asarray([
        next(run["teacher_z_magnetization"] for run in all_runs if run["field"] == field)
        for field in fields
    ])
    axes[0, 0].plot(fields, reference_likelihood, "k--", label="TFIM teacher")
    axes[0, 1].plot(fields, reference_energy, "k--", label="TFIM teacher")
    axes[1, 0].plot(fields, reference_x, "k--", label="TFIM teacher")
    axes[1, 1].plot(fields, reference_z, "k--", label="TFIM teacher")

    axes[0, 0].set_title("Exact target log-likelihood")
    axes[0, 0].set_ylabel("log likelihood")
    axes[0, 1].set_title("TFIM energy diagnostic")
    axes[0, 1].set_ylabel("energy")
    axes[1, 0].set_title("Transverse magnetization diagnostic")
    axes[1, 0].set_ylabel("site-averaged <X>")
    axes[1, 1].set_title("Visible Z magnetization diagnostic")
    axes[1, 1].set_ylabel("site-averaged |<Z>|")
    for ax in axes.flat:
        ax.set_xlabel("teacher field g, with J=1")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(
        f"Exact small-model training on TFIM Z data, N={n_visible}, hidden={n_hidden}"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=180)


if __name__ == "__main__":
    main()
