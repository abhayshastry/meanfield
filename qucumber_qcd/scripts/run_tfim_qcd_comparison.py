"""Run isolated RBM-CD vs latent-transverse QBM-QCD TFIM comparisons."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from qucumber_qcd.models import LatentTransverseQBMSpin, RBMSpin
from qucumber_qcd.training import train_cd, train_qcd
from qucumber_qcd.warm_start import load_mean_field_warm_start, mean_field_checkpoint_path
from tfim_data_generation.io import save_dataset
from tfim_data_generation.sampling import generate_dataset


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--n-visible", type=int, default=20)
    parser.add_argument("--n-hidden", type=int, default=20)
    parser.add_argument("--hidden-values", type=int, nargs="+", default=None)
    parser.add_argument("--g-values", type=float, nargs="+", default=[0.7, 1.0, 2.0])
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--M", type=int, default=20_000)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--train-seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--gamma-init", type=float, default=0.01)
    parser.add_argument("--gamma-lr-scale", type=float, default=0.1)
    parser.add_argument("--gamma-weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--theta-scale", type=float, default=0.01)
    parser.add_argument("--checkpoint-interval", type=int, default=50)
    parser.add_argument("--warm-start-root", type=Path, default=None)
    parser.add_argument("--observable-estimator", choices=["sampled", "exact"], default="sampled")
    parser.add_argument("--num-observable-samples", type=int, default=8192)
    parser.add_argument("--observable-burn-in", type=int, default=200)
    parser.add_argument("--observable-thin", type=int, default=10)
    parser.add_argument("--estimation-seed", type=int, default=123)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/qucumber_qcd/tfim_N020_g070_g100_g200"),
    )
    return parser.parse_args()


def dataset_paths(args, field: float) -> tuple[Path, Path]:
    for solver in ["dmrg", "ed"]:
        stem = (
            f"tfim_obc_N{args.n_visible:03d}_J{args.J:.3f}_g{field:.3f}_"
            f"M{args.M:06d}_seed{args.data_seed:03d}_{solver}"
        )
        npz = Path("data/tfim_z_measurements") / f"{stem}.npz"
        js = npz.with_suffix(".json")
        if npz.exists() and js.exists():
            return npz, js

    result = generate_dataset(
        n_sites=args.n_visible,
        coupling=args.J,
        field=field,
        n_samples=args.M,
        seed=args.data_seed,
        solver="auto",
    )
    paths = save_dataset(result, "data/tfim_z_measurements")
    return paths.npz, paths.json


def load_samples(path: Path) -> np.ndarray:
    with np.load(path) as data:
        return np.asarray(data["samples_spins"], dtype=np.float64)


def teacher_observables(metadata: dict) -> dict[str, float]:
    obs = metadata.get("observables_reference") or metadata.get("observables_exact")
    return {
        "energy": float(metadata["energy_dmrg"]),
        "x_magnetization": float(np.mean(obs["mean_x"])),
        "zz_nearest": float(np.mean(obs["zz_nearest"])),
    }


def run_dir(args, field: float, model_name: str) -> Path:
    return args.results_dir / (
        f"N{args.n_visible:03d}_H{args.n_hidden:03d}_J{args.J:.3f}_"
        f"g{field:.3f}_{model_name}"
    )


def run_dir_for(args, field: float, n_hidden: int, model_name: str) -> Path:
    return args.results_dir / (
        f"N{args.n_visible:03d}_H{n_hidden:03d}_J{args.J:.3f}_"
        f"g{field:.3f}_{model_name}"
    )


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    config = vars(args).copy()
    config["results_dir"] = str(args.results_dir)
    if args.warm_start_root is not None:
        config["warm_start_root"] = str(args.warm_start_root)
    (args.results_dir / "run_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    hidden_values = args.hidden_values if args.hidden_values is not None else [args.n_hidden]
    for field in args.g_values:
        data_path, metadata_path = dataset_paths(args, field)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        samples = load_samples(data_path)
        teacher = teacher_observables(metadata)

        for n_hidden in hidden_values:
            rbm, rbm_warm = init_model(args, "rbm_cd", field, n_hidden)
            rbm_rows = train_cd(
                samples,
                model=rbm,
                coupling=args.J,
                field=field,
                teacher_observables=teacher,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                k=args.k,
                seed=args.train_seed + 1000 + int(round(1000 * field)) + n_hidden,
                checkpoint_interval=args.checkpoint_interval,
                output_dir=run_dir_for(args, field, n_hidden, "rbm_cd"),
                weight_decay=args.weight_decay,
                observable_estimator=args.observable_estimator,
                num_observable_samples=args.num_observable_samples,
                observable_burn_in=args.observable_burn_in,
                observable_thin=args.observable_thin,
                estimation_seed=args.estimation_seed + 10 * n_hidden,
            )
            annotate_rows(rbm_rows, args.n_visible, n_hidden, rbm_warm)
            summary_rows.extend(rbm_rows)

            qbm, qbm_warm = init_model(args, "qbm_qcd", field, n_hidden)
            qbm_rows = train_qcd(
                samples,
                model=qbm,
                coupling=args.J,
                field=field,
                teacher_observables=teacher,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                k=args.k,
                seed=args.train_seed + 2000 + int(round(1000 * field)) + n_hidden,
                checkpoint_interval=args.checkpoint_interval,
                output_dir=run_dir_for(args, field, n_hidden, "qbm_qcd"),
                weight_decay=args.weight_decay,
                gamma_lr_scale=args.gamma_lr_scale,
                gamma_weight_decay=args.gamma_weight_decay,
                observable_estimator=args.observable_estimator,
                num_observable_samples=args.num_observable_samples,
                observable_burn_in=args.observable_burn_in,
                observable_thin=args.observable_thin,
                estimation_seed=args.estimation_seed + 1000 + 10 * n_hidden,
            )
            annotate_rows(qbm_rows, args.n_visible, n_hidden, qbm_warm)
            summary_rows.extend(qbm_rows)

    write_summary(args.results_dir / "summary_checkpoints.csv", summary_rows)
    print(args.results_dir / "summary_checkpoints.csv")


def write_summary(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def init_model(args, model_name: str, field: float, n_hidden: int):
    if args.warm_start_root is not None:
        path = mean_field_checkpoint_path(
            args.warm_start_root,
            n_visible=args.n_visible,
            n_hidden=n_hidden,
            coupling=args.J,
            field=field,
            model=model_name,
        )
        if not path.exists():
            raise FileNotFoundError(f"missing mean-field warm start: {path}")
        return (
            load_mean_field_warm_start(
                path,
                model=model_name,
                n_visible=args.n_visible,
                n_hidden=n_hidden,
            ),
            str(path),
        )
    if model_name == "rbm_cd":
        return (
            RBMSpin.random(
                args.n_visible,
                n_hidden,
                seed=args.train_seed,
                scale=args.theta_scale,
            ),
            "",
        )
    return (
        LatentTransverseQBMSpin.random(
            args.n_visible,
            n_hidden,
            seed=args.train_seed,
            scale=args.theta_scale,
            gamma_init=args.gamma_init,
        ),
        "",
    )


def annotate_rows(
    rows: list[dict],
    n_visible: int,
    n_hidden: int,
    warm_start_path: str,
) -> None:
    for row in rows:
        row["n_visible"] = n_visible
        row["n_hidden"] = n_hidden
        row["warm_start_path"] = warm_start_path


if __name__ == "__main__":
    main()
