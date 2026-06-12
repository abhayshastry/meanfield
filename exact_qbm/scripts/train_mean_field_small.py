"""Run small-scale mean-field training/evaluation for RBM/QBM variants."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from exact_qbm.data import target_distribution_from_npz
from exact_qbm.hamiltonians import make_mean_field_model, make_model
from exact_qbm.mean_field import (
    clamped_importance_diagnostics,
    compute_mf_proxy,
    finite_difference_mf_gradient,
    model_importance_diagnostics,
    solve_clamped_mean_field,
    train_mean_field_model,
)
from exact_qbm.pauli import z_values
from exact_qbm.scripts.train_compare_tfim_sweep import ensure_teacher_dataset


MODELS = ["rbm", "qbm_all_transverse", "qbm_latent_transverse"]
RESULTS_DIR = Path("results/mean_field_small")


def parse_args() -> ArgumentParser:
    parser = ArgumentParser()
    parser.add_argument("--n-visible", type=int, default=4)
    parser.add_argument("--n-hidden", type=int, default=2)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--g-values", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--M", type=int, default=10_000)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--train-seed", type=int, default=11)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--theta-scale", type=float, default=0.01)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--importance-samples", type=int, default=10_000)
    parser.add_argument("--skip-importance", action="store_true")
    parser.add_argument(
        "--skip-exact",
        action="store_true",
        help="Skip dense exact likelihood diagnostics and use lightweight MF specs.",
    )
    parser.add_argument("--fd-check", action="store_true")
    parser.add_argument(
        "--sweep-plot",
        type=Path,
        default=None,
        help="Mean-field final-diagnostic sweep figure.",
    )
    parser.add_argument(
        "--history-plot",
        type=Path,
        default=None,
        help="Mean-field training-history figure.",
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_metrics_npz(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        try:
            arrays[key] = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError):
            arrays[key] = np.asarray(values)
    np.savez_compressed(path, **arrays)


def main() -> None:
    args = parse_args()
    summaries = []
    for field in args.g_values:
        data_path, metadata = ensure_teacher_dataset(
            n_visible=args.n_visible,
            coupling=args.J,
            field=field,
            n_samples=args.M,
            data_seed=args.data_seed,
        )
        target = target_distribution_from_npz(str(data_path), use_exact=True)
        for model_name in args.models:
            spec = (
                make_mean_field_model(model_name, args.n_visible, args.n_hidden)
                if args.skip_exact
                else make_model(model_name, args.n_visible, args.n_hidden)
            )
            run_dir = args.results_dir / (
                f"N{args.n_visible:03d}_H{args.n_hidden:03d}_"
                f"J{args.J:.3f}_g{field:.3f}_{model_name}"
            )
            run_dir.mkdir(parents=True, exist_ok=True)
            theta, metrics, history = train_mean_field_model(
                spec,
                target,
                coupling=args.J,
                field=field,
                epochs=args.epochs,
                lr=args.lr,
                seed=args.train_seed,
                theta_scale=args.theta_scale,
                exact=not args.skip_exact,
            )
            write_csv(run_dir / "metrics.csv", metrics)
            write_metrics_npz(run_dir / "metrics.npz", metrics)
            write_csv(run_dir / "mf_metrics.csv", metrics)
            write_metrics_npz(run_dir / "mf_metrics.npz", metrics)
            np.savez_compressed(
                run_dir / "params_final.npz",
                theta=theta,
                param_names=np.asarray(spec.param_names),
            )
            np.savez_compressed(
                run_dir / "params_history.npz",
                theta_history=history,
                epochs=np.asarray([row["epoch"] for row in metrics]),
                param_names=np.asarray(spec.param_names),
            )
            (run_dir / "run_config.json").write_text(
                json.dumps(
                    {
                        "model": model_name,
                        "n_visible": args.n_visible,
                        "n_hidden": args.n_hidden,
                        "J": args.J,
                        "g": field,
                        "epochs": args.epochs,
                        "lr": args.lr,
                        "theta_scale": args.theta_scale,
                        "seed": args.train_seed,
                        "data": str(data_path),
                        "model_convention": "exp(+H) / Z",
                        "exact_diagnostics": not args.skip_exact,
                        "teacher_energy": metadata["energy_exact_diagonalization"],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            proxy = compute_mf_proxy(
                spec,
                theta,
                target,
                coupling=args.J,
                field=field,
                seed=args.train_seed,
                exact=not args.skip_exact,
            )
            if args.fd_check:
                fd = finite_difference_mf_gradient(
                    spec, theta, target, indices=range(min(6, theta.size))
                )
                fd_rows = [
                    {
                        "param": spec.param_names[index],
                        "analytic": proxy.gradient[index],
                        "finite_difference": fd[index],
                        "abs_error": abs(proxy.gradient[index] - fd[index]),
                    }
                    for index in range(min(6, theta.size))
                ]
                write_csv(run_dir / "mf_finite_difference.csv", fd_rows)
            if not args.skip_importance:
                model_rows = [
                    diag.__dict__
                    for diag in model_importance_diagnostics(
                        spec,
                        theta,
                        proxy.model_state,
                        num_samples=args.importance_samples,
                        seed=args.train_seed,
                    )
                ]
                write_csv(run_dir / "importance_sampling_model.csv", model_rows)
                visible_z = z_values(args.n_visible).astype(np.float64)[int(np.argmax(target))]
                clamped = solve_clamped_mean_field(spec, theta, visible_z, seed=args.train_seed)
                clamped_rows = [
                    diag.__dict__
                    for diag in clamped_importance_diagnostics(
                        spec,
                        theta,
                        visible_z,
                        clamped,
                        num_samples=args.importance_samples,
                        seed=args.train_seed + 1,
                    )
                ]
                write_csv(run_dir / "importance_sampling_clamped.csv", clamped_rows)
            final = metrics[-1]
            summaries.append(
                {
                    "g": field,
                    "model": model_name,
                    "L_MF_proxy": final["L_MF_proxy"],
                    "S_MF": final["S_MF"],
                    "exact_L_q": final["exact_L_q"],
                    "exact_minus_L_MF_proxy": final["exact_minus_L_MF_proxy"],
                    "tfim_energy_model": final["tfim_energy_model"],
                    "tfim_energy_diagonal_part": final["tfim_energy_diagonal_part"],
                    "tfim_energy_transverse_part": final["tfim_energy_transverse_part"],
                    "x_magnetization_model": final["x_magnetization_model"],
                    "z_magnetization_model": final["z_magnetization_model"],
                    "zz_nearest_model": final["zz_nearest_model"],
                    "gradient_norm": final["gradient_norm"],
                    "converged_model": final["fixed_point_converged_model"],
                    "clamped_converged_fraction": final["fraction_clamped_converged"],
                }
            )
            print(
                f"g={field:.3f}, {model_name}: "
                f"L_MF={final['L_MF_proxy']:.6f}, "
                f"S_MF={final['S_MF']:.6f}, "
                f"exact_Lq={final['exact_L_q']:.6f}, "
                f"gap={final['exact_minus_L_MF_proxy']:.6f}, "
                f"E={final['tfim_energy_model']:.6f}, "
                f"Xbar={final['x_magnetization_model']:.6f}, "
                f"Zbar={final['z_magnetization_model']:.6f}, "
                f"ZZbar={final['zz_nearest_model']:.6f}, "
                f"|grad|={final['gradient_norm']:.3e}"
            )
    write_csv(args.results_dir / "summary.csv", summaries)
    write_metrics_npz(args.results_dir / "summary.npz", summaries)
    plot_sweep = args.sweep_plot or Path(
        f"artifacts/mean_field_small_sweep_N{args.n_visible:03d}_H{args.n_hidden:03d}.png"
    )
    plot_history = args.history_plot or Path(
        f"artifacts/mean_field_small_training_histories_N{args.n_visible:03d}_H{args.n_hidden:03d}.png"
    )
    from exact_qbm.scripts.plot_mean_field_small import load_runs, plot_histories, plot_sweep as make_sweep_plot

    PlotArgs = SimpleNamespace(
        n_visible=args.n_visible,
        n_hidden=args.n_hidden,
        J=args.J,
        g_values=args.g_values,
        M=args.M,
        data_seed=args.data_seed,
        models=args.models,
        results_dir=args.results_dir,
        sweep_output=plot_sweep,
        history_output=plot_history,
    )
    plot_runs = load_runs(PlotArgs)
    make_sweep_plot(PlotArgs, plot_runs)
    plot_histories(PlotArgs, plot_runs)
    print(args.results_dir / "summary.csv")


if __name__ == "__main__":
    main()
