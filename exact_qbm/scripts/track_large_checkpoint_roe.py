"""Evaluate checkpointed relative energy error with IS/AIS for large sweeps."""

from argparse import ArgumentParser
from pathlib import Path
import json
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from exact_qbm.mean_field_large import solve_model_mean_field_large, unflatten_params
from exact_qbm.scripts.annealed_importance_visible_observables_large import ais_for_model
from exact_qbm.scripts.importance_sample_visible_observables_large import (
    estimate_observables,
    model_log_weights,
    observable_mse,
    proposal_log_prob,
    relative_error,
    sample_proposal,
    teacher_metadata,
)


RUN_RE = re.compile(
    r"N(?P<n_visible>\d+)_H(?P<n_hidden>\d+)_J(?P<J>\d+\.\d+)_g(?P<g>\d+\.\d+)"
    r"(?:_hz(?P<hz>\d+\.\d+))?_(?P<model>.+)"
)
MODELS = ["rbm", "qbm_latent_transverse"]
LABELS = {"rbm": "RBM", "qbm_latent_transverse": "latent-QBM"}
COLORS = {"rbm": "#2f80ed", "qbm_latent_transverse": "#2fbf71"}
LINESTYLES = {20: "-", 40: "--", 60: "-.", 80: ":"}


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--n-visible", type=int, required=True)
    parser.add_argument("--n-hidden-values", type=int, nargs="+", required=True)
    parser.add_argument("--g-values", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--hz", type=float, default=0.0)
    parser.add_argument("--M", type=int, default=20_000)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--proposal", choices=["product", "symmetrized_mixture"], default="symmetrized_mixture")
    parser.add_argument("--ess-fraction-threshold", type=float, default=1.0e-3)
    parser.add_argument("--ais-num-chains", type=int, default=2_000)
    parser.add_argument("--ais-num-betas", type=int, default=64)
    parser.add_argument("--ais-mh-steps", type=int, default=1)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    return parser.parse_args()


def discover_runs(results_dir: Path, n_visible: int) -> list[Path]:
    return sorted(results_dir.glob(f"N{n_visible:03d}_H*_J*_g*_*"))


def parse_run_name(name: str) -> dict[str, str] | None:
    match = RUN_RE.fullmatch(name)
    if match is None:
        return None
    model = match.group("model")
    if model not in MODELS:
        return None
    return {
        "n_visible": int(match.group("n_visible")),
        "n_hidden": int(match.group("n_hidden")),
        "g": float(match.group("g")),
        "hz": float(match.group("hz") or 0.0),
        "model": model,
    }


def teacher_observables(args, field: float) -> dict[str, float]:
    metadata = teacher_metadata(args, field)
    observables = metadata.get("observables_reference") or metadata.get("observables_exact")
    return {
        "tfim_energy": float(metadata["energy_dmrg"]),
        "x_magnetization": float(np.mean(observables["mean_x"])),
        "z_magnetization_abs_mean": float(np.mean(np.abs(observables["mean_z"]))),
        "z_magnetization_mean": float(np.mean(observables["mean_z"])),
        "zz_nearest_mean": float(np.mean(observables["zz_nearest"])),
    }


def load_run(path: Path) -> tuple[dict, dict[str, np.ndarray], dict[str, np.ndarray]]:
    config = json.loads((path / "run_config.json").read_text(encoding="utf-8"))
    with np.load(path / "params_history.npz") as data:
        history = {key: np.asarray(data[key]) for key in data.files}
    with np.load(path / "metrics.npz") as data:
        metrics = {key: np.asarray(data[key]) for key in data.files}
    return config, history, metrics


def checkpoint_theta(history: dict[str, np.ndarray], epoch: int) -> tuple[np.ndarray, int] | None:
    epochs = np.asarray(history["epochs"], dtype=np.int64)
    matches = np.flatnonzero(epochs == epoch)
    if matches.size == 0:
        return None
    idx = int(matches[0])
    return np.asarray(history["theta_history"][idx], dtype=np.float64), idx


def evaluate_checkpoint(
    *,
    theta: np.ndarray,
    model: str,
    n_visible: int,
    n_hidden: int,
    field: float,
    args,
    teacher: dict[str, float],
    final_metrics: dict[str, np.ndarray],
    rng: np.random.Generator,
    init: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[dict[str, float], tuple[np.ndarray, np.ndarray]]:
    params = unflatten_params(model, theta, n_visible, n_hidden)
    state = solve_model_mean_field_large(params, init=init)
    proposal_mz = np.asarray(state.mz_visible, dtype=np.float64)
    samples = sample_proposal(proposal_mz, args.num_samples, args.proposal, rng)
    log_model = model_log_weights(samples, theta, model, n_hidden)
    log_prop = proposal_log_prob(samples, proposal_mz, args.proposal)
    log_ratio = log_model - log_prop
    shifted = log_ratio - np.max(log_ratio)
    raw_weights = np.exp(shifted)
    weights = raw_weights / np.sum(raw_weights)
    ess = float(np.sum(raw_weights) ** 2 / np.sum(raw_weights * raw_weights))
    is_obs = estimate_observables(
        samples,
        log_model,
        theta,
        model,
        n_hidden,
        weights,
        coupling=args.J,
        field=field,
        longitudinal_field=args.hz,
    )
    is_row = {
        "tfim_energy_model": is_obs["tfim_energy_model"],
        "x_magnetization": is_obs["x_magnetization"],
        "z_magnetization_abs_mean": is_obs["z_magnetization_abs_mean"],
        "z_magnetization_mean": is_obs["z_magnetization_mean"],
        "zz_nearest_mean": is_obs["zz_nearest_mean"],
    }
    out = {
        "is_energy_abs_error": abs(is_obs["tfim_energy_model"] - teacher["tfim_energy"]),
        "is_rel_energy_error": relative_error(is_obs["tfim_energy_model"], teacher["tfim_energy"]),
        "is_zz_abs_error": abs(is_obs["zz_nearest_mean"] - teacher["zz_nearest_mean"]),
        "is_rel_zz_error": relative_error(is_obs["zz_nearest_mean"], teacher["zz_nearest_mean"]),
        "is_mse_vs_teacher": observable_mse(is_row, teacher),
        "is_ess": ess,
        "is_ess_fraction": ess / args.num_samples,
        "is_tfim_energy_model": is_obs["tfim_energy_model"],
        "is_x_magnetization": is_obs["x_magnetization"],
        "is_z_magnetization_mean": is_obs["z_magnetization_mean"],
        "is_zz_nearest_mean": is_obs["zz_nearest_mean"],
        "mf_tfim_energy_model": state.energy,
        "mf_rel_energy_error": relative_error(state.energy, teacher["tfim_energy"]),
        "mf_zz_abs_error": abs(
            (float(np.mean(state.mz_visible[:-1] * state.mz_visible[1:])) if state.mz_visible.size > 1 else float("nan"))
            - teacher["zz_nearest_mean"]
        ),
        "mf_rel_zz_error": relative_error(
            float(np.mean(state.mz_visible[:-1] * state.mz_visible[1:])) if state.mz_visible.size > 1 else float("nan"),
            teacher["zz_nearest_mean"],
        ),
        "final_epoch": float(final_metrics["epoch"][-1]),
        "final_rel_energy_error": float(final_metrics["rel_energy_error"][-1]),
        "final_rel_zz_error": float(final_metrics["rel_zz_error"][-1]),
    }
    if out["is_ess_fraction"] <= args.ess_fraction_threshold:
        ais_obs, ais_ess, _acceptance, _trace = ais_for_model(
            theta=theta,
            model=model,
            n_hidden=n_hidden,
            proposal_mz=proposal_mz,
            proposal=args.proposal,
            coupling=args.J,
            field=field,
            longitudinal_field=args.hz,
            num_chains=args.ais_num_chains,
            num_betas=args.ais_num_betas,
            mh_steps=args.ais_mh_steps,
            rng=rng,
        )
        out.update(
            {
                "ais_energy_abs_error": abs(ais_obs["tfim_energy_model"] - teacher["tfim_energy"]),
                "ais_rel_energy_error": relative_error(ais_obs["tfim_energy_model"], teacher["tfim_energy"]),
                "ais_zz_abs_error": abs(ais_obs["zz_nearest_mean"] - teacher["zz_nearest_mean"]),
                "ais_rel_zz_error": relative_error(ais_obs["zz_nearest_mean"], teacher["zz_nearest_mean"]),
                "ais_mse_vs_teacher": observable_mse(
                    {
                        "tfim_energy_model": ais_obs["tfim_energy_model"],
                        "x_magnetization": ais_obs["x_magnetization"],
                        "z_magnetization_abs_mean": ais_obs["z_magnetization_abs_mean"],
                        "z_magnetization_mean": ais_obs["z_magnetization_mean"],
                        "zz_nearest_mean": ais_obs["zz_nearest_mean"],
                    },
                    teacher,
                ),
                "ais_ess": ais_ess,
                "ais_ess_fraction": ais_ess / args.ais_num_chains,
                "selected_method": "ais",
                "selected_rel_energy_error": relative_error(ais_obs["tfim_energy_model"], teacher["tfim_energy"]),
                "selected_rel_zz_error": relative_error(ais_obs["zz_nearest_mean"], teacher["zz_nearest_mean"]),
            }
        )
    else:
        out.update(
            {
                "ais_energy_abs_error": float("nan"),
                "ais_rel_energy_error": float("nan"),
                "ais_zz_abs_error": float("nan"),
                "ais_rel_zz_error": float("nan"),
                "ais_mse_vs_teacher": float("nan"),
                "ais_ess": float("nan"),
                "ais_ess_fraction": float("nan"),
                "selected_method": "is",
                "selected_rel_energy_error": out["is_rel_energy_error"],
                "selected_rel_zz_error": out["is_rel_zz_error"],
            }
        )
    return out, (state.mz_visible, state.mz_hidden)


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        import csv

        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_metric(rows: list[dict], output: Path, *, metric: str, ylabel: str, title_prefix: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({row["g"] for row in rows})
    fig, axes = plt.subplots(1, len(fields), figsize=(5 * len(fields), 4), constrained_layout=True)
    if len(fields) == 1:
        axes = [axes]
    for ax, field in zip(axes, fields, strict=True):
        for model in MODELS:
            selected = sorted(
                [row for row in rows if row["g"] == field and row["model"] == model],
                key=lambda row: (row["n_hidden"], row["epoch"]),
            )
            if not selected:
                continue
            hidden_values = sorted({row["n_hidden"] for row in selected})
            for hidden in hidden_values:
                chunk = [row for row in selected if row["n_hidden"] == hidden]
                ax.plot(
                    [row["epoch"] for row in chunk],
                    [row[metric] for row in chunk],
                    color=COLORS[model],
                    linestyle=LINESTYLES.get(hidden, "-"),
                    marker="o",
                    label=f"{LABELS[model]} H={hidden}",
                )
                final_key = metric.replace("selected_", "final_")
                if final_key in chunk[-1]:
                    ax.scatter(
                        [chunk[-1]["final_epoch"]],
                        [chunk[-1][final_key]],
                        color=COLORS[model],
                        marker="*",
                        s=90,
                        edgecolors="black",
                        linewidths=0.4,
                        label=None,
                    )
        ax.set_title(f"{title_prefix}, g={field:g}")
        ax.set_xlabel("checkpoint epoch")
        ax.set_ylabel(ylabel)
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_rows(rows: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_metric(
        rows,
        output_dir / "checkpoint_rel_energy_error_by_g.png",
        metric="selected_rel_energy_error",
        ylabel="relative energy error",
        title_prefix="relative energy error",
    )
    plot_metric(
        rows,
        output_dir / "checkpoint_rel_zz_error_by_g.png",
        metric="selected_rel_zz_error",
        ylabel="relative ZZ error",
        title_prefix="relative ZZ error",
    )
    for field in sorted({row["g"] for row in rows}):
        plot_metric(
            [row for row in rows if row["g"] == field],
            output_dir / f"checkpoint_rel_energy_error_g{field:0.3f}.png",
            metric="selected_rel_energy_error",
            ylabel="relative energy error",
            title_prefix="relative energy error across checkpoints",
        )
        plot_metric(
            [row for row in rows if row["g"] == field],
            output_dir / f"checkpoint_rel_zz_error_g{field:0.3f}.png",
            metric="selected_rel_zz_error",
            ylabel="relative ZZ error",
            title_prefix="relative ZZ error across checkpoints",
        )


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []
    trace_rows = []
    for directory in discover_runs(args.results_dir, args.n_visible):
        parsed = parse_run_name(directory.name)
        if parsed is None or parsed["model"] not in args.models:
            continue
        if parsed["n_hidden"] not in args.n_hidden_values or parsed["g"] not in set(args.g_values):
            continue
        config, history, final_metrics = load_run(directory)
        teacher = teacher_observables(args, parsed["g"])
        prev_state = None
        for epoch in args.checkpoints:
            ckpt = checkpoint_theta(history, epoch)
            if ckpt is None:
                continue
            theta, _idx = ckpt
            out, prev_state = evaluate_checkpoint(
                theta=theta,
                model=parsed["model"],
                n_visible=parsed["n_visible"],
                n_hidden=parsed["n_hidden"],
                field=parsed["g"],
                args=args,
                teacher=teacher,
                final_metrics=final_metrics,
                rng=rng,
                init=prev_state,
            )
            row = {
                "epoch": float(epoch),
                "n_visible": parsed["n_visible"],
                "n_hidden": parsed["n_hidden"],
                "g": parsed["g"],
                "hz": parsed["hz"],
                "model": parsed["model"],
                "optimizer": config.get("optimizer", "adamw"),
                **teacher,
                **out,
            }
            rows.append(row)
            if out["selected_method"] == "ais":
                trace_rows.append(
                    {
                        "epoch": float(epoch),
                        "n_hidden": parsed["n_hidden"],
                        "g": parsed["g"],
                        "model": parsed["model"],
                        "selected_method": "ais",
                        "is_ess_fraction": out["is_ess_fraction"],
                        "ais_ess_fraction": out["ais_ess_fraction"],
                    }
                )
    if not rows:
        raise SystemExit("no checkpoint rows were produced")
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.results_dir / "checkpoint_roe.csv", rows)
    if trace_rows:
        write_csv(args.results_dir / "checkpoint_roe_trace.csv", trace_rows)
    plot_rows(rows, args.artifacts_dir)
    print(args.results_dir / "checkpoint_roe.csv")
    if trace_rows:
        print(args.results_dir / "checkpoint_roe_trace.csv")
    print(args.artifacts_dir / "checkpoint_rel_energy_error_by_g.png")
    print(args.artifacts_dir / "checkpoint_rel_zz_error_by_g.png")
    for field in sorted({row["g"] for row in rows}):
        print(args.artifacts_dir / f"checkpoint_rel_energy_error_g{field:0.3f}.png")
        print(args.artifacts_dir / f"checkpoint_rel_zz_error_g{field:0.3f}.png")


if __name__ == "__main__":
    main()
