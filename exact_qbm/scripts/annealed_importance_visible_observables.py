"""Annealed importance sampling for visible RBM/latent-QBM observables."""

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

from exact_qbm.hamiltonians import make_mean_field_model
from exact_qbm.pauli import z_values
from exact_qbm.scripts.importance_sample_visible_observables import (
    deterministic_mf_expectations,
    exact_expectations,
    normalized_log_weights,
    product_log_probabilities,
    sample_from_symmetrized_visible_product,
    self_normalized_is,
    squared_error,
    symmetrized_product_log_probabilities,
    teacher_metadata,
    visible_observable_values,
)
from exact_qbm.scripts.train_mean_field_small import write_csv, write_metrics_npz


MODELS = ["rbm", "qbm_latent_transverse"]
MODEL_LABELS = {
    "rbm": "RBM",
    "qbm_latent_transverse": "QBM, X on latent sites",
}
COLORS = {"rbm": "#2f80ed", "qbm_latent_transverse": "#2fbf71"}


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--n-visible", type=int, default=8)
    parser.add_argument("--n-hidden", type=int, default=10)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--hz", type=float, default=0.0)
    parser.add_argument("--g-values", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--M", type=int, default=10_000)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--num-chains", type=int, default=50_000)
    parser.add_argument("--num-betas", type=int, default=256)
    parser.add_argument("--mh-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/mean_field_hidden_sweep"),
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=Path("results/mean_field_hidden_sweep/N008_H010_visible_ais"),
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("artifacts/mean_field_N008_H010_ais_observable_comparison.png"),
    )
    return parser.parse_args()


def write_union_csv(path: Path, rows: list[dict]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def model_run_dir(args, model: str, field: float) -> Path:
    hz_part = f"_hz{args.hz:.3f}" if abs(args.hz) > 1.0e-15 else ""
    return args.results_dir / (
        f"N{args.n_visible:03d}_H{args.n_hidden:03d}_"
        f"J{args.J:.3f}_g{field:.3f}{hz_part}_{model}"
    )


def teacher_observables(args, field: float) -> dict[str, float]:
    metadata = teacher_metadata(args, field)
    observables = metadata.get("observables_reference") or metadata.get("observables_exact")
    teacher = {
        **{f"x_v{i}": float(v) for i, v in enumerate(observables["mean_x"])},
        **{f"z_v{i}": float(v) for i, v in enumerate(observables["mean_z"])},
        **{
            f"zz_v{i}_v{i + 1}": float(v)
            for i, v in enumerate(observables["zz_nearest"])
        },
    }
    teacher["x_magnetization"] = float(np.mean(observables["mean_x"]))
    teacher["z_magnetization_abs_mean"] = float(
        np.mean(np.abs(observables["mean_z"]))
    )
    teacher["z_magnetization_mean"] = float(np.mean(observables["mean_z"]))
    teacher["zz_nearest_mean"] = float(np.mean(observables["zz_nearest"]))
    return teacher


def stable_ess_from_logw(logw: np.ndarray) -> float:
    shifted = logw - np.max(logw)
    weights = np.exp(shifted)
    return float(np.sum(weights) ** 2 / np.sum(weights * weights))


def weighted_estimates(
    sample_indices: np.ndarray,
    logw: np.ndarray,
    values: dict[str, np.ndarray],
    n_visible: int,
) -> tuple[dict[str, float], dict[str, float], float]:
    shifted = logw - np.max(logw)
    weights = np.exp(shifted)
    ess = float(np.sum(weights) ** 2 / np.sum(weights * weights))
    normalized = weights / np.sum(weights)
    estimates: dict[str, float] = {}
    stderr: dict[str, float] = {}
    for name, value in values.items():
        sample_values = value[sample_indices]
        estimate = float(np.sum(normalized * sample_values))
        variance = float(np.sum(normalized * (sample_values - estimate) ** 2))
        estimates[name] = estimate
        stderr[name] = float(np.sqrt(max(variance, 0.0) / max(ess, 1.0)))
    estimates["x_magnetization"] = float(
        np.mean([estimates[f"x_v{i}"] for i in range(n_visible)])
    )
    estimates["z_magnetization_mean"] = float(
        np.mean([estimates[f"z_v{i}"] for i in range(n_visible)])
    )
    estimates["z_magnetization_abs_mean"] = float(
        np.mean(np.abs([estimates[f"z_v{i}"] for i in range(n_visible)]))
    )
    estimates["zz_nearest_mean"] = float(
        np.mean([estimates[f"zz_v{i}_v{i + 1}"] for i in range(n_visible - 1)])
    )
    stderr["x_magnetization"] = float(
        np.sqrt(np.sum([stderr[f"x_v{i}"] ** 2 for i in range(n_visible)])) / n_visible
    )
    stderr["z_magnetization_mean"] = float(
        np.sqrt(np.sum([stderr[f"z_v{i}"] ** 2 for i in range(n_visible)])) / n_visible
    )
    stderr["z_magnetization_abs_mean"] = stderr["z_magnetization_mean"]
    stderr["zz_nearest_mean"] = float(
        np.sqrt(np.sum([stderr[f"zz_v{i}_v{i + 1}"] ** 2 for i in range(n_visible - 1)]))
        / (n_visible - 1)
    )
    return estimates, stderr, ess


def independent_mh_step(
    *,
    states: np.ndarray,
    log_ratio: np.ndarray,
    proposal_log_prob: np.ndarray,
    proposal_mz: np.ndarray,
    beta: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    proposals = sample_from_symmetrized_visible_product(proposal_mz, states.size, rng)
    # The independent proposal is q_mix; the intermediate target is
    # q_mix(s) * exp(beta * (log p(s) - log q_mix(s))).  Proposal terms cancel.
    log_accept = beta * (log_ratio[proposals] - log_ratio[states])
    accept = np.log(rng.random(states.size)) < np.minimum(log_accept, 0.0)
    new_states = states.copy()
    new_states[accept] = proposals[accept]
    del proposal_log_prob
    return new_states, float(np.mean(accept))


def run_ais(
    *,
    log_target: np.ndarray,
    proposal_log_prob: np.ndarray,
    proposal_mz: np.ndarray,
    values: dict[str, np.ndarray],
    n_visible: int,
    num_chains: int,
    num_betas: int,
    mh_steps: int,
    rng: np.random.Generator,
) -> tuple[dict[str, float], dict[str, float], float, float, list[dict[str, float]]]:
    betas = np.linspace(0.0, 1.0, num_betas + 1)
    log_ratio = log_target - proposal_log_prob
    states = sample_from_symmetrized_visible_product(proposal_mz, num_chains, rng)
    logw = np.zeros(num_chains, dtype=np.float64)
    trace = []
    checkpoint_indices = set(np.unique(np.linspace(1, num_betas, min(17, num_betas), dtype=int)))
    accept_rates = []
    for index in range(1, num_betas + 1):
        beta_prev = betas[index - 1]
        beta = betas[index]
        logw += (beta - beta_prev) * log_ratio[states]
        step_accept = []
        for _ in range(mh_steps):
            states, accept = independent_mh_step(
                states=states,
                log_ratio=log_ratio,
                proposal_log_prob=proposal_log_prob,
                proposal_mz=proposal_mz,
                beta=beta,
                rng=rng,
            )
            step_accept.append(accept)
        accept_rates.append(float(np.mean(step_accept)))
        if index in checkpoint_indices:
            estimates, _, ess = weighted_estimates(states, logw, values, n_visible)
            trace.append(
                {
                    "beta": float(beta),
                    "ess": ess,
                    "ess_fraction": ess / num_chains,
                    "acceptance_rate": float(np.mean(accept_rates[-max(1, len(step_accept)) :])),
                    "x_magnetization": estimates["x_magnetization"],
                    "z_magnetization_mean": estimates["z_magnetization_mean"],
                    "zz_nearest_mean": estimates["zz_nearest_mean"],
                }
            )
    estimates, stderr, ess = weighted_estimates(states, logw, values, n_visible)
    return estimates, stderr, ess, float(np.mean(accept_rates)), trace


def row_for_method(
    *,
    field: float,
    model: str,
    method: str,
    estimates: dict[str, float],
    stderr: dict[str, float],
    ess: float,
    num_samples: int,
    exact_model: dict[str, float],
    teacher: dict[str, float],
    aggregate_names: list[str],
) -> dict:
    mse_model = squared_error(estimates, exact_model, aggregate_names)
    mse_teacher = squared_error(estimates, teacher, aggregate_names)
    return {
        "g": field,
        "model": model,
        "method": method,
        "num_samples": num_samples,
        "ess": ess,
        "ess_fraction": ess / num_samples,
        "mse_vs_exact_model": mse_model,
        "mse_vs_teacher": mse_teacher,
        "xbar": estimates["x_magnetization"],
        "xbar_stderr": stderr.get("x_magnetization", np.nan),
        "exact_model_xbar": exact_model["x_magnetization"],
        "teacher_xbar": teacher["x_magnetization"],
        "signed_zbar": estimates["z_magnetization_mean"],
        "signed_zbar_stderr": stderr.get("z_magnetization_mean", np.nan),
        "exact_model_signed_zbar": exact_model["z_magnetization_mean"],
        "teacher_signed_zbar": teacher["z_magnetization_mean"],
        "zzbar": estimates["zz_nearest_mean"],
        "zzbar_stderr": stderr.get("zz_nearest_mean", np.nan),
        "exact_model_zzbar": exact_model["zz_nearest_mean"],
        "teacher_zzbar": teacher["zz_nearest_mean"],
    }


def plot_results(args, rows: list[dict], traces: list[dict]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    methods = [("mf", ":"), ("snis", "--"), ("ais", "-")]
    for col, metric in enumerate(["xbar", "signed_zbar", "zzbar"]):
        for model in MODELS:
            for method, linestyle in methods:
                subset = [
                    row
                    for row in rows
                    if row["model"] == model and row["method"] == method
                ]
                subset.sort(key=lambda row: row["g"])
                axes[0, col].plot(
                    [row["g"] for row in subset],
                    [row[metric] for row in subset],
                    linestyle=linestyle,
                    marker="o",
                    color=COLORS[model],
                    label=f"{MODEL_LABELS[model]} {method.upper()}",
                )
        teacher = []
        for field in args.g_values:
            row = next(row for row in rows if row["g"] == field)
            teacher.append(row[f"teacher_{metric if metric != 'signed_zbar' else 'signed_zbar'}"])
        axes[0, col].plot(args.g_values, teacher, "k--", label="teacher")
        axes[0, col].set_title(metric)
        axes[0, col].set_xlabel("teacher field g")
        axes[0, col].grid(alpha=0.25)
    for col, metric in enumerate(["mse_vs_exact_model", "mse_vs_teacher", "ess_fraction"]):
        for model in MODELS:
            for method, linestyle in methods:
                subset = [
                    row
                    for row in rows
                    if row["model"] == model and row["method"] == method
                ]
                subset.sort(key=lambda row: row["g"])
                axes[1, col].plot(
                    [row["g"] for row in subset],
                    [row[metric] for row in subset],
                    linestyle=linestyle,
                    marker="o",
                    color=COLORS[model],
                    label=f"{MODEL_LABELS[model]} {method.upper()}",
                )
        axes[1, col].set_title(metric)
        axes[1, col].set_xlabel("teacher field g")
        axes[1, col].grid(alpha=0.25)
        if metric != "ess_fraction":
            axes[1, col].set_yscale("log")
    axes[0, 2].legend(fontsize=6)
    fig.suptitle(f"N={args.n_visible}, H={args.n_hidden} AIS vs SNIS vs deterministic MF")
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=180)
    plt.close(fig)

    trace_plot = args.plot.with_name(args.plot.stem + "_trace.png")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for model in MODELS:
        for field in args.g_values:
            subset = [
                row for row in traces if row["model"] == model and row["g"] == field
            ]
            subset.sort(key=lambda row: row["beta"])
            label = f"{MODEL_LABELS[model]}, g={field:g}"
            axes[0].plot([row["beta"] for row in subset], [row["ess_fraction"] for row in subset], label=label)
            axes[1].plot([row["beta"] for row in subset], [row["x_magnetization"] for row in subset], label=label)
            axes[2].plot([row["beta"] for row in subset], [row["zz_nearest_mean"] for row in subset], label=label)
    axes[0].set_title("AIS ESS fraction")
    axes[1].set_title("AIS running <X>")
    axes[2].set_title("AIS running <ZZ>")
    for ax in axes:
        ax.set_xlabel("beta")
        ax.grid(alpha=0.25)
    axes[2].legend(fontsize=6)
    fig.suptitle("AIS checkpoint behavior")
    fig.savefig(trace_plot, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    aggregate_names = (
        [f"x_v{i}" for i in range(args.n_visible)]
        + [f"z_v{i}" for i in range(args.n_visible)]
        + [f"zz_v{i}_v{i + 1}" for i in range(args.n_visible - 1)]
    )
    rows: list[dict] = []
    trace_rows: list[dict] = []
    for field in args.g_values:
        teacher = teacher_observables(args, field)
        for model in MODELS:
            spec = make_mean_field_model(model, args.n_visible, args.n_hidden)
            directory = model_run_dir(args, model, field)
            with np.load(directory / "params_final.npz") as data:
                theta = np.asarray(data["theta"], dtype=np.float64)
            mf = deterministic_mf_expectations(directory / "metrics.npz", args.n_visible)
            visible_mz = np.asarray([mf[f"z_v{i}"] for i in range(args.n_visible)])
            log_target = normalized_log_weights(spec.log_weights(theta))
            target = np.exp(log_target)
            log_proposal = symmetrized_product_log_probabilities(visible_mz)
            values = visible_observable_values(log_target, args.n_visible)
            exact_model = exact_expectations(target, values, args.n_visible)
            exact_model["z_magnetization_mean"] = float(
                np.mean([exact_model[f"z_v{i}"] for i in range(args.n_visible)])
            )
            mf_stderr = {
                "x_magnetization": np.nan,
                "z_magnetization_mean": np.nan,
                "zz_nearest_mean": np.nan,
            }
            rows.append(
                row_for_method(
                    field=field,
                    model=model,
                    method="mf",
                    estimates=mf,
                    stderr=mf_stderr,
                    ess=1.0,
                    num_samples=1,
                    exact_model=exact_model,
                    teacher=teacher,
                    aggregate_names=aggregate_names,
                )
            )
            snis_samples = sample_from_symmetrized_visible_product(
                visible_mz, args.num_chains, rng
            )
            snis, snis_stderr, snis_ess = self_normalized_is(
                sample_indices=snis_samples,
                log_target=log_target,
                log_proposal=log_proposal,
                values=values,
                n_visible=args.n_visible,
            )
            rows.append(
                row_for_method(
                    field=field,
                    model=model,
                    method="snis",
                    estimates=snis,
                    stderr=snis_stderr,
                    ess=snis_ess,
                    num_samples=args.num_chains,
                    exact_model=exact_model,
                    teacher=teacher,
                    aggregate_names=aggregate_names,
                )
            )
            ais, ais_stderr, ais_ess, acceptance, trace = run_ais(
                log_target=log_target,
                proposal_log_prob=log_proposal,
                proposal_mz=visible_mz,
                values=values,
                n_visible=args.n_visible,
                num_chains=args.num_chains,
                num_betas=args.num_betas,
                mh_steps=args.mh_steps,
                rng=rng,
            )
            ais_row = row_for_method(
                field=field,
                model=model,
                method="ais",
                estimates=ais,
                stderr=ais_stderr,
                ess=ais_ess,
                num_samples=args.num_chains,
                exact_model=exact_model,
                teacher=teacher,
                aggregate_names=aggregate_names,
            )
            ais_row["mean_acceptance_rate"] = acceptance
            rows.append(ais_row)
            for item in trace:
                item.update({"g": field, "model": model})
                trace_rows.append(item)
            print(
                f"g={field:g}, {MODEL_LABELS[model]}: "
                f"MF mse={rows[-3]['mse_vs_exact_model']:.3e}, "
                f"SNIS mse={rows[-2]['mse_vs_exact_model']:.3e}, "
                f"AIS mse={rows[-1]['mse_vs_exact_model']:.3e}, "
                f"AIS ESS={ais_ess:.0f}/{args.num_chains}, acc={acceptance:.3f}",
                flush=True,
            )
    csv_path = args.output_stem.with_suffix(".csv")
    npz_path = args.output_stem.with_suffix(".npz")
    trace_csv = args.output_stem.with_name(args.output_stem.name + "_trace").with_suffix(".csv")
    write_union_csv(csv_path, rows)
    write_metrics_npz(npz_path, rows)
    write_csv(trace_csv, trace_rows)
    plot_results(args, rows, trace_rows)
    print(csv_path)
    print(npz_path)
    print(trace_csv)
    print(args.plot)
    print(args.plot.with_name(args.plot.stem + "_trace.png"))


if __name__ == "__main__":
    main()
