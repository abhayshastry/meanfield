"""Scalable AIS for large visible RBM/latent-QBM observable checks."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from exact_qbm.scripts.importance_sample_visible_observables_large import (
    deterministic_mf,
    model_log_weights,
    observable_mse,
    proposal_log_prob,
    run_dir,
    sample_proposal,
    teacher_metadata,
)


SUPPORTED_MODELS = ["rbm", "qbm_latent_transverse"]


def relative_error(estimate: float, reference: float, eps: float = 1.0e-3) -> float:
    if abs(reference) <= eps:
        return float("nan")
    return abs(estimate - reference) / abs(reference)


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--is-input", type=Path, required=True)
    parser.add_argument("--n-visible", type=int, required=True)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--hz", type=float, default=0.0)
    parser.add_argument("--M", type=int, default=20_000)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--num-chains", type=int, default=20_000)
    parser.add_argument("--num-betas", type=int, default=128)
    parser.add_argument("--mh-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--proposal", choices=["product", "symmetrized_mixture"], default="symmetrized_mixture")
    parser.add_argument("--ess-fraction-threshold", type=float, default=1.0e-3)
    parser.add_argument("--models", nargs="+", choices=SUPPORTED_MODELS, default=SUPPORTED_MODELS)
    parser.add_argument("--results-dir", type=Path, default=Path("results/mean_field_large"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-output", type=Path, default=None)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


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


def stable_weights(logw: np.ndarray) -> tuple[np.ndarray, float]:
    shifted = logw - np.max(logw)
    raw = np.exp(shifted)
    total = np.sum(raw)
    weights = raw / total
    ess = float(total * total / np.sum(raw * raw))
    return weights, ess


def estimate_observables(
    samples: np.ndarray,
    log_model: np.ndarray,
    theta: np.ndarray,
    model: str,
    n_hidden: int,
    weights: np.ndarray,
    *,
    coupling: float,
    field: float,
    longitudinal_field: float,
) -> dict[str, float]:
    n_visible = samples.shape[1]
    x_values = []
    for site in range(n_visible):
        flipped = samples.copy()
        flipped[:, site] *= -1.0
        log_flipped = model_log_weights(flipped, theta, model, n_hidden)
        x_values.append(np.exp(0.5 * (log_flipped - log_model)))
    x_site = np.column_stack(x_values)
    z_site = samples
    zz_site = samples[:, :-1] * samples[:, 1:]
    z_mean_sites = weights @ z_site
    x_mean_sites = weights @ x_site
    zz_mean_sites = weights @ zz_site
    diagonal = -coupling * float(np.sum(zz_mean_sites))
    longitudinal = -longitudinal_field * float(np.sum(z_mean_sites))
    transverse = -field * float(np.sum(x_mean_sites))
    return {
        "tfim_energy_model": diagonal + longitudinal + transverse,
        "tfim_energy_diagonal_part": diagonal,
        "tfim_energy_longitudinal_part": longitudinal,
        "tfim_energy_transverse_part": transverse,
        "x_magnetization": float(np.mean(x_mean_sites)),
        "z_magnetization_abs_mean": float(np.mean(np.abs(z_mean_sites))),
        "z_magnetization_mean": float(np.mean(z_mean_sites)),
        "zz_nearest_mean": float(np.mean(zz_mean_sites)),
    }


def ais_for_model(
    *,
    theta: np.ndarray,
    model: str,
    n_hidden: int,
    proposal_mz: np.ndarray,
    proposal: str,
    coupling: float,
    field: float,
    longitudinal_field: float,
    num_chains: int,
    num_betas: int,
    mh_steps: int,
    rng: np.random.Generator,
) -> tuple[dict[str, float], float, float, list[dict[str, float]]]:
    betas = np.linspace(0.0, 1.0, num_betas + 1)
    states = sample_proposal(proposal_mz, num_chains, proposal, rng)
    log_model = model_log_weights(states, theta, model, n_hidden)
    log_prop = proposal_log_prob(states, proposal_mz, proposal)
    log_ratio = log_model - log_prop
    logw = np.zeros(num_chains, dtype=np.float64)
    accept_rates = []
    trace = []
    checkpoints = set(np.unique(np.linspace(1, num_betas, min(17, num_betas), dtype=int)))
    for beta_index in range(1, num_betas + 1):
        beta_prev = betas[beta_index - 1]
        beta = betas[beta_index]
        logw += (beta - beta_prev) * log_ratio
        step_accept = []
        for _ in range(mh_steps):
            proposal_states = sample_proposal(proposal_mz, num_chains, proposal, rng)
            proposal_log_model = model_log_weights(proposal_states, theta, model, n_hidden)
            proposal_log_prop = proposal_log_prob(proposal_states, proposal_mz, proposal)
            proposal_log_ratio = proposal_log_model - proposal_log_prop
            log_accept = beta * (proposal_log_ratio - log_ratio)
            accept = np.log(rng.random(num_chains)) < np.minimum(log_accept, 0.0)
            if np.any(accept):
                states[accept] = proposal_states[accept]
                log_model[accept] = proposal_log_model[accept]
                log_prop[accept] = proposal_log_prop[accept]
                log_ratio[accept] = proposal_log_ratio[accept]
            step_accept.append(float(np.mean(accept)))
        accept_rates.append(float(np.mean(step_accept)))
        if beta_index in checkpoints:
            _weights, ess = stable_weights(logw)
            trace.append(
                {
                    "beta": float(beta),
                    "ess": ess,
                    "ess_fraction": ess / num_chains,
                    "acceptance_rate": float(np.mean(step_accept)),
                }
            )
    weights, ess = stable_weights(logw)
    observables = estimate_observables(
        states,
        log_model,
        theta,
        model,
        n_hidden,
        weights,
        coupling=coupling,
        field=field,
        longitudinal_field=longitudinal_field,
    )
    return observables, ess, float(np.mean(accept_rates)), trace


def selected_rows(args) -> list[dict[str, str]]:
    rows = read_csv(args.is_input)
    selected = []
    seen = set()
    for row in rows:
        key = (float(row["g"]), int(float(row["n_hidden"])), row["model"])
        if key in seen:
            continue
        if row["model"] not in args.models:
            continue
        if float(row["ess_fraction"]) > args.ess_fraction_threshold:
            continue
        selected.append(row)
        seen.add(key)
    selected.sort(key=lambda row: (float(row["g"]), int(float(row["n_hidden"])), row["model"]))
    return selected


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    selected = selected_rows(args)
    if not selected:
        raise SystemExit("no IS rows matched the requested ESS threshold")
    rows = []
    trace_rows = []
    for is_row in selected:
        field = float(is_row["g"])
        n_hidden = int(float(is_row["n_hidden"]))
        model = is_row["model"]
        directory = run_dir(args, n_hidden, field, model)
        with np.load(directory / "params_final.npz") as data:
            theta = np.asarray(data["theta"], dtype=np.float64)
        mf = deterministic_mf(directory / "metrics.npz", args.n_visible)
        proposal_mz = np.asarray(mf.pop("visible_mz"), dtype=np.float64)
        teacher = teacher_observables(args, field)
        ais_obs, ais_ess, acceptance, trace = ais_for_model(
            theta=theta,
            model=model,
            n_hidden=n_hidden,
            proposal_mz=proposal_mz,
            proposal=args.proposal,
            coupling=args.J,
            field=field,
            longitudinal_field=args.hz,
            num_chains=args.num_chains,
            num_betas=args.num_betas,
            mh_steps=args.mh_steps,
            rng=rng,
        )
        out = {
            "g": field,
            "n_hidden": n_hidden,
            "model": model,
            "proposal": args.proposal,
            "method": "ais",
            "num_chains": args.num_chains,
            "num_betas": args.num_betas,
            "mh_steps": args.mh_steps,
            "ess": ais_ess,
            "ess_fraction": ais_ess / args.num_chains,
            "mean_acceptance_rate": acceptance,
            "ais_mse_vs_teacher": observable_mse(ais_obs, teacher),
            "ais_energy_abs_error": abs(ais_obs["tfim_energy_model"] - teacher["tfim_energy"]),
            "ais_rel_energy_error": relative_error(
                ais_obs["tfim_energy_model"], teacher["tfim_energy"]
            ),
            "ais_rel_x_error": relative_error(
                ais_obs["x_magnetization"], teacher["x_magnetization"]
            ),
            "ais_rel_z_error": relative_error(
                ais_obs["z_magnetization_mean"], teacher["z_magnetization_mean"]
            ),
            "ais_rel_zz_error": relative_error(
                ais_obs["zz_nearest_mean"], teacher["zz_nearest_mean"]
            ),
            "is_num_samples": float(is_row["num_samples"]),
            "is_ess": float(is_row["ess"]),
            "is_ess_fraction": float(is_row["ess_fraction"]),
            "is_mse_vs_teacher": float(is_row["is_mse_vs_teacher"]),
            "is_energy_abs_error": float(is_row["is_energy_abs_error"]),
            "is_rel_energy_error": float(is_row["is_rel_energy_error"]),
            "is_rel_x_error": float(is_row["is_rel_x_error"]),
            "is_rel_z_error": float(is_row["is_rel_z_error"]),
            "is_rel_zz_error": float(is_row["is_rel_zz_error"]),
            "mf_mse_vs_teacher": float(is_row["mf_mse_vs_teacher"]),
            "mf_energy_abs_error": float(is_row["mf_energy_abs_error"]),
            "mf_rel_energy_error": float(is_row["mf_rel_energy_error"]),
            "mf_rel_x_error": float(is_row["mf_rel_x_error"]),
            "mf_rel_z_error": float(is_row["mf_rel_z_error"]),
            "mf_rel_zz_error": float(is_row["mf_rel_zz_error"]),
            **{f"ais_{key}": value for key, value in ais_obs.items()},
            **{f"is_{key}": float(is_row[f"is_{key}"]) for key in ais_obs},
            **{f"teacher_{key}": value for key, value in teacher.items()},
        }
        rows.append(out)
        for item in trace:
            trace_rows.append({"g": field, "n_hidden": n_hidden, "model": model, **item})
        print(
            f"g={field:.3f}, H={n_hidden:03d}, {model}: "
            f"IS ESS frac={out['is_ess_fraction']:.2e}, "
            f"AIS ESS frac={out['ess_fraction']:.2e}, "
            f"IS relE={out['is_rel_energy_error']:.3e}, "
            f"AIS relE={out['ais_rel_energy_error']:.3e}, "
            f"acc={acceptance:.3f}",
            flush=True,
        )
    write_union_csv(args.output, rows)
    np.savez_compressed(args.output.with_suffix(".npz"), rows=np.asarray(rows, dtype=object))
    trace_path = args.trace_output
    if trace_path is None:
        trace_path = args.output.with_name(args.output.stem + "_trace.csv")
    write_union_csv(trace_path, trace_rows)
    print(args.output)
    print(args.output.with_suffix(".npz"))
    print(trace_path)


if __name__ == "__main__":
    main()
