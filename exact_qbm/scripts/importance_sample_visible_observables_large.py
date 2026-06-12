"""Scalable visible-observable SNIS for RBM/latent-QBM without state enumeration."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np


SUPPORTED_MODELS = ["rbm", "qbm_latent_transverse"]


def relative_error(estimate: float, reference: float, eps: float = 1.0e-3) -> float:
    if abs(reference) <= eps:
        return float("nan")
    return abs(estimate - reference) / abs(reference)


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--n-visible", type=int, required=True)
    parser.add_argument("--n-hidden-values", type=int, nargs="+", required=True)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--g-values", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--hz", type=float, default=0.0)
    parser.add_argument("--M", type=int, default=20_000)
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--proposal", choices=["product", "symmetrized_mixture"], default="symmetrized_mixture")
    parser.add_argument("--models", nargs="+", choices=SUPPORTED_MODELS, default=SUPPORTED_MODELS)
    parser.add_argument("--results-dir", type=Path, default=Path("results/mean_field_large"))
    parser.add_argument("--output", type=Path, required=True)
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


def run_dir(args, n_hidden: int, field: float, model: str) -> Path:
    hz_part = f"_hz{args.hz:.3f}" if abs(args.hz) > 1.0e-15 else ""
    return args.results_dir / (
        f"N{args.n_visible:03d}_H{n_hidden:03d}_J{args.J:.3f}_g{field:.3f}{hz_part}_{model}"
    )


def teacher_metadata(args, field: float) -> dict:
    for solver in ["dmrg", "jw", "ed"]:
        if abs(args.hz) > 1.0e-15:
            stem = (
                f"ltfim_obc_N{args.n_visible:03d}_J{args.J:.3f}_g{field:.3f}_"
                f"hz{args.hz:.3f}_M{args.M:06d}_seed{args.data_seed:03d}_{solver}"
            )
        else:
            stem = (
                f"tfim_obc_N{args.n_visible:03d}_J{args.J:.3f}_g{field:.3f}_"
                f"M{args.M:06d}_seed{args.data_seed:03d}_{solver}"
            )
        path = Path("data/tfim_z_measurements") / f"{stem}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"missing teacher metadata for N={args.n_visible}, g={field}")


def split_theta(theta: np.ndarray, model: str, n_visible: int, n_hidden: int):
    cursor = 0
    a = theta[cursor : cursor + n_visible]
    cursor += n_visible
    b = theta[cursor : cursor + n_hidden]
    cursor += n_hidden
    w = theta[cursor : cursor + n_visible * n_hidden].reshape(n_visible, n_hidden)
    cursor += n_visible * n_hidden
    gamma_h = np.zeros(n_hidden, dtype=np.float64)
    if model == "qbm_latent_transverse":
        gamma_h = theta[cursor : cursor + n_hidden]
    return a, b, w, gamma_h


def model_log_weights(spins: np.ndarray, theta: np.ndarray, model: str, n_hidden: int) -> np.ndarray:
    n_visible = spins.shape[1]
    a, b, w, gamma_h = split_theta(theta, model, n_visible, n_hidden)
    fields_h = b[None, :] + spins @ w
    if model == "rbm":
        hidden_terms = np.sum(np.logaddexp(fields_h, -fields_h), axis=1)
    elif model == "qbm_latent_transverse":
        radii = np.sqrt(fields_h * fields_h + gamma_h[None, :] * gamma_h[None, :])
        hidden_terms = np.sum(np.logaddexp(radii, -radii), axis=1)
    else:
        raise ValueError(f"unsupported model {model!r}")
    return spins @ a + hidden_terms


def product_log_prob(spins: np.ndarray, mz: np.ndarray) -> np.ndarray:
    probs = 0.5 * (1.0 + spins * mz[None, :])
    return np.sum(np.log(np.maximum(probs, 1.0e-300)), axis=1)


def proposal_log_prob(spins: np.ndarray, mz: np.ndarray, proposal: str) -> np.ndarray:
    plus = product_log_prob(spins, mz)
    if proposal == "product":
        return plus
    minus = product_log_prob(spins, -mz)
    return np.logaddexp(plus, minus) - np.log(2.0)


def sample_product(mz: np.ndarray, num_samples: int, rng: np.random.Generator) -> np.ndarray:
    p_plus = 0.5 * (1.0 + mz)
    if p_plus.ndim == 1:
        return np.where(rng.random((num_samples, p_plus.size)) < p_plus[None, :], 1.0, -1.0)
    return np.where(rng.random(p_plus.shape) < p_plus, 1.0, -1.0)


def sample_proposal(mz: np.ndarray, num_samples: int, proposal: str, rng: np.random.Generator) -> np.ndarray:
    if proposal == "product":
        return sample_product(mz, num_samples, rng)
    signs = np.where(rng.random(num_samples) < 0.5, 1.0, -1.0)
    return sample_product(signs[:, None] * mz[None, :], num_samples, rng)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(weights * values))


def estimate_observables(
    samples: np.ndarray,
    logw_model: np.ndarray,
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
        logw_flipped = model_log_weights(flipped, theta, model, n_hidden)
        x_values.append(np.exp(0.5 * (logw_flipped - logw_model)))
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


def deterministic_mf(metrics_path: Path, n_visible: int) -> dict[str, float]:
    with np.load(metrics_path) as data:
        return {
            "x_magnetization": float(data["x_magnetization_model"][-1]),
            "z_magnetization_abs_mean": float(data["z_magnetization_model"][-1]),
            "z_magnetization_mean": float(data.get("z_magnetization_signed_model", data["z_magnetization_model"])[-1]),
            "zz_nearest_mean": float(data["zz_nearest_model"][-1]),
            "visible_mz": np.asarray(
                [float(data[f"z_expectation_v{i}_model"][-1]) for i in range(n_visible)],
                dtype=np.float64,
            ),
        }


def observable_mse(values: dict[str, float], reference: dict[str, float]) -> float:
    names = ["x_magnetization", "z_magnetization_mean", "zz_nearest_mean"]
    return float(np.mean([(values[name] - reference[name]) ** 2 for name in names]))


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    rows = []
    for field in args.g_values:
        metadata = teacher_metadata(args, field)
        observables = metadata.get("observables_reference") or metadata.get("observables_exact")
        teacher = {
            "tfim_energy": float(metadata["energy_dmrg"]),
            "x_magnetization": float(np.mean(observables["mean_x"])),
            "z_magnetization_abs_mean": float(np.mean(np.abs(observables["mean_z"]))),
            "z_magnetization_mean": float(np.mean(observables["mean_z"])),
            "zz_nearest_mean": float(np.mean(observables["zz_nearest"])),
        }
        for n_hidden in args.n_hidden_values:
            for model in args.models:
                directory = run_dir(args, n_hidden, field, model)
                with np.load(directory / "params_final.npz") as data:
                    theta = np.asarray(data["theta"], dtype=np.float64)
                mf = deterministic_mf(directory / "metrics.npz", args.n_visible)
                proposal_mz = np.asarray(mf.pop("visible_mz"), dtype=np.float64)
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
                row = {
                    "g": field,
                    "n_hidden": n_hidden,
                    "model": model,
                    "proposal": args.proposal,
                    "num_samples": args.num_samples,
                    "ess": ess,
                    "ess_fraction": ess / args.num_samples,
                    "mf_mse_vs_teacher": observable_mse(mf, teacher),
                    "is_mse_vs_teacher": observable_mse(is_obs, teacher),
                    "mf_energy_abs_error": abs(mf["tfim_energy_model"] - teacher["tfim_energy"]),
                    "is_energy_abs_error": abs(is_obs["tfim_energy_model"] - teacher["tfim_energy"]),
                    "mf_rel_energy_error": relative_error(
                        mf["tfim_energy_model"], teacher["tfim_energy"]
                    ),
                    "is_rel_energy_error": relative_error(
                        is_obs["tfim_energy_model"], teacher["tfim_energy"]
                    ),
                    "mf_rel_x_error": relative_error(
                        mf["x_magnetization"], teacher["x_magnetization"]
                    ),
                    "is_rel_x_error": relative_error(
                        is_obs["x_magnetization"], teacher["x_magnetization"]
                    ),
                    "mf_rel_z_error": relative_error(
                        mf["z_magnetization_mean"], teacher["z_magnetization_mean"]
                    ),
                    "is_rel_z_error": relative_error(
                        is_obs["z_magnetization_mean"], teacher["z_magnetization_mean"]
                    ),
                    "mf_rel_zz_error": relative_error(
                        mf["zz_nearest_mean"], teacher["zz_nearest_mean"]
                    ),
                    "is_rel_zz_error": relative_error(
                        is_obs["zz_nearest_mean"], teacher["zz_nearest_mean"]
                    ),
                    **{f"mf_{key}": value for key, value in mf.items()},
                    **{f"is_{key}": value for key, value in is_obs.items()},
                    **{f"teacher_{key}": value for key, value in teacher.items()},
                }
                rows.append(row)
                print(
                    f"H={n_hidden:03d}, g={field:.3f}, {model}: "
                    f"ESS={ess:.0f}/{args.num_samples}, "
                    f"MF MSE={row['mf_mse_vs_teacher']:.3e}, "
                    f"IS MSE={row['is_mse_vs_teacher']:.3e}",
                    flush=True,
                )
    write_union_csv(args.output, rows)
    np.savez_compressed(args.output.with_suffix(".npz"), rows=np.asarray(rows, dtype=object))
    print(args.output)
    print(args.output.with_suffix(".npz"))


if __name__ == "__main__":
    main()
