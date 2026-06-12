"""Sampling routines for TFIM projective Z-basis datasets."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from tfim_data_generation.observables import (
    exact_ed_observables,
    empirical_observables,
    nearest_neighbor_from_matrix,
)
from tfim_reference import TFIMParameters, jw_ground_energy, solve_dmrg, solve_ed

DEFAULT_ED_CUTOFF = 10


@dataclass(frozen=True)
class DatasetResult:
    """In-memory representation of one TFIM Z-basis dataset."""

    samples_bits: NDArray[np.int8]
    samples_spins: NDArray[np.int8]
    metadata: dict
    probabilities: NDArray[np.float64] | None = None
    psi0: NDArray[np.float64] | NDArray[np.complex128] | None = None


def basis_states_to_bits(
    basis_states: NDArray[np.integer], n_sites: int
) -> NDArray[np.int8]:
    """Convert integer basis-state labels to little-endian Z-basis bits."""
    bits = (basis_states[:, None] >> np.arange(n_sites)) & 1
    return bits.astype(np.int8)


def bits_to_spins(bits: NDArray[np.integer]) -> NDArray[np.int8]:
    """Convert bits using the repository convention: 0 -> +1, 1 -> -1."""
    return (1 - 2 * bits).astype(np.int8)


def spins_to_bits(spins: NDArray[np.integer]) -> NDArray[np.int8]:
    """Convert Pauli-Z eigenvalues +1/-1 to bits 0/1."""
    return ((1 - spins) // 2).astype(np.int8)


def sample_bits_from_probabilities(
    probabilities: NDArray[np.float64],
    n_sites: int,
    n_samples: int,
    rng: np.random.Generator,
) -> NDArray[np.int8]:
    """Draw independent Z-basis bitstrings from an exact probability vector."""
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    basis_states = rng.choice(probabilities.size, size=n_samples, p=probabilities)
    return basis_states_to_bits(basis_states, n_sites)


def choose_solver(n_sites: int, solver: str) -> str:
    """Resolve the requested solver under the simulate.md ED cutoff policy."""
    if solver == "auto":
        return "ed" if n_sites <= DEFAULT_ED_CUTOFF else "dmrg"
    if solver not in {"ed", "dmrg"}:
        raise ValueError("solver must be one of: auto, ed, dmrg")
    return solver


def generate_dataset(
    *,
    n_sites: int,
    coupling: float,
    field: float,
    n_samples: int,
    seed: int,
    longitudinal_field: float = 0.0,
    solver: str = "auto",
    force_ed: bool = False,
    store_psi0: bool = True,
    dmrg_options: dict | None = None,
) -> DatasetResult:
    """Generate one TFIM Z-basis measurement dataset."""
    solver = choose_solver(n_sites, solver)
    params = TFIMParameters(
        n_sites=n_sites,
        coupling=coupling,
        field=field,
        longitudinal_field=longitudinal_field,
    )
    if solver == "ed" and n_sites > params.ed_cutoff and not force_ed:
        raise ValueError(
            f"ED is disabled for n_sites={n_sites}; pass force_ed=True to override"
        )

    rng = np.random.default_rng(seed)
    metadata = _base_metadata(params, n_samples, seed, solver)
    metadata["energy_jordan_wigner"] = (
        jw_ground_energy(params) if abs(params.longitudinal_field) <= 1.0e-15 else None
    )

    if solver == "ed":
        return _generate_ed_dataset(
            params=params,
            n_samples=n_samples,
            rng=rng,
            metadata=metadata,
            store_psi0=store_psi0,
            dmrg_options=dmrg_options,
        )
    return _generate_dmrg_dataset(
        params=params,
        n_samples=n_samples,
        rng=rng,
        metadata=metadata,
        dmrg_options=dmrg_options,
    )


def _generate_ed_dataset(
    *,
    params: TFIMParameters,
    n_samples: int,
    rng: np.random.Generator,
    metadata: dict,
    store_psi0: bool,
    dmrg_options: dict | None,
) -> DatasetResult:
    ed_result = solve_ed(params)
    samples_bits = sample_bits_from_probabilities(
        ed_result.probabilities, params.n_sites, n_samples, rng
    )
    samples_spins = bits_to_spins(samples_bits)

    metadata["solver_for_samples"] = "exact_diagonalization"
    metadata["energy_exact_diagonalization"] = ed_result.energy
    metadata["observables_exact"] = exact_ed_observables(ed_result.state, ed_result.probabilities, params.n_sites)
    metadata["observables_empirical"] = empirical_observables(samples_spins)

    dmrg_result = solve_dmrg(params, options=dmrg_options)
    metadata["energy_dmrg"] = dmrg_result.energy

    return DatasetResult(
        samples_bits=samples_bits,
        samples_spins=samples_spins,
        metadata=metadata,
        probabilities=ed_result.probabilities,
        psi0=ed_result.state if store_psi0 else None,
    )


def _generate_dmrg_dataset(
    *,
    params: TFIMParameters,
    n_samples: int,
    rng: np.random.Generator,
    metadata: dict,
    dmrg_options: dict | None,
) -> DatasetResult:
    dmrg_result = solve_dmrg(params, options=dmrg_options)
    samples_spins = dmrg_result.sample_z(n_samples=n_samples, rng=rng)
    samples_bits = spins_to_bits(samples_spins)

    metadata["solver_for_samples"] = "dmrg"
    metadata["energy_dmrg"] = dmrg_result.energy
    metadata["observables_reference"] = {
        "mean_z": dmrg_result.z_expectation.tolist(),
        "mean_x": dmrg_result.x_expectation.tolist(),
        "zz_nearest": nearest_neighbor_from_matrix(dmrg_result.zz_correlations).tolist(),
    }
    metadata["observables_empirical"] = empirical_observables(samples_spins)

    return DatasetResult(
        samples_bits=samples_bits,
        samples_spins=samples_spins,
        metadata=metadata,
    )


def _base_metadata(
    params: TFIMParameters, n_samples: int, seed: int, solver: str
) -> dict:
    return {
        "stage": "tfim_z_basis_data_generation",
        "model": "TFIM",
        "teacher_model": "LTFIM" if abs(params.longitudinal_field) > 1.0e-15 else "TFIM",
        "boundary_condition": "open",
        "source_of_truth": "simulate.md",
        "N": params.n_sites,
        "J": params.coupling,
        "g": params.field,
        "hz": params.longitudinal_field,
        "hamiltonian": "-J sum_i Z_i Z_(i+1) - g sum_i X_i - hz sum_i Z_i",
        "stoquastic_for": "g >= 0 with computational Z basis",
        "M": n_samples,
        "seed": seed,
        "sampling_basis": "Z",
        "bit_convention": "0 -> +1, 1 -> -1",
        "solver_for_samples": solver,
        "energy_exact_diagonalization": None,
        "energy_dmrg": None,
        "energy_jordan_wigner": None,
        "observables_exact": {
            "mean_z": None,
            "mean_x": None,
            "zz_nearest": None,
        },
        "observables_empirical": {
            "mean_z": None,
            "zz_nearest": None,
        },
    }
