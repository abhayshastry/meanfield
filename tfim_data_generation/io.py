"""File naming and persistence for TFIM Z-basis datasets."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from tfim_data_generation.sampling import DatasetResult


@dataclass(frozen=True)
class DatasetPaths:
    """Paths for the paired compressed data and metadata files."""

    npz: Path
    json: Path


def dataset_stem(
    *,
    n_sites: int,
    coupling: float,
    field: float,
    longitudinal_field: float = 0.0,
    n_samples: int,
    seed: int,
    solver: str,
) -> str:
    """Return the standard dataset filename stem."""
    if abs(longitudinal_field) > 1.0e-15:
        return (
            f"ltfim_obc_N{n_sites:03d}_J{coupling:.3f}_g{field:.3f}_"
            f"hz{longitudinal_field:.3f}_M{n_samples:06d}_seed{seed:03d}_{solver}"
        )
    return (
        f"tfim_obc_N{n_sites:03d}_J{coupling:.3f}_g{field:.3f}_"
        f"M{n_samples:06d}_seed{seed:03d}_{solver}"
    )


def save_dataset(result: DatasetResult, output_dir: str | Path) -> DatasetPaths:
    """Save a dataset as compressed NPZ plus JSON metadata."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metadata = result.metadata
    solver_label = (
        "ed"
        if metadata["solver_for_samples"] == "exact_diagonalization"
        else metadata["solver_for_samples"]
    )
    stem = dataset_stem(
        n_sites=metadata["N"],
        coupling=metadata["J"],
        field=metadata["g"],
        longitudinal_field=metadata.get("hz", 0.0),
        n_samples=metadata["M"],
        seed=metadata["seed"],
        solver=solver_label,
    )
    npz_path = output / f"{stem}.npz"
    json_path = output / f"{stem}.json"

    arrays: dict[str, Any] = {
        "samples_bits": result.samples_bits,
        "samples_spins": result.samples_spins,
    }
    if result.probabilities is not None:
        arrays["probabilities"] = result.probabilities
    if result.psi0 is not None:
        arrays["psi0"] = result.psi0
    np.savez_compressed(npz_path, **arrays)
    json_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return DatasetPaths(npz=npz_path, json=json_path)
