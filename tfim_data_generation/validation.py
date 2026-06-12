"""Validation checks for generated TFIM Z-basis datasets."""

import json
from pathlib import Path

import numpy as np


def validate_dataset(npz_path: str | Path, json_path: str | Path) -> dict[str, bool]:
    """Validate dataset shape, encoding, metadata, and ED probability normalization."""
    with np.load(npz_path) as data:
        samples_bits = data["samples_bits"]
        samples_spins = data["samples_spins"]
        probabilities = data["probabilities"] if "probabilities" in data else None

    metadata = json.loads(Path(json_path).read_text(encoding="utf-8"))
    n_samples = metadata["M"]
    n_sites = metadata["N"]
    checks = {
        "bits_shape": samples_bits.shape == (n_samples, n_sites),
        "bits_encoding": bool(np.isin(samples_bits, [0, 1]).all()),
        "spins_shape": samples_spins.shape == (n_samples, n_sites),
        "spins_encoding": bool(np.isin(samples_spins, [-1, 1]).all()),
        "spin_bit_consistency": bool(np.array_equal(samples_spins, 1 - 2 * samples_bits)),
        "has_jw_energy": (
            metadata["energy_jordan_wigner"] is not None
            if abs(metadata.get("hz", 0.0)) <= 1.0e-15
            else metadata["energy_jordan_wigner"] is None
        ),
        "has_empirical_observables": metadata["observables_empirical"]["mean_z"] is not None,
    }
    if probabilities is not None:
        checks["probabilities_normalized"] = bool(np.isclose(probabilities.sum(), 1.0))
    return checks
