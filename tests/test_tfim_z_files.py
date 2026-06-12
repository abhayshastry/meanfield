import json

import numpy as np

from tfim_data_generation.io import save_dataset
from tfim_data_generation.sampling import generate_dataset
from tfim_data_generation.validation import validate_dataset


def test_save_and_validate_ed_dataset(tmp_path) -> None:
    result = generate_dataset(
        n_sites=4,
        coupling=1.0,
        field=1.0,
        n_samples=50,
        seed=0,
        solver="ed",
        dmrg_options={"max_sweeps": 8},
    )
    paths = save_dataset(result, tmp_path)

    assert paths.npz.exists()
    assert paths.json.exists()
    with np.load(paths.npz) as data:
        assert set(data.files) == {
            "samples_bits",
            "samples_spins",
            "probabilities",
            "psi0",
        }
    metadata = json.loads(paths.json.read_text(encoding="utf-8"))
    assert metadata["bit_convention"] == "0 -> +1, 1 -> -1"
    assert all(validate_dataset(paths.npz, paths.json).values())
