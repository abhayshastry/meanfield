import numpy as np
import pytest

from tfim_data_generation.observables import exact_ed_observables
from tfim_data_generation.sampling import (
    bits_to_spins,
    generate_dataset,
    sample_bits_from_probabilities,
    spins_to_bits,
)
from tfim_reference import TFIMParameters, solve_ed


def test_bit_spin_convention_round_trip() -> None:
    bits = np.asarray([[0, 1, 0], [1, 1, 0]], dtype=np.int8)
    spins = bits_to_spins(bits)

    assert np.array_equal(spins, np.asarray([[1, -1, 1], [-1, -1, 1]], dtype=np.int8))
    assert np.array_equal(spins_to_bits(spins), bits)


def test_ed_sampling_matches_probability_vector_shape_and_encoding() -> None:
    params = TFIMParameters(n_sites=4, coupling=1.0, field=1.0)
    ed = solve_ed(params)
    samples = sample_bits_from_probabilities(
        ed.probabilities, params.n_sites, 200, np.random.default_rng(3)
    )

    assert samples.shape == (200, params.n_sites)
    assert set(np.unique(samples)) <= {0, 1}


def test_generate_ed_dataset_records_solver_energies_and_observables() -> None:
    result = generate_dataset(
        n_sites=4,
        coupling=1.0,
        field=1.0,
        n_samples=100,
        seed=5,
        solver="ed",
        dmrg_options={"max_sweeps": 8},
    )

    assert result.samples_bits.shape == (100, 4)
    assert result.samples_spins.shape == (100, 4)
    assert result.probabilities is not None
    assert result.probabilities.sum() == pytest.approx(1.0)
    assert result.psi0 is not None
    assert result.metadata["source_of_truth"] == "simulate.md"
    assert result.metadata["solver_for_samples"] == "exact_diagonalization"
    assert result.metadata["energy_exact_diagonalization"] is not None
    assert result.metadata["energy_jordan_wigner"] is not None
    assert result.metadata["energy_dmrg"] is not None
    assert len(result.metadata["observables_exact"]["mean_x"]) == 4


def test_exact_ed_observables_have_expected_limits() -> None:
    n_sites = 4
    ed = solve_ed(TFIMParameters(n_sites=n_sites, coupling=1.0, field=0.0))
    observables = exact_ed_observables(ed.state, ed.probabilities, n_sites)

    assert np.allclose(observables["zz_nearest"], 1.0)
