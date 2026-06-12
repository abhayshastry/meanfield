import numpy as np
import pytest

from tfim_reference.dmrg import solve_dmrg
from tfim_reference.ed import solve_ed
from tfim_reference.model import TFIMParameters


def test_dmrg_energy_matches_ed() -> None:
    params = TFIMParameters(n_sites=6, coupling=1.0, field=1.0)

    assert solve_dmrg(params).energy == pytest.approx(solve_ed(params).energy, abs=1e-9)


def test_dmrg_observables_and_samples_use_pauli_convention() -> None:
    params = TFIMParameters(n_sites=4, coupling=1.0, field=1.0)
    result = solve_dmrg(params)
    samples = result.sample_z(n_samples=10, rng=np.random.default_rng(7))

    assert np.all(result.x_expectation > 0)
    assert result.zz_correlations.shape == (params.n_sites, params.n_sites)
    assert samples.shape == (10, params.n_sites)
    assert set(np.unique(samples)) <= {-1, 1}


def test_dmrg_samples_match_longitudinal_field_sign() -> None:
    params = TFIMParameters(n_sites=4, coupling=1.0, field=1.0, longitudinal_field=0.3)
    result = solve_dmrg(params)
    samples = result.sample_z(n_samples=2_000, rng=np.random.default_rng(11))

    assert np.mean(result.z_expectation) > 0.0
    assert np.mean(samples) > 0.0
