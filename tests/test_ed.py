import numpy as np
import pytest

from tfim_reference.ed import solve_ed
from tfim_reference.model import TFIMParameters


def test_single_site_energy() -> None:
    result = solve_ed(TFIMParameters(n_sites=1, field=2.0))

    assert result.energy == pytest.approx(-2.0)


def test_probability_distribution_is_normalized() -> None:
    result = solve_ed(TFIMParameters(n_sites=6, coupling=1.0, field=1.0))

    assert result.probabilities.sum() == pytest.approx(1.0)
    assert np.all(result.probabilities >= 0)


def test_sampling_uses_z_eigenvalues() -> None:
    n_sites = 4
    result = solve_ed(TFIMParameters(n_sites=n_sites, coupling=1.0, field=0.0))
    samples = result.sample_z(n_sites, n_samples=1_000, rng=np.random.default_rng(7))

    assert set(np.unique(samples)) <= {-1, 1}
    assert np.all(samples[:, :-1] * samples[:, 1:] == 1)


def test_default_ed_cutoff_is_enforced() -> None:
    with pytest.raises(ValueError, match="cutoff=10"):
        solve_ed(TFIMParameters(n_sites=11))

