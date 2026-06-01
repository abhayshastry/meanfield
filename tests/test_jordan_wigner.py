import pytest

from tfim_reference.ed import solve_ed
from tfim_reference.jordan_wigner import jw_ground_energy
from tfim_reference.model import TFIMParameters


@pytest.mark.parametrize("n_sites", [6, 8, 10])
@pytest.mark.parametrize("field", [0.5, 1.0, 2.0])
def test_jordan_wigner_energy_matches_ed(n_sites: int, field: float) -> None:
    params = TFIMParameters(n_sites=n_sites, coupling=1.0, field=field)

    assert jw_ground_energy(params) == pytest.approx(
        solve_ed(params).energy, abs=1e-10
    )


def test_single_site_jordan_wigner_energy() -> None:
    assert jw_ground_energy(TFIMParameters(n_sites=1, field=2.0)) == -2.0

