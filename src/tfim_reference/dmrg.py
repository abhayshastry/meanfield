"""TeNPy DMRG solver for finite open TFIM chains."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from tenpy.algorithms import dmrg
from tenpy.models.spins import SpinChain
from tenpy.networks.mps import MPS

from tfim_reference.model import TFIMParameters


@dataclass(frozen=True)
class DMRGResult:
    """Ground-state observables and MPS produced by TeNPy."""

    energy: float
    z_expectation: NDArray[np.float64]
    x_expectation: NDArray[np.float64]
    zz_correlations: NDArray[np.float64]
    state: MPS

    def sample_z(
        self, n_samples: int, rng: np.random.Generator
    ) -> NDArray[np.int8]:
        """Draw projective samples encoded as Pauli-Z eigenvalues."""
        if n_samples < 1:
            raise ValueError("n_samples must be positive")
        self.state.canonical_form()
        outcomes = [
            self.state.sample_measurements(rng=rng, norm_tol=1.0e-8)[0]
            for _ in range(n_samples)
        ]
        return (2 * np.asarray(outcomes) - 1).astype(np.int8)


def solve_dmrg(
    params: TFIMParameters, options: dict[str, Any] | None = None
) -> DMRGResult:
    """Return a TeNPy finite-chain DMRG ground state and Pauli observables."""
    model = SpinChain(
        {
            "L": params.n_sites,
            "S": 0.5,
            "Jx": 0.0,
            "Jy": 0.0,
            "Jz": -4.0 * params.coupling,
            "hx": 2.0 * params.field,
            "hz": 2.0 * params.longitudinal_field,
            "bc_MPS": "finite",
        }
    )
    state = MPS.from_product_state(
        model.lat.mps_sites(),
        ["up"] * params.n_sites,
        bc=model.lat.bc_MPS,
        unit_cell_width=params.n_sites,
    )
    dmrg_options = {
        "mixer": True,
        "max_sweeps": 20,
        "max_E_err": 1.0e-10,
        "trunc_params": {"chi_max": 100, "svd_min": 1.0e-12},
    }
    if options is not None:
        dmrg_options.update(options)

    info = dmrg.run(state, model, dmrg_options)
    return DMRGResult(
        energy=float(info["E"]),
        z_expectation=2.0 * state.expectation_value("Sz"),
        x_expectation=2.0 * state.expectation_value("Sx"),
        zz_correlations=4.0 * state.correlation_function("Sz", "Sz"),
        state=state,
    )
