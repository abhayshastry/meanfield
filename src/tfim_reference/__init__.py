"""Reference solvers for the open-boundary transverse-field Ising model."""

from tfim_reference.dmrg import DMRGResult, solve_dmrg
from tfim_reference.ed import EDResult, solve_ed
from tfim_reference.jordan_wigner import jw_ground_energy
from tfim_reference.model import TFIMParameters

__all__ = [
    "DMRGResult",
    "EDResult",
    "TFIMParameters",
    "jw_ground_energy",
    "solve_dmrg",
    "solve_ed",
]
