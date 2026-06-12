"""Shared TFIM model parameters."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TFIMParameters:
    """Parameters for H = -J sum_i Z_i Z_(i+1) - g sum_i X_i - hz sum_i Z_i."""

    n_sites: int
    coupling: float = 1.0
    field: float = 1.0
    longitudinal_field: float = 0.0
    ed_cutoff: int = 10

    def __post_init__(self) -> None:
        if self.n_sites < 1:
            raise ValueError("n_sites must be positive")
        if self.ed_cutoff < 1:
            raise ValueError("ed_cutoff must be positive")
