"""Adapters from existing mean-field checkpoints into QCD models."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from qucumber_qcd.models import LatentTransverseQBMSpin, RBMSpin


def load_mean_field_warm_start(
    path: Path,
    *,
    model: str,
    n_visible: int,
    n_hidden: int,
) -> RBMSpin | LatentTransverseQBMSpin:
    """Load an `exact_qbm.mean_field_large` checkpoint as a QCD model."""
    with np.load(path) as data:
        theta = np.asarray(data["theta"], dtype=np.float64)
    cursor = 0
    a = theta[cursor : cursor + n_visible].copy()
    cursor += n_visible
    b = theta[cursor : cursor + n_hidden].copy()
    cursor += n_hidden
    w = theta[cursor : cursor + n_visible * n_hidden].reshape(n_visible, n_hidden).copy()
    cursor += n_visible * n_hidden

    if model == "rbm_cd":
        return RBMSpin(a=a, b=b, w=w)
    if model == "qbm_qcd":
        gamma = theta[cursor : cursor + n_hidden].copy()
        if gamma.size != n_hidden:
            raise ValueError(f"checkpoint {path} does not contain hidden gamma fields")
        return LatentTransverseQBMSpin(a=a, b=b, w=w, gamma=gamma)
    raise ValueError(f"unknown QCD model {model!r}")


def mean_field_checkpoint_path(
    root: Path,
    *,
    n_visible: int,
    n_hidden: int,
    coupling: float,
    field: float,
    model: str,
) -> Path:
    if model == "rbm_cd":
        mf_model = "rbm"
    elif model == "qbm_qcd":
        mf_model = "qbm_latent_transverse"
    else:
        raise ValueError(f"unknown QCD model {model!r}")
    return root / (
        f"N{n_visible:03d}_H{n_hidden:03d}_J{coupling:.3f}_"
        f"g{field:.3f}_{mf_model}"
    ) / "params_final.npz"
