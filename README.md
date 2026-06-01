# TFIM mean-field experiments

Reference solvers and measurement-data experiments for the open-boundary
one-dimensional transverse-field Ising model

```text
H = -J sum_i Z_i Z_(i+1) - g sum_i X_i.
```

The reference solvers generate teacher data and evaluation checks only. They
are not training objectives for the RBM/QBM models.

## Setup

```bash
conda env create -f environment.yml
conda activate tfim-meanfield
python -m pip install -e .
pytest
```

## Solver policy

- Use sparse exact diagonalization for `N <= 10`.
- Compare ED, Jordan-Wigner, and DMRG for `N = 6, 8, 10`.
- Use Jordan-Wigner and DMRG for larger chains.

The detailed acceptance checks live in [simulate.md](simulate.md).

