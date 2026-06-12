# TFIM Z-basis Data Generation

This package generates projective Z-basis measurement datasets from the TFIM
reference solvers. The Hamiltonian convention, open boundary condition, and ED
cutoff are inherited from `simulate.md`.

Example:

```bash
python tfim_data_generation/scripts/generate_tfim_z_data.py \
  --N 8 --J 1.0 --g 1.0 --M 1000 --seed 0 --solver ed \
  --output-dir data/tfim_z_measurements
```
