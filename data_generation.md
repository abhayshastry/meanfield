# TFIM Z-basis data generation

## Purpose of this file

This file gives instructions for **stage 2** of the project: generating projective measurement data from the TFIM ground state.

The project has three separate stages:

1. **TFIM Hamiltonian/reference solvers**  
   Implement the 1D TFIM and evaluate its ground-state energy using exact diagonalization, Jordan--Wigner, and DMRG.  
   These instructions already exist in `simulate.md`.

2. **Data generation**  
   Use the TFIM ground state from stage 1 to generate projective \(Z\)-basis measurement samples.

3. **Model reconstruction**  
   Train RBM/QBM models with \(N\) visible units using the generated measurement data.  
   This is not part of the present task.

This file must not override or contradict `simulate.md`.

If there is any ambiguity about the Hamiltonian sign convention, boundary conditions, solver thresholds, or reference-solver policy, follow `simulate.md`.

---

## Source of truth

Use the TFIM model and reference-solver conventions already defined in `simulate.md`.

In particular:

- use the same 1D TFIM Hamiltonian;
- use open boundary conditions;
- use the same sign convention;
- use the same ED cutoff;
- use the same ED/JW/DMRG sanity checks;
- do not train RBM/QBM models by minimizing the TFIM energy.

This task should reuse the existing TFIM solver code wherever possible. Do not duplicate Hamiltonian construction if the repository already provides it.

---

## Data to generate

Given a TFIM ground state \(\psi_0\), generate independent projective measurements in the \(Z\) basis.

The target distribution is

\[
p_{\rm TFIM}(z)=|\psi_0(z)|^2.
\]

Each sample is a bitstring

\[
z=(z_1,\ldots,z_N).
\]

Use the convention already used by the TFIM code. If no convention is yet exposed by the code, use:

```text
bit 0 -> spin +1
bit 1 -> spin -1
```

Also store the spin version

\[
s_i = 1 - 2z_i .
\]

---

## Folder organization

Keep data-generation scripts and generated data separate from both the TFIM solver code and the future RBM/QBM model code.

Create a folder such as:

```text
tfim_data_generation/
    README.md
    configs/
        tfim_z_small.yaml
        tfim_z_scaling.yaml
    scripts/
        generate_tfim_z_data.py
        validate_tfim_z_data.py
    src/
        sampling.py
        io.py
        observables.py
    tests/
        test_tfim_z_sampling.py
        test_tfim_z_files.py

data/
    tfim_z_measurements/
        ...
```

If the repository already has a preferred layout, adapt this structure to the existing convention, but keep the following separation clear:

```text
TFIM reference solvers      -> existing model/simulation code
TFIM measurement datasets   -> data/tfim_z_measurements/
RBM/QBM training code       -> not part of this task
```

---

## Solver usage policy

Do not redefine the solver policy. Use `simulate.md`.

For data generation, apply the following practical rule.

### Small systems: \(N \leq 10\)

Use exact diagonalization to obtain the full ground-state vector \(\psi_0\).

Then compute

\[
p(z)=|\psi_0(z)|^2
\]

and sample independent bitstrings from this exact distribution.

For these datasets, store the exact probability vector if feasible.

Also include in metadata the energies already computed by:

- exact diagonalization;
- Jordan--Wigner;
- DMRG.

These are sanity checks inherited from `simulate.md`.

### Larger systems: \(N > 10\)

Do not use exact diagonalization by default.

Use the existing DMRG/tensor-network ground state to generate projective \(Z\)-basis samples.

Use Jordan--Wigner only as an energy sanity check, as specified in `simulate.md`.

If the DMRG backend does not yet support direct \(Z\)-basis sampling from the MPS, implement a clean interface and document the missing method before attempting a workaround.

---

## Dataset sizes

Make the number of samples configurable.

Use these default sample counts:

```text
M_values = [2500, 5000, 10000, 20000, 50000, 100000]
```

Also support linear-in-\(N\) scaling:

```text
M = c * N
c_values = [250, 500, 1000]
```

The first test dataset should be small:

```text
N = 8
J = 1.0
g = 1.0
M = 1000
seed = 0
solver = ed
```

---

## Field values

Initial values:

```text
g/J in [0.5, 1.0, 2.0]
```

Later scaling studies may add:

```text
g/J in [0.2, 0.5, 0.8, 1.0, 1.2, 2.0, 5.0]
```

The point \(g/J=1\) should be included as a critical-region stress test, but do not assume that mean-field reconstruction will perform best there.

---

## Output format

Each dataset should be saved as a compressed `.npz` file plus a `.json` metadata file.

Example:

```text
data/tfim_z_measurements/tfim_obc_N008_J1.000_g1.000_M010000_seed000_ed.npz
data/tfim_z_measurements/tfim_obc_N008_J1.000_g1.000_M010000_seed000_ed.json
```

The `.npz` file must contain:

```text
samples_bits      shape (M, N), dtype int8, values 0/1
samples_spins     shape (M, N), dtype int8, values +1/-1
```

For exact diagonalization datasets with \(N\leq 10\), also store:

```text
probabilities     shape (2**N,), dtype float64
psi0              shape (2**N,), dtype float64 or complex128
```

Make storing `psi0` optional if file size becomes an issue.

---

## Metadata

The `.json` file should include:

```json
{
  "stage": "tfim_z_basis_data_generation",
  "model": "TFIM",
  "boundary_condition": "open",
  "source_of_truth": "simulate.md",
  "N": 8,
  "J": 1.0,
  "g": 1.0,
  "M": 10000,
  "seed": 0,
  "sampling_basis": "Z",
  "bit_convention": "0 -> +1, 1 -> -1",
  "solver_for_samples": "exact_diagonalization",
  "energy_exact_diagonalization": null,
  "energy_dmrg": null,
  "energy_jordan_wigner": null,
  "observables_exact": {
    "mean_z": null,
    "mean_x": null,
    "zz_nearest": null
  },
  "observables_empirical": {
    "mean_z": null,
    "zz_nearest": null
  }
}
```

Fill all values that are available from the existing TFIM code.

---

## Observables to compute

For every generated dataset, compute empirical observables from samples:

\[
\langle Z_i\rangle_{\rm emp},
\]

\[
\langle Z_iZ_{i+1}\rangle_{\rm emp}.
\]

For exact diagonalization datasets, also compute exact values:

\[
\langle Z_i\rangle_{\rm exact},
\]

\[
\langle Z_iZ_{i+1}\rangle_{\rm exact},
\]

\[
\langle X_i\rangle_{\rm exact},
\]

and the exact ground-state energy.

For DMRG datasets, store the reference observables provided by the tensor-network backend.

---

## Validation checks

Implement validation scripts and tests.

For \(N\leq 10\):

1. Check that the exact probability vector satisfies

\[
\sum_z p(z)=1.
\]

2. Check that `samples_bits` has shape `(M, N)` and contains only `0` and `1`.

3. Check that `samples_spins` has shape `(M, N)` and contains only `+1` and `-1`.

4. Check that empirical \(\langle Z_i\rangle\) agrees with exact \(\langle Z_i\rangle\) within sampling error.

5. Check that empirical \(\langle Z_iZ_{i+1}\rangle\) agrees with exact \(\langle Z_iZ_{i+1}\rangle\) within sampling error.

6. Check that metadata records the ED/JW/DMRG energies already computed by the solver layer.

For \(N>10\):

1. Check output shape and encoding.
2. Check that DMRG energy agrees with Jordan--Wigner energy within the tolerance used in `simulate.md`.
3. Check that sample observables are finite and lie within physical bounds.

---

## Command-line interface

Implement a script such as:

```bash
python tfim_data_generation/scripts/generate_tfim_z_data.py \
    --N 8 \
    --J 1.0 \
    --g 1.0 \
    --M 10000 \
    --seed 0 \
    --solver ed \
    --output-dir data/tfim_z_measurements
```

Supported solvers:

```text
ed
dmrg
```

Default behavior:

```text
N <= 10    -> ed
N > 10     -> dmrg
```

The script should refuse to run ED for \(N>10\) unless the user passes an explicit override flag such as:

```bash
--force-ed
```

---

## Immediate deliverable

Before implementing RBM or QBM training, complete only this data-generation layer.

Deliver:

1. data-generation folder;
2. \(Z\)-basis sampling from exact ground-state vectors for \(N\leq 10\);
3. DMRG/MPS \(Z\)-basis sampling interface for \(N>10\);
4. `.npz` data files and `.json` metadata;
5. validation scripts;
6. tests;
7. one generated test dataset:

```text
N = 8
J = 1.0
g = 1.0
M = 1000
seed = 0
solver = ed
```

Do not implement RBM or QBM training in this task.
