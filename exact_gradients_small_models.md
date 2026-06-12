# Exact Fréchet-gradient training for small hidden-unit QBMs

## Purpose

This file defines the next small-system task.

We want to implement **exact likelihood ascent** for hidden-unit QBMs using the
Fréchet-derivative expression for the gradient. This is a diagnostic and
validation layer for the paper.

This task is deliberately limited to small systems. It is not the scalable
mean-field training task.

The project now has the following stages:

1. **TFIM Hamiltonian/reference solvers**  
   Existing code and `simulate.md` define the TFIM convention, reference
   solvers, and energy checks.

2. **TFIM \(Z\)-basis data generation**  
   Existing data-generation instructions define how to sample projective
   \(Z\)-basis measurements from the TFIM ground state.

3. **Exact small-system likelihood training**  
   This file: implement exact likelihood training for small RBM/QBM models,
   using Fréchet derivatives for the QBM likelihood gradient.

4. **Mean-field / scalable training**  
   Do not implement this yet. Wait for separate instructions.

---

## Source of truth

Before editing code, read:

- `simulate.md`;
- the TFIM data-generation instructions;
- the existing solver/data-generation code.

Do not change the TFIM Hamiltonian convention, boundary conditions, or
generated-data conventions.

This task should add an exact-gradient training layer that consumes the
generated \(Z\)-basis datasets.

---

## Scientific context

For a hidden-unit QBM with full Hamiltonian

\[
H_\theta = \sum_r \theta_r H_r ,
\]

define

\[
A_\theta = e^{H_\theta},
\qquad
Z_\theta = \operatorname{Tr} A_\theta,
\qquad
R_\theta = \operatorname{Tr}_L A_\theta .
\]

The visible model density operator is

\[
\widetilde\rho_\theta
=
\frac{R_\theta}{Z_\theta}.
\]

Given a visible target density operator \(\widetilde\eta\), the quantum
log-likelihood is

\[
\mathcal L_Q(\theta)
=
\operatorname{Tr}\!\left[
    \widetilde\eta \log \widetilde\rho_\theta
\right].
\]

Since

\[
\log \widetilde\rho_\theta
=
\log R_\theta - \log Z_\theta,
\]

we have

\[
\mathcal L_Q(\theta)
=
\operatorname{Tr}[\widetilde\eta \log R_\theta]
-
\log Z_\theta .
\]

The exact gradient is

\[
\frac{\partial \mathcal L_Q}{\partial \theta_r}
=
\operatorname{Tr}\!\left[
    \widetilde\eta\,
    D\log_{R_\theta}
    \left(
        \operatorname{Tr}_L[
            D\exp_{H_\theta}(H_r)
        ]
    \right)
\right]
-
\operatorname{Tr}[\rho_\theta H_r],
\]

where

\[
\rho_\theta=\frac{e^{H_\theta}}{Z_\theta}.
\]

This is the main expression to implement.

Use the paper's sign convention consistently. If an existing module uses
\(\rho=e^{-H}/Z\), document the sign change and adapt the gradient
accordingly. Do not silently mix conventions.

---

## Scope

Implement the exact Fréchet-gradient machinery for small systems.

Allowed:

- full dense matrices;
- sparse exact diagonalization only for teacher data;
- exact visible-state enumeration;
- exact finite-difference checks;
- exact small-system likelihood ascent.

Not allowed in this task:

- contrastive divergence;
- MCMC;
- mean-field training;
- importance sampling;
- large-system approximations;
- quantum-computer simulation frameworks unless already used in the repo.

This task is for correctness, not scalability.

---

## System-size limits

Use exact dense methods only for small total Hilbert-space dimension.

Default limits:

```text
n_visible <= 6
n_hidden <= 6
n_total = n_visible + n_hidden <= 10
```
If a user asks for larger systems, the script should warn that exact
Fréchet-gradient training is exponential and is meant only for validation.

---

## Target density operator from data

The generated TFIM data are \(Z\)-basis bitstrings.

For exact small-system training, construct a diagonal visible target density
operator from the empirical histogram:

\[
\widetilde\eta
=
\sum_v \widehat p_{\rm data}(v)\, |v\rangle\langle v| .
\]

Use the same bit/spin convention as the data-generation code.

Also support an exact target distribution when the `.npz` file contains the
exact probability vector from ED:

\[
\widetilde\eta_{\rm exact}
=
\sum_v p_{\rm TFIM}(v)\, |v\rangle\langle v| .
\]

The default should be empirical data. An option may allow exact probabilities
for debugging.

---

## Required modules

Add code in a folder consistent with the repository layout. If no convention
exists, use something like:

```text
exact_qbm/
    README.md
    src/
        frechet.py
        partial_trace.py
        likelihood.py
        hamiltonians.py
        train_exact.py
        observables.py
    scripts/
        train_exact_qbm.py
        check_frechet_gradients.py
    configs/
        exact_qbm_small.yaml
    tests/
        test_frechet.py
        test_partial_trace.py
        test_likelihood_gradients.py
        test_observables.py
```

Adapt this layout if the repository already has a preferred structure.

---

## Fréchet derivative implementations

### 1. Fréchet derivative of the exponential

For a Hermitian matrix \(H\) and perturbation \(E\),

\[
D\exp_H(E)
\]

may be implemented either by:

1. `scipy.linalg.expm_frechet`, if available; or
2. an eigenbasis divided-difference formula.

For Hermitian \(H=U\operatorname{diag}(\lambda)U^\dagger\),

\[
D\exp_H(E)
=
U\left[
    f^{\exp}_{ab}
    (U^\dagger E U)_{ab}
\right]U^\dagger,
\]

where

\[
f^{\exp}_{ab}
=
\begin{cases}
e^{\lambda_a}, & a=b,\\
\dfrac{e^{\lambda_a}-e^{\lambda_b}}{\lambda_a-\lambda_b}, & a\neq b.
\end{cases}
\]

Use a stable near-degenerate branch when
\(|\lambda_a-\lambda_b|\) is very small.

### 2. Fréchet derivative of the logarithm

Implement the logarithm derivative using the eigenbasis divided-difference
formula.

For a positive definite Hermitian matrix \(R=U\operatorname{diag}(\mu)U^\dagger\),

\[
D\log_R(B)
=
U\left[
    f^{\log}_{ab}
    (U^\dagger B U)_{ab}
\right]U^\dagger,
\]

where

\[
f^{\log}_{ab}
=
\begin{cases}
1/\mu_a, & a=b,\\
\dfrac{\log \mu_a-\log \mu_b}{\mu_a-\mu_b}, & a\neq b.
\end{cases}
\]

Symmetrize numerical outputs when appropriate:

\[
X \leftarrow (X+X^\dagger)/2.
\]

If \(R\) has eigenvalues below a numerical floor, raise a clear error or apply
a documented regularization. Do not silently proceed with invalid logs.

---

## Partial trace

Implement a robust partial trace over hidden units.

For a full operator on

\[
\mathcal H_V\otimes\mathcal H_L,
\]

with dimensions

```text
d_visible = 2**n_visible
d_hidden = 2**n_hidden
```

the function should compute

\[
\operatorname{Tr}_L A.
\]

Add tests using product operators:

\[
A=A_V\otimes A_L,
\]

for which

\[
\operatorname{Tr}_L A
=
A_V\,\operatorname{Tr}(A_L).
\]

---

## Likelihood and gradient functions

Implement:

```python
qbm_log_likelihood(theta, terms, eta_visible, dims, convention="+H")
qbm_gradient_frechet(theta, terms, eta_visible, dims, convention="+H")
```

where:

- `theta` is a vector of parameters;
- `terms` is a list of full-system Hermitian matrices \(H_r\);
- `eta_visible` is the visible target density matrix;
- `dims` contains visible and hidden Hilbert-space dimensions;
- `convention` documents whether the model is \(e^H/Z\) or \(e^{-H}/Z\).

The likelihood computation should use:

\[
A=e^H,
\qquad
R=\operatorname{Tr}_L A,
\qquad
Z=\operatorname{Tr} A,
\]

\[
\mathcal L_Q
=
\operatorname{Tr}[\eta\log R]-\log Z.
\]

The gradient should use:

\[
g_r
=
\operatorname{Tr}\left[
    \eta\,D\log_R\left(
        \operatorname{Tr}_L[D\exp_H(H_r)]
    \right)
\right]
-
\operatorname{Tr}[\rho H_r].
\]

Use real parts for final scalar results after checking imaginary numerical
noise is negligible.

---

## Hamiltonian parameterizations for tests

Implement two parameterizations.

### 1. Generic small QBM

Allow arbitrary Pauli terms on visible and hidden qubits, including visible
transverse fields, hidden transverse fields, and noncommuting interactions.

This is the main reason for implementing the Fréchet derivative expression:
it should work for any finite-dimensional Hamiltonian.

Examples of terms:

\[
Z_i^V,\quad X_i^V,\quad Z_j^H,\quad X_j^H,\quad
Z_i^V Z_j^H,\quad X_i^V X_j^H,\quad Z_i^V X_j^H.
\]

Use this only for small gradient checks.

### 2. Restricted latent-transverse QBM

Also implement the restricted model:

\[
H_\theta
=
\sum_i a_i Z_i^V
+
\sum_j b_j Z_j^H
+
\sum_{ij} W_{ij} Z_i^V Z_j^H
+
\sum_j \Gamma_j X_j^H .
\]

Visible transverse fields are zero in this restricted model.

This model has an analytic unnormalized visible marginal:

\[
\widetilde p_\theta(v)
=
\exp(a^\top v)
\prod_j
2\cosh
\left(
    \sqrt{
        \left(b_j+\sum_i W_{ij}v_i\right)^2
        +\Gamma_j^2
    }
\right).
\]

Use this restricted model for additional sanity checks:

- compare the Fréchet-gradient likelihood against the analytic marginal
  likelihood;
- verify that \(\Gamma=0\) reduces to the classical RBM marginal.

---

## Exact likelihood ascent

Implement full-batch gradient ascent for small systems.

Required optimizers:

- simple gradient ascent;
- Adam if the repository already has a utility or dependency.

Track at every epoch:

- training log-likelihood;
- validation log-likelihood if a validation split is provided;
- gradient norm;
- parameter norm;
- maximum absolute gradient component;
- runtime per epoch.

Do not implement mean-field approximations in this task.

---

## TFIM energy diagnostic from a learned visible marginal

Implement a reusable function to estimate the TFIM ground-state energy from
a visible probability model interpreted as a positive-real wavefunction.

Given an unnormalized visible marginal \(\widetilde p_\theta(v)\), define

\[
\psi_\theta(v)=\sqrt{p_\theta(v)}.
\]

For

\[
H_{\rm TFIM}
=
-J\sum_{i=1}^{N-1} Z_iZ_{i+1}
-
g\sum_i X_i ,
\]

the local energy is

\[
E_{\rm loc}(v)
=
-J\sum_{i=1}^{N-1} v_i v_{i+1}
-
g\sum_{i=1}^{N}
\sqrt{
    \frac{\widetilde p_\theta(v^{(i)})}
         {\widetilde p_\theta(v)}
},
\]

where \(v^{(i)}\) is the configuration obtained by flipping spin \(i\).

For small systems, compute the exact model energy by enumerating all visible
states:

\[
E_\theta
=
\sum_v p_\theta(v)E_{\rm loc}(v).
\]

Implement:

```python
tfim_energy_from_visible_log_weights(log_unnormalized_p, n_visible, J, g)
```

where `log_unnormalized_p(v)` returns \(\log \widetilde p_\theta(v)\).

Also compute:

- diagonal energy contribution
  \[
  E_Z=-J\sum_i \langle Z_iZ_{i+1}\rangle;
  \]
- transverse contribution
  \[
  E_X=-g\sum_i \langle X_i\rangle;
  \]
- site-averaged transverse magnetization
  \[
  \bar X = \frac{1}{N}\sum_i \langle X_i\rangle.
  \]

This diagnostic is for evaluation only. It is not the training objective.

---

## Sanity checks

Add tests for the following.

### Fréchet derivative checks

1. `Dexp` finite-difference check:

\[
\frac{e^{H+\epsilon E}-e^H}{\epsilon}
\approx
D\exp_H(E).
\]

2. `Dlog` finite-difference check:

\[
\frac{\log(R+\epsilon B)-\log R}{\epsilon}
\approx
D\log_R(B).
\]

Use small Hermitian positive definite matrices.

### Partial trace checks

Check product operators:

\[
\operatorname{Tr}_L(A_V\otimes A_L)
=
A_V\operatorname{Tr}(A_L).
\]

### Likelihood-gradient checks

For random small Hamiltonian terms and random parameters, compare

\[
g_r^{\rm Frechet}
\]

against finite differences of the exact likelihood.

Use small systems such as:

```text
n_visible = 2
n_hidden = 1
```

and

```text
n_visible = 3
n_hidden = 2
```

### Fully visible check

When `n_hidden=0`, the formula should reduce to the fully visible result:

\[
\frac{\partial \mathcal L}{\partial\theta_r}
=
\operatorname{Tr}[\eta H_r]
-
\operatorname{Tr}[\rho H_r].
\]

### Restricted QBM analytic marginal check

For the restricted latent-transverse QBM, compare:

1. likelihood from the full matrix formula;
2. likelihood from the analytic visible marginal.

They must agree for small systems.

### Classical RBM limit

For the restricted latent-transverse QBM with all \(\Gamma_j=0\), compare the
analytic visible marginal to the classical RBM visible marginal.

### TFIM energy diagnostic check

For an exact TFIM probability vector from ED, evaluate the positive-real local
energy estimator by enumeration. It should agree with the reference TFIM
ground-state energy from the solver layer, up to numerical tolerance.

---

## Initial command-line scripts

Implement:

```bash
python exact_qbm/scripts/check_frechet_gradients.py
```

This should run the derivative and finite-difference tests.

Implement:

```bash
python exact_qbm/scripts/train_exact_qbm.py \
    --data data/tfim_z_measurements/tfim_obc_N008_J1.000_g1.000_M001000_seed000_ed.npz \
    --n-visible 6 \
    --n-hidden 4 \
    --model restricted_latent_transverse \
    --epochs 200 \
    --lr 0.01
```


---

## Logging outputs

Each training run should save:

```text
results/exact_qbm/
    run_config.json
    metrics.csv
    params_final.npz
```

`metrics.csv` should contain:

```text
epoch
train_log_likelihood
valid_log_likelihood
gradient_norm
parameter_norm
tfim_energy_model
tfim_energy_reference
tfim_energy_error
tfim_energy_diagonal_part
tfim_energy_transverse_part
x_magnetization_model
runtime_seconds
```

If a metric is unavailable for a given model, store `NaN` and document why.

---

## Important instruction

Do not implement the scalable mean-field training method yet.

Do not implement importance sampling yet.

Do not implement large-system training yet.

This task is only to validate:

1. exact hidden-unit QBM likelihood gradients via Fréchet derivatives;
2. exact small-system likelihood ascent;
3. the TFIM energy diagnostic from an exact learned visible marginal.

Wait for separate instructions before adding mean-field or importance-sampling
approximations.
