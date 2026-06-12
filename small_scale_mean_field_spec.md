# Codex task: small-scale variational mean-field tests for RBM and QBM variants

## Context

We already have small-scale exact code for the following three models:

1. **RBM / classical Boltzmann model**
2. **QBM with latent-only transverse fields**
3. **QBM with full transverse fields**

These existing exact implementations already went through the usual small-scale checks. The current task is to add a **small-scale variational mean-field implementation** for all three models and compare the mean-field quantities against the exact quantities wherever possible.

The data-generation/data-loading part already exists. Do **not** redesign the data layer unless absolutely necessary. The existing code may already support data as probability tables, diagonal density matrices, or visible samples. Use the conventions already present in the repository.

The next, separate task will be a scalable mean-field implementation. This markdown is only for the **small-scale sanity-check version**.

---

## Important instruction about conventions

The existing codebase already has conventions for:

- spin encoding, e.g. `{0,1}` or `{-1,+1}`;
- Hamiltonian sign convention;
- whether the Gibbs state is written as `exp(H)/Z` or `exp(-beta H)/Z`;
- parameter names and ordering;
- data format;
- objective direction, e.g. likelihood ascent vs relative-entropy descent;
- exact likelihood/objective routines.

**Do not silently change these conventions.**

Implement the mean-field code in a way that is internally consistent with the existing code. If the existing exact code uses

```text
rho(theta) = exp(H(theta)) / Tr exp(H(theta))
```

then the mean-field proxy must use the same convention. If it uses

```text
rho(theta) = exp(-beta H(theta)) / Z
```

then adapt the signs accordingly. The formulas below are written in the `exp(H)/Z` convention because that is the convention used in our derivation. However, the implementation should follow the repository's actual convention.

Add comments/docstrings wherever signs could be confusing.

---

## High-level goal

Add mean-field training/evaluation code for small systems for:

1. RBM / classical BM limit;
2. latent-only transverse QBM;
3. full-transverse QBM.

For each model, compute and track:

- the deterministic mean-field proxy `S_MF`;
- the corresponding mean-field likelihood proxy `L_MF_proxy = -S_MF - S_data`;
- exact quantum likelihood wherever available/meaningful in the existing code;
- exact relative entropy or quantum likelihood where already available;
- finite-difference checks of the mean-field proxy gradients;
- small-system importance-sampling diagnostics using the mean-field product distribution as proposal.

---

## Mathematical target

### 1. Model

We consider Hamiltonian-based density-operator models of the form

```text
rho_theta = exp(H_theta) / Z_theta,
Z_theta = Tr exp(H_theta).
```

The generic QBM Hamiltonian has terms of the form

```text
H_theta = sum_r theta_r H_r.
```

In a transverse-field Ising-style parameterization this usually includes terms such as

```text
Z_i,
Z_i Z_j,
X_i.
```

For the RBM/classical model, all transverse fields are zero. For the latent-only transverse QBM, transverse fields are present only on latent units. For the full-transverse QBM, transverse fields may be present on both visible and latent units.

Again: use the actual Hamiltonian convention already implemented in the repository.

---

## 2. Exact objective, QELBO route, and mean-field proxy

The quantum likelihood is

```text
L_q(theta) = Tr[eta_visible log rho_visible(theta)],
rho_visible(theta) = Tr_latent rho_theta.
```

Let `eta` be any extension of the visible data density matrix `eta_visible`, satisfying

```text
Tr_latent eta = eta_visible.
```

By monotonicity of quantum relative entropy,

```text
L_q(theta) >= Tr[eta log rho_theta] + S(eta) - S(eta_visible).
```

Using `log rho_theta = H_theta - log Z_theta`, this becomes

```text
L_q(theta) >= <H_theta>_eta - log Z_theta + S(eta) - S(eta_visible).
```

Now approximate both:

1. the data-side extension `eta` by a mean-field extension `eta_mf`;
2. the model-side Gibbs state by a product mean-field state `rho_mf`.

Using the Gibbs variational principle,

```text
log Z_theta = sup_sigma { <H_theta>_sigma + S(sigma) }.
```

Under the product mean-field approximation,

```text
log Z_theta approx <H_theta>_rho_mf + S(rho_mf).
```

Therefore the mean-field likelihood proxy is

```text
L_MF(theta)
  = <H_theta>_eta_mf
    - <H_theta>_rho_mf
    + S(eta_mf)
    - S(rho_mf)
    - S(eta_visible).
```

The mean-field relative-entropy proxy is

```text
S_MF(theta)
  = <H_theta>_rho_mf
    - <H_theta>_eta_mf
    + S(rho_mf)
    - S(eta_mf).
```

Hence

```text
L_MF(theta) = -S_MF(theta) - S(eta_visible).
```

`S(eta_visible)` is independent of `theta` and comes from the data only.

Track the following consistently:

```text
S_MF
S_data = S(eta_visible)
L_MF_proxy = -S_MF - S_data
```

This `L_MF_proxy` is the data-entropy-inclusive likelihood proxy and should be the quantity compared against the exact quantum likelihood `L_q` whenever `L_q` is available. The quantity `-S_MF` may optionally be logged as a drop-constant proxy, but it should not be called the likelihood proxy because it omits the data entropy shift.

Use `S_MF` as the primary training proxy if the existing code is written in relative-entropy-descent language. Use `L_MF_proxy` if the existing code is written in likelihood-ascent language.

---

## 3. Data-side mean-field extension

For diagonal/classical visible data, which is what we will mostly be working with,

```text
eta_visible = sum_v p_data(v) |v><v|.
```

Use the mean-field extension

```text
eta_mf = sum_v p_data(v) |v><v| tensor tau_v,
```

where

```text
tau_v = tensor_{ell in latent} tau_{ell|v}.
```

Each latent single-qubit state should be represented by its mean-field moments, at minimum

```text
m_z[ell | v] = <Z_ell>_{tau_v}
m_x[ell | v] = <X_ell>_{tau_v}
```

when transverse fields are present.

For visible units in the data-side extension,

```text
<Z_i>_{eta_mf | v} = v_i
<X_i>_{eta_mf | v} = 0
```

assuming the visible data are classical computational-basis states. This matters especially for the full-transverse QBM: the data-side visible transverse expectation should be zero, while the model-side visible transverse expectation may be nonzero.

Because the visible blocks are orthogonal,

```text
S(eta_mf) = S(eta_visible) + sum_v p_data(v) S(tau_v).
```

Therefore the same data-entropy-inclusive likelihood proxy can be evaluated in the visible-configuration form

```text
L_MF_proxy(theta)
  = sum_v p_data(v) [ A_clamp_MF(v; theta) - A_model_MF(theta) ],
```

where

```text
A_clamp_MF(v; theta)
  = <H_theta>_{|v><v| tensor tau_v} + S(tau_v),

A_model_MF(theta)
  = <H_theta>_{rho_mf} + S(rho_mf).
```

This expression is equal to `-S_MF - S(eta_visible)` because the visible data entropy in `S(eta_mf)` cancels the explicit `-S(eta_visible)` term. Codex should still compute and log `S(eta_visible)` so that the identity

```text
L_MF_proxy == -S_MF - S(eta_visible)
```

can be checked numerically.

For sample data,

```text
L_MF_proxy(theta) approx (1/N) sum_a [ A_clamp_MF(v^(a); theta) - A_model_MF(theta) ].
```

For the small-scale code, support both:

1. exact data probability tables `p_data(v)`;
2. sample averages over visible configurations.

Do not duplicate data logic if the repository already has a data abstraction.

---

## 4. Model-side mean-field state

Use a product state over all units:

```text
rho_mf = tensor_i rho_i.
```

Each single-qubit state should be represented by moments such as

```text
m_z[i] = <Z_i>_{rho_i}
m_x[i] = <X_i>_{rho_i}
```

for QBM variants, and just `m_z[i]` for the classical/RBM case.

For pairwise product states,

```text
<Z_i Z_j>_{rho_mf} = m_z[i] * m_z[j].
```

The model-side entropy is additive:

```text
S(rho_mf) = sum_i S(rho_i).
```

For a one-qubit density matrix represented by Bloch vector `(m_x, 0, m_z)`, define

```text
r = sqrt(m_x^2 + m_z^2)
lambda_plus  = (1 + r) / 2
lambda_minus = (1 - r) / 2
S(rho_i) = -lambda_plus log(lambda_plus) - lambda_minus log(lambda_minus)
```

with numerical clipping for `r` near `0` or `1`.

For the classical case, use

```text
p_plus = (1 + m_z) / 2
p_minus = (1 - m_z) / 2
S_i = -p_plus log p_plus - p_minus log p_minus.
```

---

## 5. Mean-field fixed-point equations

Implement robust fixed-point solvers for both:

1. **model-side mean field**: all units free;
2. **clamped/data-side mean field**: visible units fixed to the data vector `v`, latent units free.

For a transverse-field Ising-like Hamiltonian, the local effective field for unit `i` is schematically

```text
a_i = b_i + sum_j J_ij m_z[j]
```

up to whatever signs and parameter conventions are used in the existing code.

The single-site update in the `exp(H)/Z` convention is of the form

```text
R_i = sqrt(a_i^2 + Gamma_i^2)
m_z[i] = (a_i / R_i) tanh(R_i)
m_x[i] = (Gamma_i / R_i) tanh(R_i)
```

or with `beta` inserted if the code uses an explicit inverse temperature.

If the repository uses `exp(-beta H)/Z`, adjust the signs accordingly.

Important numerical details:

- handle `R_i` near zero using a stable small-`R` expansion or safe branch;
- use damping/mixing;
- allow multiple random or deterministic initializations;
- return convergence metadata;
- make the solver deterministic under a fixed seed;
- expose tolerances and max iterations.

Suggested API:

```python
def solve_model_mean_field(params, *, init=None, beta=None, tol=1e-10,
                           max_iter=10_000, damping=0.5, seed=None):
    """Solve unrestricted model-side mean field."""
    ...


def solve_clamped_mean_field(params, v, *, init=None, beta=None, tol=1e-10,
                             max_iter=10_000, damping=0.5, seed=None):
    """Solve latent mean field with visible configuration v clamped."""
    ...
```

The actual function signatures should follow the style of the existing codebase.

---

## 6. Mean-field gradients

After solving for the optimized mean-field states `eta_mf` and `rho_mf`, compute the update statistics by taking averages in those optimized states. Do not implement derivatives of the optimized mean-field moments with respect to the Hamiltonian parameters.

If

```text
H_theta = sum_r theta_r H_r,
```

then the likelihood-proxy gradient is

```text
d L_MF_proxy / d theta_r
  = <H_r>_{eta_mf} - <H_r>_{rho_mf}.
```

Equivalently, the relative-entropy-proxy gradient is

```text
d S_MF / d theta_r
  = <H_r>_{rho_mf} - <H_r>_{eta_mf}.
```

Implement gradients consistently with the existing optimization direction.

Examples in common signs:

```text
visible bias term:       <Z_i>_data_mf - <Z_i>_model_mf
latent bias term:        <Z_l>_data_mf - <Z_l>_model_mf
visible-latent coupling: <Z_i Z_l>_data_mf - <Z_i Z_l>_model_mf
latent-latent coupling:  <Z_l Z_l'>_data_mf - <Z_l Z_l'>_model_mf
transverse field:        <X_i>_data_mf - <X_i>_model_mf
```

For data-side visible transverse fields,

```text
<X_i>_data_mf = 0
```

for classical visible data.

For latent-only transverse QBM, visible transverse-field parameters should either not exist or remain fixed at zero.

---

## 7. Model-specific requirements

### 7.1 RBM / classical BM

Set all transverse fields to zero.

The clamped latent fixed point should reduce to the classical mean-field equation. If the model is a strict RBM with no latent-latent couplings, the hidden conditional factorizes exactly, so the clamped mean-field solution should be exact.

Checks:

- compare against exact RBM likelihood where available;
- compare against exact clamped hidden expectations where available;
- verify that QBM mean-field code with `Gamma=0` agrees with RBM/classical mean-field code.

### 7.2 Latent-only transverse QBM

Visible transverse fields are zero:

```text
Gamma_visible = 0.
```

Latent transverse fields may be nonzero.

The data-side clamped extension is natural here because the visible sector is classical/diagonal. Track:

- `S_MF`;
- `L_MF_proxy`;
- exact quantum likelihood when existing exact code can compute it;
- exact projective likelihood if already implemented;
- exact relative entropy if already implemented.

### 7.3 Full-transverse QBM

Visible and latent transverse fields may be nonzero.

For the data-side mean-field extension, classical visible data still imply

```text
<X_visible>_eta_mf = 0.
```

The model-side mean-field state can have nonzero visible transverse moments.

For this case, be precise in comments/names: this is a **QELBO/mean-field likelihood proxy**, not an exact projective likelihood. Still compare it against exact quantum likelihood/projective likelihood if the existing exact code supports those computations.

---

## 8. Importance sampling diagnostics

The deterministic mean-field formulas above define the proxy. Importance sampling should be implemented as an additional estimator/diagnostic layer, not as the definition of the proxy.

### 8.1 Product proposal from model-side mean field

From the model-side mean-field moments, define the `Z`-basis proposal

```text
q_model(s) = product_i (1 + s_i m_z[i]) / 2,
s_i in {-1,+1}
```

or adapt to the existing bit convention.

Use this proposal to sample spin configurations and estimate diagonal observables such as

```text
Z_i,
Z_i Z_j,
diagonal energy components.
```

For the product mean-field state itself, deterministic estimates are available:

```text
<Z_i> = m_z[i]
<Z_i Z_j> = m_z[i] m_z[j]
```

The sampling estimator should agree with these within Monte Carlo error.

### 8.2 Product proposal from clamped/data-side mean field

For each visible vector `v`, define

```text
q_clamp(h | v) = product_l (1 + h_l m_z[l | v]) / 2.
```

Use this to sample hidden configurations and estimate clamped diagonal observables.

Again, deterministic estimates are available and should be treated as reference:

```text
<Z_i Z_l>_{eta_mf | v} = v_i m_z[l | v]
<Z_l Z_l'>_{eta_mf | v} = m_z[l | v] m_z[l' | v]
```

### 8.3 Importance sampling against exact small-system distributions

For small systems, use exact density matrices to compute the exact `Z`-basis/Born diagonal distribution where available:

```text
p_exact_Z(s) = <s|rho_theta|s>.
```

Using the mean-field proposal `q_model(s)`, compute self-normalized importance weights

```text
w(s) = p_exact_Z(s) / q_model(s).
```

Then estimate diagonal observables by

```text
E_exact_Z[O]
  approx sum_k w(s_k) O(s_k) / sum_k w(s_k),
  s_k ~ q_model.
```

For a fixed visible vector `v`, define the exact conditional Born distribution over hidden configurations:

```text
p_exact_Z(h | v)
  = <v,h|rho_theta|v,h> / sum_h' <v,h'|rho_theta|v,h'>.
```

Using `q_clamp(h|v)`, compute

```text
w_v(h) = p_exact_Z(h|v) / q_clamp(h|v),
```

and estimate conditional diagonal observables similarly.

Track effective sample size:

```text
ESS = (sum_k w_k)^2 / sum_k w_k^2.
```

Add small epsilons/clipping to avoid division by zero when proposals assign extremely small probability. Log warnings if ESS is poor.

Do **not** estimate transverse observables from `Z`-basis importance samples. For transverse observables, use:

- exact density-matrix values in exact diagnostics;
- mean-field moments `m_x` in mean-field diagnostics.

---

## 9. Quantities to track per epoch

Create CSV/logging outputs consistent with existing logging style. Suggested names:

```text
mf_proxy.csv
mf_likelihood_proxy.csv
exact_quantum_likelihood.csv
exact_projective_likelihood.csv
exact_relative_entropy.csv
mf_gradient_norm.csv
mf_fixed_point_info.csv
importance_sampling_model.csv
importance_sampling_clamped.csv
```

If the existing code already has naming conventions like `mft_mf_proxy.csv` or `mft_q_rel.csv`, follow those conventions instead of introducing new inconsistent names.

At minimum track per epoch:

```text
epoch
model_type
S_MF
S_data = S(eta_visible)
L_MF_proxy = -S_MF - S_data
L_MF_dropconst = -S_MF  # optional, for optimization/debugging only
A_model_MF
average_A_clamp_MF
energy_model_MF
energy_data_MF
entropy_model_MF = S(rho_mf)
entropy_data_MF_full = S(eta_mf)
entropy_data_hidden_avg = sum_v p_data(v) S(tau_v)
exact_L_q, where available
exact_projective_L, where available
exact_relative_entropy, where available
exact_minus_L_MF_proxy, where exact_L_q is available
gradient_norm
fixed_point_iterations_model
fixed_point_converged_model
average_fixed_point_iterations_clamped
fraction_clamped_converged
```

When `exact_L_q` is available, compute

```text
exact_minus_L_MF_proxy = exact_L_q - L_MF_proxy
```

so that we can directly monitor how far the data-entropy-inclusive mean-field likelihood proxy is from the exact quantum likelihood.

For importance sampling diagnostics:

```text
epoch
observable
exact_value
mf_deterministic_value
is_estimate
is_standard_error
ess
num_samples
proposal_type
```

---

## 10. Sanity checks / tests

Implement tests for the following.

### 10.1 Zero-coupling test

When all couplings are zero, mean field should be exact for the model-side state.

Check:

```text
A_model_MF approx log Z_exact
model moments match exact moments
```

up to numerical tolerance.

### 10.2 Classical limit

Setting all transverse fields to zero should reduce QBM mean field to classical BM/RBM mean field.

Check:

```text
QBM_MF(Gamma=0) == classical_MF
```

for moments, proxy, and gradients.

### 10.3 Latent-only as a special case of full-transverse

Setting visible transverse fields to zero in the full-transverse QBM should reproduce latent-only transverse QBM results.

Check:

```text
full_transverse_MF(Gamma_visible=0) == latent_only_transverse_MF
```

### 10.4 Free-energy / log-partition sanity check

For small systems compare

```text
A_model_MF = <H>_rho_mf + S(rho_mf)
```

against exact

```text
log Z_exact.
```

In the `exp(H)/Z` convention,

```text
A_model_MF <= log Z_exact
```

because `log Z` is a supremum over all density operators and mean field restricts the family.

If the code uses `exp(-beta H)/Z`, adjust the inequality in terms of free energy consistently.

### 10.5 Finite-difference gradient check

For each model and representative parameter subset, compare analytic proxy gradients against central finite differences of `L_MF_proxy` or `S_MF`, depending on the chosen direction.

Use

```text
[f(theta + eps e_r) - f(theta - eps e_r)] / (2 eps)
```

where `f` is exactly the implemented scalar proxy.

Remember: for each perturbed parameter vector, re-solve the mean-field fixed point and recompute the optimized scalar proxy. The analytic/update statistic is still just the difference of averages evaluated in the optimized `eta_mf` and `rho_mf`.

### 10.6 Probability-table versus sample-data test

For small visible systems, create a probability table `p_data(v)`. Then sample a large empirical dataset from it.

Check that the probability-table and empirical-sample versions of the mean-field proxy agree within sampling error.

### 10.7 Importance-sampling diagnostics

For small systems, compare exact diagonal observable values against importance-sampling estimates using the mean-field proposal.

Check at least:

```text
<Z_i>
<Z_i Z_j>
diagonal energy component
```

for model-side and clamped/data-side distributions.

Also track ESS.

---

## 11. Suggested code organization

Adapt this to the existing repository structure. Do not force a new layout if the current code already has better organization.

Suggested modules:

```text
meanfield/
  fixed_point.py
  states.py
  proxy.py
  gradients.py
  importance_sampling.py
  diagnostics.py

tests/
  test_mf_zero_coupling.py
  test_mf_classical_limit.py
  test_mf_latent_only_vs_full.py
  test_mf_logZ_bound.py
  test_mf_finite_difference.py
  test_mf_probability_table_vs_samples.py
  test_mf_importance_sampling.py
```

Suggested core functions:

```python
def compute_model_mf_state(params, config):
    """Return optimized model-side mean-field state and diagnostics."""
    ...


def compute_clamped_mf_state(params, v, config):
    """Return optimized latent mean-field state for visible vector v."""
    ...


def compute_data_mf_extension_stats(params, dataset, config):
    """Average clamped/data-side moments, energies, and entropies over data."""
    ...


def compute_mf_proxy(params, dataset, config):
    """Return S_MF, L_MF_proxy, model/data energies, entropies, and moments."""
    ...


def compute_mf_gradients(params, dataset, config):
    """Return proxy gradients using data_mf minus model_mf moment differences."""
    ...


def run_importance_sampling_diagnostics(params, dataset, exact_backend, mf_state, config):
    """Use mean-field product proposals to estimate exact small-system diagonal observables."""
    ...
```

---

## 12. Training loop behavior

Add a small-scale mean-field training/evaluation driver for each of the three models.

Per epoch:

1. Solve model-side mean field.
2. For each visible configuration/probability-table entry or each sample/minibatch, solve clamped latent mean field.
3. Compute `S_MF` and `L_MF_proxy`.
4. Compute analytic mean-field proxy gradients.
5. Update parameters using the repository's existing optimizer/update convention.
6. Compute exact diagnostics where possible.
7. Run optional importance-sampling diagnostics at a configurable interval.
8. Save logs.

For small-scale code, exact sums over visible configurations are acceptable. Do not over-optimize yet. But keep the data interface close to what will be needed in the scalable version.

---

## 13. Exact diagnostics

Where the existing exact backend supports it, track:

```text
exact quantum likelihood:
L_q(theta) = Tr[eta_visible log Tr_latent rho_theta]

exact quantum relative entropy:
S(eta_visible || rho_visible(theta))

exact projective/Born likelihood:
L_PL(theta) = sum_v p_data(v) log Tr[P_v rho_visible(theta)]
```

Do not invent an exact quantity if the model/objective does not support it. Use `NaN` or omit the column with a clear log message.

For full-transverse QBM, exact quantum likelihood and projective likelihood are different objects. Keep them clearly separate.

---

## 14. Acceptance criteria

The task is complete when:

1. all three model variants can run small-scale mean-field training/evaluation;
2. `S_MF` and `L_MF_proxy` are tracked for all variants;
3. exact quantum likelihood is tracked wherever the existing exact backend supports it;
5. finite-difference checks pass for representative parameters;
6. zero-coupling and classical-limit tests pass;
7. latent-only transverse QBM agrees with full-transverse QBM when visible transverse fields are set to zero;
8. model-side mean-field log-partition proxy obeys the correct variational inequality against exact `logZ` for small systems;
9. importance-sampling diagnostics are implemented and reproduce exact diagonal observables within Monte Carlo error for small systems;
10. conventions are internally consistent with the existing codebase.

---

## 15. Notes for future scalable version

Do not implement the scalable version here, but avoid choices that would prevent it.

The scalable version will need:

- minibatch data averages;
- batched clamped mean-field solves;
- optional stochastic/importance-sampling estimates of expectation values;
- no full density matrices;
- no exact diagonalization.

For now, build the small-scale version cleanly and test it thoroughly.
