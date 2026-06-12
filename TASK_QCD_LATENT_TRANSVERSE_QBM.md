# Implementation Brief: QCD for Latent-Transverse QBM in QuCumber

## Goal

Add a clean implementation of **Quantum Contrastive Divergence (QCD)** for a **latent-transverse Quantum Boltzmann Machine (QBM)** inside the existing QuCumber package.

The first benchmark should compare:

1. **RBM + ordinary CD**
2. **Latent-transverse QBM + QCD**

The benchmark target is **Relative Observable Error (ROE)** on TFIM-style observables:

- TFIM energy,
- transverse magnetization \(m_x\),
- \(ZZ\) correlation \(C_{zz}(r)\).

This is not primarily a sample-quality or image-generation benchmark. The main question is:

> Under the same training budget, does QBM-QCD learn the teacher TFIM observables faster or more accurately than RBM-CD?

---

## Core implementation rules

Use:

```text
CD/QCD chain length k = 10
Gamma_init = 0.01 for the main QBM-QCD run
checkpoint_interval = 50 epochs
```

Do **not** sweep \(\Gamma\) unless explicitly requested.

Use \(\Gamma=0\) only for a deterministic reduction test showing that QCD reduces to RBM-CD.

Use \(v\) for visible configurations. Do **not** use \(x\) for visible data vectors, because \(x\) is reserved for the Pauli direction \(\sigma^x\).

---

## 1. Package integration

Do not rewrite or break the existing QuCumber RBM implementation.

Add a new module path, for example:

```text
qucumber/qbm/
    __init__.py
    latent_transverse_qbm.py
    qcd_trainer.py
    visible_marginal.py
    observables.py
    observable_checkpoint.py
    roe.py
```

Expose:

```python
from qucumber.qbm import LatentTransverseQBM, QCDTrainer
```

If needed, add a thin adapter around the existing QuCumber RBM so that both RBM and QBM expose a common observable-estimation interface:

```python
log_unnormalized_visible_prob(v)
sample_visible(...)
estimate_observables(...)
```

---

## 2. Model notation

Use spin variables internally:

\[
v_i\in\{-1,+1\}.
\]

The visible layer is classical. The hidden layer is quantum and has transverse fields.

Conditioned on visible configuration \(v\), hidden qubit \(j\) has the \(2\times2\) Hamiltonian

\[
H_j(v)=B_j(v)\sigma^z+\Gamma_j\sigma^x,
\]

where

\[
B_j(v)=b_j+\sum_i W_{ij}v_i,
\qquad
D_j(v)=\sqrt{B_j(v)^2+\Gamma_j^2}.
\]

The hidden conditional density matrix is

\[
\rho_{j|v}
=
\frac{\exp(H_j(v))}
{\operatorname{Tr}\exp(H_j(v))}.
\]

Implement closed-form moments:

\[
\langle\sigma_j^z\rangle_v
=
\frac{B_j(v)}{D_j(v)}\tanh D_j(v),
\]

\[
\langle\sigma_j^x\rangle_v
=
\frac{\Gamma_j}{D_j(v)}\tanh D_j(v).
\]

Handle \(D_j\to0\) safely:

\[
\frac{\tanh D_j}{D_j}\to 1.
\]

Also implement a debug/test path using explicit \(2\times2\) matrices and verify that it agrees with the closed-form moments.

---

## 3. What QCD samples

QCD builds a Markov chain over visible \(z\)-basis configurations:

\[
v^{(t)}
\rightarrow
\rho_{h|v^{(t)}}
\rightarrow
h_z^{(t)}
\rightarrow
v^{(t+1)}.
\]

Given \(v^{(t)}\), compute the hidden conditional density matrices or their closed-form moments.

Then sample hidden \(z\)-basis spins:

\[
\Pr(h_j=+1|v^{(t)})
=
\frac{1+\langle\sigma_j^z\rangle_{v^{(t)}}}{2}.
\]

Then sample the next visible state:

\[
\Pr(v_i^{(t+1)}=+1|h_z)
=
\sigma\left(
2\left[
a_i+\sum_j W_{ij}h_j
\right]
\right),
\]

where

\[
\sigma(u)=\frac{1}{1+e^{-u}}.
\]

Important:

- The Markov chain advances using hidden \(z\)-basis samples.
- Do **not** use \(x\)-basis hidden samples to update visible units.
- \(\langle\sigma^z\rangle_v\) is used for hidden \(z\)-sampling and longitudinal statistics.
- \(\langle\sigma^x\rangle_v\) is used only for the \(\Gamma\)-update.
- Prefer analytic conditional moments over noisy \(x\)-basis measurement samples.

---

## 4. QCD update

For a visible state \(v\), define sufficient statistics:

\[
S_W(v)_{ij}=v_i\langle\sigma_j^z\rangle_v,
\]

\[
S_a(v)_i=v_i,
\]

\[
S_b(v)_j=\langle\sigma_j^z\rangle_v,
\]

\[
S_\Gamma(v)_j=\langle\sigma_j^x\rangle_v.
\]

The QCD update is

\[
\Delta\theta
=
\eta
\left[
\langle S_\theta\rangle_{\rm pos}
-
\langle S_\theta\rangle_{\rm neg}
\right].
\]

Use QCD-\(10\):

```text
k = 10
```

Positive phase:

```text
clamp data visible states
compute hidden conditional moments
compute positive statistics
```

Negative phase:

```text
start chains from minibatch
run QCD-10
compute hidden conditional moments at final negative visible states
compute negative statistics
```

Updates:

\[
\Delta W_{ij}
=
\eta
\left[
\langle v_i\langle\sigma_j^z\rangle_v\rangle_{\rm pos}
-
\langle v_i\langle\sigma_j^z\rangle_v\rangle_{\rm neg}
\right],
\]

\[
\Delta a_i
=
\eta
\left[
\langle v_i\rangle_{\rm pos}
-
\langle v_i\rangle_{\rm neg}
\right],
\]

\[
\Delta b_j
=
\eta
\left[
\langle\langle\sigma_j^z\rangle_v\rangle_{\rm pos}
-
\langle\langle\sigma_j^z\rangle_v\rangle_{\rm neg}
\right],
\]

\[
\Delta \Gamma_j
=
\eta
\left[
\langle\langle\sigma_j^x\rangle_v\rangle_{\rm pos}
-
\langle\langle\sigma_j^x\rangle_v\rangle_{\rm neg}
\right].
\]

The \(\Gamma\)-update must use \(\langle\sigma^x\rangle\), not sampled \(z\)-values.

---

## 5. Main QBM run: Gamma initialization

For the main latent-transverse QBM benchmark, initialize

\[
\Gamma_j=0.01
\]

for all hidden units.

Log this initialization.

Do not sweep \(\Gamma\) unless explicitly requested.

---

## 6. Precise Gamma-zero reduction test

Do **not** use \(\Gamma=0\) as the main QBM run.

Use \(\Gamma=0\) only for a deterministic implementation test.

With analytic conditional moments and \(\Gamma=0\),

\[
\langle\sigma_j^x\rangle_v=0
\]

for every visible configuration \(v\). Therefore the \(\Gamma\)-gradient must be exactly zero.

The reduction test must check:

1. QCD hidden \(z\)-sampling probabilities match RBM hidden conditional probabilities.
2. Given the same random numbers, QCD-\(10\) and RBM-CD-\(10\) produce the same negative visible samples.
3. The \(W\), visible-bias, and hidden-bias updates match up to sign/encoding conventions.
4. The \(\Gamma\)-gradient is exactly zero.
5. \(\Gamma\) remains zero after the update.

Do not use noisy \(x\)-basis measurement samples in this test.

The purpose of this test is to ensure that QCD really reduces to ordinary CD when the transverse field is absent.

---

## 7. Visible marginal

After training, expose the learned visible marginal.

For the latent-transverse QBM,

\[
\widetilde p_\theta(v)
=
\exp(a^\top v)
\prod_j 2\cosh D_j(v).
\]

Equivalently,

\[
\log\widetilde p_\theta(v)
=
a^\top v
+
\sum_j \log(2\cosh D_j(v)).
\]

Implement:

```python
log_unnormalized_visible_prob(v)
visible_prob_ratio(v_new, v_old)
sqrt_visible_prob_ratio(v_new, v_old)
```

where

\[
\sqrt{
\frac{p_\theta(v_{\rm new})}{p_\theta(v_{\rm old})}
}
=
\exp\left[
\frac12
\left(
\log\widetilde p_\theta(v_{\rm new})
-
\log\widetilde p_\theta(v_{\rm old})
\right)
\right].
\]

Use log-space operations for numerical stability.

For the RBM baseline, expose the analogous visible marginal through an adapter if QuCumber does not already provide it in the required form.

---

## 8. Observable estimators from positive wavefunction

Assume the Teacher TFIM ground state is positive in the computational basis. Then interpret the learned visible marginal as a positive wavefunction model:

\[
\psi_\theta(v)=\sqrt{p_\theta(v)}.
\]

This allows off-diagonal observables to be estimated using local estimators.

### 8.1 \(ZZ\) correlation

For

\[
C_{zz}(r)
=
\frac{1}{n}\sum_i
\langle\sigma_i^z\sigma_{i+r}^z\rangle,
\]

the local estimator is

\[
C_{zz}^{\rm loc}(r;v)
=
\frac{1}{n}\sum_i v_i v_{i+r}.
\]

Implement:

```python
zz_correlation_local(v, r=1, periodic=True)
```

### 8.2 Transverse magnetization

Let \(F_i v\) be \(v\) with spin \(i\) flipped.

For a positive wavefunction,

\[
\langle\sigma_i^x\rangle
=
\mathbb E_{v\sim p_\theta}
\left[
\sqrt{
\frac{p_\theta(F_i v)}{p_\theta(v)}
}
\right].
\]

Using the unnormalized visible marginal,

\[
m_x^{\rm loc}(v)
=
\frac{1}{n}
\sum_i
\exp\left[
\frac12
\left(
\log\widetilde p_\theta(F_i v)
-
\log\widetilde p_\theta(v)
\right)
\right].
\]

Implement:

```python
flip_spin(v, i)
x_magnetization_local(model, v)
```

### 8.3 TFIM energy

For

\[
H_{\rm TFIM}
=
-J\sum_i\sigma_i^z\sigma_{i+1}^z
-
g\sum_i\sigma_i^x,
\]

use the local energy estimator

\[
E_{\rm loc}(v)
=
-J\sum_i v_i v_{i+1}
-
g\sum_i
\exp\left[
\frac12
\left(
\log\widetilde p_\theta(F_i v)
-
\log\widetilde p_\theta(v)
\right)
\right].
\]

Implement:

```python
tfim_local_energy(model, v, J=1.0, g=1.0, periodic=True)
```

Important:

- \(ZZ\) correlations are diagonal and require only visible configurations.
- \(m_x\) and the transverse-energy term require the positive-wavefunction assumption.
- Do not claim arbitrary off-diagonal observables can be computed from only the diagonal visible marginal of a general density matrix.

---

## 9. Expectation estimation

Estimate observables by averaging local estimators over samples from the learned visible marginal:

\[
\langle O\rangle_\theta
\approx
\frac{1}{M}
\sum_s O_{\rm loc}(v^{(s)}).
\]

For small systems, exact enumeration may be used:

\[
\langle O\rangle_\theta
=
\frac{
\sum_v \widetilde p_\theta(v)O_{\rm loc}(v)
}{
\sum_v \widetilde p_\theta(v)
}.
\]

For larger systems, support one or more of:

1. model-generated samples,
2. visible-marginal Metropolis sampling,
3. importance sampling using \(\log\widetilde p_\theta(v)\).

The same observable-estimation protocol must be used for RBM-CD and QBM-QCD in the benchmark.

---

## 10. Relative Observable Error

Implement

\[
{\rm ROE}(O)
=
\frac{
|\langle O\rangle_{\rm model}-\langle O\rangle_{\rm teacher}|
}{
|\langle O\rangle_{\rm teacher}|+\epsilon
}.
\]

Also report absolute error.

Report ROE for:

- TFIM energy,
- transverse magnetization \(m_x\),
- \(ZZ\) correlation \(C_{zz}(r)\).

---

## 11. Observable checkpoint callback

Add a callback/checkpoint system to compare training dynamics.

Implement:

```python
ObservableCheckpoint
```

or an equivalent callback.

It must work for both RBM-CD and QBM-QCD.

Default behavior:

```text
checkpoint_interval = 50
```

Run checkpoints at:

```text
epoch 0 before training, if supported
every 50 epochs by default
the final epoch, even if it is not a multiple of 50
```

At each checkpoint, compute and save:

```text
epoch
training loss or available proxy
energy estimate
transverse magnetization estimate
ZZ correlation estimates
ROE for each observable, if teacher values are provided
absolute error for each observable
current parameter norms
Gamma mean/min/max for QBM
wall-clock time elapsed
```

The callback should support:

```python
checkpoint_interval=50
observable_estimator=...
teacher_observables=...
num_observable_samples=...
estimation_seed=...
output_path=...
```

Important RNG rule:

The observable checkpoint must not alter the training trajectory.

If observable estimation uses sampling, use a separate RNG seed or RNG stream so that checkpointing does not change the CD/QCD training randomness.

Save results to a structured file, for example:

```text
checkpoints_observables.csv
checkpoints_observables.jsonl
```

The checkpoint curves should answer:

```text
Which model reaches low energy ROE faster?
Which model reaches low mx ROE faster?
Which model reaches low Czz ROE faster?
Does QBM-QCD improve earlier or only after many epochs?
```

---

## 12. Fair RBM-CD vs QBM-QCD benchmark

Add a benchmark script, for example:

```text
examples/qbm/tfim_rbm_cd_vs_qbm_qcd_roe.py
```

It should:

1. load the same TFIM sample dataset for both models,
2. train RBM with CD-\(10\),
3. train latent-transverse QBM with QCD-\(10\),
4. use \(\Gamma_{\rm init}=0.01\) for QBM,
5. use the same observable checkpoint protocol for both,
6. save comparable training curves for ROE versus epoch and ROE versus wall-clock time.

Both models must share:

```text
same dataset
same train split
same number of visible units
same number of hidden units
same number of epochs
same batch size
same learning rate
same optimizer where applicable
same minibatch order or seed-controlled dataloader
same checkpoint epochs
same observable-estimation protocol
```

Do not tune batch size separately for the two models.

Do not tune learning rate separately for the two models in the first suite unless explicitly requested.

The benchmark should answer:

```text
Does QBM-QCD beat RBM-CD on energy, mx, and Czz ROE under the same training budget?
Which training dynamic is faster?
```

---

## 13. Required tests

Implement tests for:

1. closed-form hidden moments vs explicit \(2\times2\) matrix moments,
2. valid hidden \(z\)-basis sampling probabilities,
3. QCD-\(10\) produces a valid visible Markov chain,
4. precise \(\Gamma=0\) reduction to RBM-CD,
5. visible marginal matches explicit hidden summation for small systems,
6. \(ZZ\), \(m_x\), and TFIM local energy estimators,
7. observable checkpoint does not alter the training RNG trajectory,
8. RBM-CD and QBM-QCD benchmark configs share all common hyperparameters.

---

## 14. Acceptance criteria

The patch is complete when:

1. QCD training runs end-to-end for latent-transverse QBM.
2. Existing QuCumber RBM behavior is not broken.
3. RBM-CD and QBM-QCD can be run under matched settings.
4. \(k=10\) is used for both CD and QCD in the first benchmark.
5. QBM uses \(\Gamma_{\rm init}=0.01\) in the main run.
6. The learned visible marginal is exposed.
7. Energy, \(m_x\), and \(C_{zz}\) are evaluated through positive-wavefunction local estimators.
8. Observable checkpoints report estimates and ROE during training.
9. The benchmark can compare ROE versus epoch and ROE versus wall-clock time.
