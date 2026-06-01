## TFIM reference-solvers policy

We use the 1D transverse-field Ising model with open boundary conditions,

\[
H_{\rm TFIM}
=
-J\sum_{i=1}^{N-1} Z_iZ_{i+1}
-
g\sum_{i=1}^{N} X_i .
\]

The reference solvers are used only for teacher-data generation, sanity checks, and evaluation. They are not part of the RBM/QBM training objective.

### Small systems: \(N \leq 10\)

For \(N \leq 10\), implement and compare all three reference methods:

1. sparse exact diagonalization;
2. Jordan--Wigner free-fermion solution;
3. DMRG.

Take \(N =6, 8, 10 \), \(J=1\), and \(g\in\{0.5,1.0,2.0\}\), verify:

- ED ground-state energy agrees with Jordan--Wigner;
- DMRG ground-state energy agrees with ED;
- the \(Z\)-basis probability distribution from ED is normalized;
- samples drawn from the ED distribution reproduce \(\langle Z_i\rangle\) and \(\langle Z_iZ_{i+1}\rangle\) within sampling error.

These checks establish the sign convention, boundary condition convention, and sample encoding.

### Larger systems: \(N>10\)

For \(N>10\), do not use exact diagonalization by default.

Use:

1. Jordan--Wigner (JW) for exact open-chain ground-state energy;
2. DMRG for ground-state energy, observables, and \(Z\)-basis sampling.

For larger systems, DMRG should provide:

- ground-state energy;
- \(\langle Z_i\rangle\);
- \(\langle X_i\rangle\);
- \(\langle Z_iZ_{i+r}\rangle\);
- projective \(Z\)-basis samples, if supported by the backend.

Jordan--Wigner should serve as an independent check on the DMRG ground-state energy.

Check JW and DMRG for (\N = 12, 16, 20\).
### Threshold

Set the default exact-diagonalization cutoff to

\[
N_{\rm ED}^{\max}=10.
\]

Make this configurable, but default to \(10\) to keep tests fast and reliable.

### Training/evaluation distinction

The RBM/QBM models must not be trained by minimizing the TFIM ground-state energy.

Training is done using likelihood or the mean-field likelihood proxy on projective measurement data. The TFIM energy is used only as:

- a sanity check;
- an evaluation observable;
- an optional stopping diagnostic.
