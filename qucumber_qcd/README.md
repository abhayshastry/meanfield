# QuCumber QCD Experiment Lane

This directory is reserved for QuCumber-based RBM/QBM comparison experiments.
It should stay separate from the existing `exact_qbm` and mean-field training
code.

## Boundaries

- QuCumber package patches live under `external/QuCumber`.
- QuCumber/QCD experiment scripts should live under `qucumber_qcd/scripts`.
- QuCumber/QCD outputs should use dedicated paths such as:
  - `results/qucumber_qcd/...`
  - `artifacts/qucumber_qcd/...`
- Do not change default output paths or optimizer defaults in the existing
  mean-field code for QuCumber experiments.
- QCD sweeps default to `epochs=1000` with checkpoints every `50` epochs.
- Latent-QBM gamma updates are intentionally damped with a smaller gamma
  learning-rate scale and light decay so long sweeps remain stable.

## Warm Starts

Future warm starts from a mean-field QBM should be implemented as adapter code
that reads an existing mean-field checkpoint and maps its parameters into the
QuCumber latent-transverse QBM convention. The mean-field checkpoint format
should not be changed unless explicitly requested.
