# Audit status — Token Sample Complexity of Attention

Paper: *Token Sample Complexity of Attention* · arXiv
[2512.10656](https://arxiv.org/abs/2512.10656) · OpenReview
[`K5blb595KX`](https://openreview.net/forum?id=K5blb595KX)

## Current evidence state

The cleaned default branch contains a complete paper/claim/branch inventory
and persisted C1/C2 evidence. It does not pretend that a report or a figure is
the same thing as a committed raw result.

- **C1 — VERIFIED, persisted:** analytic hypercube/hypersphere references,
  six slopes, and a machine-readable summary are committed.
- **C2 — VERIFIED, persisted:** exact Gaussian hardmax simulation, asymptotic
  constants, and compact-uniform/finite-softmax controls are committed.
- **C3 — REPORTED, unsealed:** the historical synthetic sweep and figures are
  present, but its generated JSON/CSV result files are not committed.
- **C4 — REPORTED, unsealed:** the historical polynomial-versus-exponential
  fit is documented, but its raw fit output is not committed and the fit is an
  empirical comparison rather than a theorem check.
- **C5 — BLOCKED:** the historical BERT run is downscaled relative to the paper,
  its raw output is absent, and the horizon calculation has since been aligned
  with the paper's covariance geometry. Rerun it before making a binary claim.

## Corrected implementation boundary

The paper's Definition 5.1 uses

```text
H = ||Σ^(1/2) A Σ^(1/2)||₂.
```

The current C3/C5 runners now use a Cholesky factor in the equivalent form
`||Lᵀ A L||₂`. The previously reported BERT horizon values were produced before
that correction and are not treated as current evidence. C3/C4 use `Σ=I`, so
the correction does not change their synthetic horizon values.

## Historical campaign record

The original challenge logbook described all five claims as verified after a
CPU run on 2026-07-25. That statement is retained as provenance, not as the
current audit verdict: C3–C5 raw result files were not included in the Git
history, and C5 does not match the paper's full real-data scale.

## Reproduction environment

- Python 3.12 with `uv.lock`
- Hugging Face `cpu-upgrade`, 8 vCPU and 16 GB RAM, for the historical run
- deterministic seeds recorded by the runner (`20260724` for C3–C5)
- no GPU required by the committed scripts

The expensive jobs were not rerun during documentation and normalization work.
Run `python verify_final.py` for the lightweight local gate.
