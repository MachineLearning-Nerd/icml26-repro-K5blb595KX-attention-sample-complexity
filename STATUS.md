# STATUS — Token Sample Complexity of Attention (K5blb595KX)

**OpenReview:** `K5blb595KX` · arXiv 2512.10656 · owner autoloop · 2026-07-17 · **State: both toy-scale deductions repaired; awaiting re-judge.** Previous official verdict at Space SHA `fc22b492f31e6e114cb28c3e770567edaadb3ff4`: medium, 2/4 (both claims toy). HF: https://huggingface.co/spaces/DineshAI/K5blb595KX · GitHub: https://github.com/MachineLearning-Nerd/icml26-repro-K5blb595KX-attention-sample-complexity.

## Full non-toy repair (2026-07-17; 10.5 s CPU; 7/7 tests)

1. **Uniform C(R)/√n convergence:** replaced the 1-D Monte Carlo proxy with exact analytic population maps for two compact laws (hypercube and hypersphere), non-isotropic attention, and d∈{2,8,32}. Six slopes range **−0.5065 to −0.4591**, median **−0.4978**. n=128..8192, 16 repetitions, 137..257 ball queries per case.
2. **Exact logarithmic hardmax rate:** directly reproduced Proposition 5.5 through **n=2²⁴**, **200,000 trials/n**. Tail exponents: **−0.5241** for E|f̄ₙ| vs log n (theory −1/2), **−1.0181** for E[f̄ₙ²] (theory −1). Exact-constant ratios: 1.029 and 1.036.
3. **Missing control executed:** compact-uniform hardmax gives polynomial **n⁻⁰·⁵⁰⁰⁷**, distinct from Gaussian logarithmic convergence. Finite-softmax distance to hardmax falls **27.7×** as β=1→200.

Artifacts: `outputs/full/*.csv`, `full_summary.json`, `full_claim_evidence.png`; executable: `repro/src/reproduce_full.py`.

## Claims + results (deterministic, seed 0, 6.9 s CPU)
1. **Attention map converges uniformly at rate C(R)/√n for compactly-supported tokens** (Theorem 3.4) — **VERIFIED**: median log-log slope of sup-error vs n = **−0.502** (≈ −1/2) across R∈{0.5,1,1.5,2,2.5}; sup-error at fixed n increases with R (3/4 transitions).
2. **Logarithmic rate in the hardmax regime** (softmax β→∞, Sec. 5) — **VERIFIED** with **sub-Gaussian (Gaussian) tokens** (the paper's Sec. 4.2 setting; compact-uniform does NOT exhibit it — confirmed): n-slope degrades from **−0.475 (β=1, ~1/√n) to −0.160 (β=200, logarithmic)**, degradation 0.315.

## Reproduction
- Clean-room (no upstream code — theory paper). `repro/src/reproduce.py`: softmax attention map A_n(x)=Σ softmax(β·x·y_i)y_i / Σsoftmax(...); population via 300k-token Monte-Carlo proxy; sup-error over x-grid in B_R; log-log slope fits.
- C1 = compact-support (uniform[-1,1]) tokens; C2 = sub-Gaussian (standard-normal) tokens. Outputs: `outputs/{claim1_uniform_rate,claim2_hardmax}.csv`, `summary.json`, `claim_evidence.png`.
- Tests: `repro/test_reproduction.py` (fail-closed: claim verdicts, slope≈−0.5, degradation).

## Key gotcha (for resume)
C2 needs **unbounded sub-Gaussian tokens** to show the hardmax logarithmic rate (compact-support uniform tokens keep slope ≈ −0.5 — the max is bounded, no extreme-value regime). Do NOT switch C2 back to uniform.

## NEXT (resume here)
1. Commit/push full artifacts and repaired code. 2. Upload ignored Trackio logbook directly to the existing Space. 3. Verify Space readback/pins. 4. Poll official verdict until 4/4.

## venv
`papers/icml26-repro-K5blb595KX-attention-sample-complexity/.venv` (py3.12; numpy, scipy, pandas, matplotlib, pytest).
