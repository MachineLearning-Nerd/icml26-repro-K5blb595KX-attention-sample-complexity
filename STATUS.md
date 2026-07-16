# STATUS — Token Sample Complexity of Attention (K5blb595KX)

**OpenReview:** `K5blb595KX` · arXiv 2512.10656 · owner autoloop · 2026-07-17 · **State: both claims VERIFIED; ready for logbook+publish.**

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
1. `pytest repro/test_reproduction.py` (gate). 2. `build_logbook.py` → Trackio pages (C1/C2/Methods/Conclusion) + `logbook run` capture. 3. Publish gate (secret-scan) → `trackio logbook publish DineshAI/K5blb595KX`. 4. GitHub `MachineLearning-Nerd/icml26-repro-K5blb595KX-attention-sample-complexity`. 5. Update COORDINATION row → published.

## venv
`papers/icml26-repro-K5blb595KX-attention-sample-complexity/.venv` (py3.12; numpy, scipy, pandas, matplotlib, pytest).
