# Claim 2 — hardmax logarithmic rate

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_claim-2-hardmax-logarithmic-rate_0000", "created_at": "2026-07-25T10:00:00+00:00", "title": "Exact Proposition 5.1 hardmax asymptotics", "pinned": true, "pinned_at": "2026-07-25T10:00:00+00:00"}
-->

**VERIFIED.** Directly samples exact Gaussian hardmax extrema via inverse-CDF for
n up to **2²⁴** with **200,000 trials/n**.

| Metric | Measured | Theory |
|---|---|---|
| E\|f̄ₙ\| vs log(n) exponent | **-0.524** | -0.5 |
| E[f̄ₙ²] vs log(n) exponent | **-1.018** | -1.0 |
| E\|f̄ₙ\| constant ratio | **1.029** | 1.0 |
| E[f̄ₙ²] constant ratio | **1.036** | 1.0 |

**Negative controls**: compact-uniform hardmax gives polynomial n^{-0.501} (not
logarithmic). Finite-softmax distance to hardmax falls **27.7×** as β goes 1→200.

[Raw CSV](https://github.com/MachineLearning-Nerd/icml26-repro-K5blb595KX-attention-sample-complexity/blob/orx/fix-bert-chunked-embeddings/outputs/full/claim2_gaussian_hardmax_exact.csv).
Rerun in cumulative regression suite (run `3fdc6a96`, all pass).


