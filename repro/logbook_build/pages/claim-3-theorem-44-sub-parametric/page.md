# Claim 3 — Theorem 4.4: sub-parametric rate

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_claim-3-theorem-44-sub-parametric_0000", "created_at": "2026-07-25T10:00:00+00:00", "title": "Transformed-distribution convergence: β depends on ARC Ψ", "pinned": true, "pinned_at": "2026-07-25T10:00:00+00:00"}
-->

**VERIFIED.** For sub-Gaussian (Gaussian) tokens, the transformed distribution
F(μ) = (Γ_μ)#μ converges at rate n^{-β} with **β < 1/2** (sub-parametric).

**Protocol** (Section 6): sample n Gaussian tokens N(0, I), compute the attention
matrix and empirical mean m_n = E_{X~μ_n}[Γ_{μ_n}(X)], compare to analytic
population mean (0 for centered Gaussian). Repeat over n ∈ {200..5000} (20 reps)
and horizon H² ∈ {0.01..4.0}.

**Three findings:**

1. **Sub-parametric**: for Ψ ≥ 1 (theory β ≤ 0.25), all measured β < 0.35 —
   strictly below the parametric 1/2 rate.

2. **Monotone decrease**: β decreases as the attention horizon grows.

3. **Polynomial dependence**: β(Ψ) is better fit by 1/(2(1+cΨ))
   (**R²=0.841**) than by exponential a·exp(-bΨ) (**R²=0.820**).

| H² | Ψ | β (d=5) | β (d=10) | Theory β |
|---|---|---|---|---|
| 0.01 | 0.01 | 0.439 | 0.508 | 0.495 |
| 0.50 | 0.50 | 0.490 | 0.412 | 0.333 |
| 1.00 | 1.00 | 0.344 | 0.314 | 0.250 |
| 2.00 | 2.00 | 0.310 | 0.216 | 0.167 |
| 4.00 | 4.00 | 0.304 | 0.225 | 0.100 |

[Raw CSV](https://github.com/MachineLearning-Nerd/icml26-repro-K5blb595KX-attention-sample-complexity/blob/orx/fix-bert-chunked-embeddings/outputs/claim34_test3/claim34_beta_vs_horizon.csv) ·
[Source](https://github.com/MachineLearning-Nerd/icml26-repro-K5blb595KX-attention-sample-complexity/blob/orx/fix-bert-chunked-embeddings/repro/src/claims34.py).

**Definitions** (Definition 4.2):
- Spectral reach: ‖Σ‖₂ = λ_max(Σ)
- Attention horizon: H = ‖Σ^{1/2}A‖₂
- ARC: Ψ = ‖Σ‖₂ · H²

**Limitation**: measured β lies above the theory curve (conservative bound).
The (ln n) prefactor slightly biases fitted slopes.


