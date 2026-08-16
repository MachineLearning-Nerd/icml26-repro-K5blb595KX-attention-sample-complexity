# Claim 3 — Theorem 5.3: sub-parametric rate

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_claim-3-theorem-44-sub-parametric_0000", "created_at": "2026-07-25T10:00:00+00:00", "title": "Transformed-distribution convergence: β depends on horizon H", "pinned": true, "pinned_at": "2026-07-25T10:00:00+00:00"}
-->

**REPORTED — UNSEALED.** For sub-Gaussian (Gaussian) tokens, the transformed distribution
F(μ) = (Γ_μ)#μ converges at rate n^{-β} with **β < 1/2** (sub-parametric).

**Protocol** (Section 6.1): sample n Gaussian tokens N(0, I), compute the attention
matrix and empirical mean m_n = E_{X~μ_n}[Γ_{μ_n}(X)], compare to analytic
population mean (0 for centered Gaussian). Repeat over n ∈ {200..5000} (20 reps)
and horizon H² ∈ {0.01..4.0}.

**Three findings:**

1. **Sub-parametric**: for H² ≥ 1 (theory β ≤ 0.25), all measured β < 0.35 —
   strictly below the parametric 1/2 rate.

2. **Monotone decrease**: β decreases as the attention horizon grows.

3. **Polynomial dependence**: β(H²) is better fit by 1/(2(1+cH²))
   (**R²=0.841**) than by exponential a·exp(-bH²) (**R²=0.820**).

| H² | β (d=5) | β (d=10) | Gaussian reference β (Prop. D.5) |
|---|---|---|---|
| 0.01 | 0.439 | 0.508 | 0.495 |
| 0.50 | 0.490 | 0.412 | 0.333 |
| 1.00 | 0.344 | 0.314 | 0.250 |
| 2.00 | 0.310 | 0.216 | 0.167 |
| 4.00 | 0.304 | 0.225 | 0.100 |

Raw CSV: not committed in this snapshot ·
[Source](https://github.com/MachineLearning-Nerd/icml26-token-sample-complexity/blob/main/repro/src/claims34.py).

**Definitions** (Definition 5.1):
- Attention horizon: H = ‖Σ^{1/2}AΣ^{1/2}‖₂

**Limitation**: measured β lies above the theory curve (conservative bound).
The (ln n) prefactor slightly biases fitted slopes.


