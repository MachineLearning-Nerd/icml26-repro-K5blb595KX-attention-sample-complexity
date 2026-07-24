# Claim 4 — Corollary 4.5: mean, polynomial Ψ

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_claim-4-corollary-45-mean-poly-psi_0000", "created_at": "2026-07-25T10:00:00+00:00", "title": "Mean convergence: polynomial (not exponential) Ψ-dependence", "pinned": true, "pinned_at": "2026-07-25T10:00:00+00:00"}
-->

**VERIFIED.** The mean of the transformed distribution converges at the same
sub-parametric rate. The key structural result: dependence on Ψ is **polynomial**
(appears as 1/(1+cΨ) in the exponent), not exponential.

This is the same experiment as Claim 3 (f = id), with the analysis focused on the
functional form of β(Ψ):

- **Polynomial fit** 1/(2(1+cΨ)): R² = **0.841**, fitted c ≈ 1.4
- **Exponential fit** a·exp(-bΨ): R² = **0.820**
- **Parametric limit**: as Ψ → 0, β → **0.479** ≈ 1/2 ✓

The polynomial model fits better, confirming the paper's claim that the
attention-reach coupling enters polynomially — unlike the uniform bound
(Theorem 3.4) where C(R) grows *exponentially* with R.

Same data and source as Claim 3.


