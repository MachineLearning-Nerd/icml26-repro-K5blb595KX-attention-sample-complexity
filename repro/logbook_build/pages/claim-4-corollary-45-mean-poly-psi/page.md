# Claim 4 — Corollary D.4: mean, polynomial horizon

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_claim-4-corollary-45-mean-poly-psi_0000", "created_at": "2026-07-25T10:00:00+00:00", "title": "Mean convergence: polynomial (not exponential) horizon dependence", "pinned": true, "pinned_at": "2026-07-25T10:00:00+00:00"}
-->

**REPORTED — UNSEALED.** The mean of the transformed distribution converges at the same
sub-parametric rate. The historical fit tests whether dependence on H² is
**polynomial** (appears as 1/(1+cH²) in the exponent), not exponential.

This is the same experiment as Claim 3 (f = id), with the analysis focused on the
functional form of β(H²):

- **Polynomial fit** 1/(2(1+cH²)): R² = **0.841**, fitted c ≈ 1.4
- **Exponential fit** a·exp(-bH²): R² = **0.820**
- **Parametric limit**: as H² → 0, β → **0.479** ≈ 1/2 ✓

The polynomial model fits better in this historical, report-only comparison.
The paper's current theorem uses polynomial horizon dependence, unlike the uniform bound
(Theorem 4.2) where C(R) grows *exponentially* with R.

Same data and source as Claim 3.


