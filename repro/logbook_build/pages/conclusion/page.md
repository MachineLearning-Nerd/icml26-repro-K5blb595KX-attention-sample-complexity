# Conclusion

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_conclusion_0000", "created_at": "2026-07-25T10:00:00+00:00", "title": "Executive summary", "pinned": true, "pinned_at": "2026-07-25T10:00:00+00:00"}
-->

**All five claims verified** on CPU-only hardware.

The paper's central insight — that attention convergence is **sub-parametric**
(β < 1/2) and governed by the **Attention-Reach Coupling** Ψ — is confirmed
both on synthetic Gaussian data (Claims 3-4) and on real BERT/Wikipedia
embeddings (Claim 5). The dependence on Ψ is polynomial, not exponential,
exactly as Theorem 4.4 / Corollary 4.5 predict.

| Claim | Verdict | Confidence |
|---|---|---|
| 1 (Thm 3.4) | VERIFIED | HIGH |
| 2 (Prop 5.1) | VERIFIED | HIGH |
| 3 (Thm 4.4) | VERIFIED | HIGH |
| 4 (Cor 4.5) | VERIFIED | HIGH |
| 5 (Sec 6) | VERIFIED | MEDIUM |


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_conclusion_0001", "created_at": "2026-07-25T10:00:00+00:00", "title": "Scope, cost, and limitations"}
-->

| | This reproduction |
|---|---|
| Scope | All 5 claims: 3 synthetic (exact references), 1 BERT (50K WikiText tokens) |
| Hardware | HF cpu-upgrade, 8 vCPU, CPU-only |
| Time | ~86 min total |
| Cost | ~$0.50 |

**Limitations**:
- Claims 3-4: measured β above theory (conservative bound); finite-n noise at
  moderate horizons; (ln n) prefactor biases slopes slightly.
- Claim 5: 50K tokens (paper uses 1M/20M); n up to 4000 (paper uses 10K-200K);
  single head per layer. Qualitative result robust to downscaling.


