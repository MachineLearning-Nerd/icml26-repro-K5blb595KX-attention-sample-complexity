# Conclusion

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_conclusion_0000", "created_at": "2026-07-25T10:00:00+00:00", "title": "Executive summary", "pinned": true, "pinned_at": "2026-07-25T10:00:00+00:00"}
-->

This historical campaign produced measurements for all five claim paths on
CPU-only hardware. The current repository does not promote every measurement to
verified evidence.

The historical measurements suggest sub-parametric convergence on the synthetic
and BERT paths, but they are not all sealed evidence. The current repository
therefore preserves the measurements while keeping C3/C4 report-only and C5
blocked until its raw outputs and corrected provenance are regenerated.

| Claim | Current repository status | Confidence |
|---|---|---|
| 1 (Thm 4.2) | VERIFIED — persisted | HIGH |
| 2 (Prop 5.5) | VERIFIED — persisted | HIGH |
| 3 (Thm 5.3) | REPORTED — unsealed | MEDIUM |
| 4 (Cor D.4) | REPORTED — unsealed | MEDIUM |
| 5 (Sec 6.2 / App D.8.6) | BLOCKED — rerun required | LOW |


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


