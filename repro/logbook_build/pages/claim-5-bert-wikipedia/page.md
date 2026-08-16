# Claim 5 — real-token BERT check

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_claim-5-bert-wikipedia_0000", "created_at": "2026-07-25T10:00:00+00:00", "title": "Historical BERT check: rerun required", "pinned": true, "pinned_at": "2026-07-25T10:00:00+00:00"}
-->

**BLOCKED — RERUN REQUIRED.** The historical run used BERT-base-uncased embeddings of 50K Wikipedia tokens (WikiText-2),
with real attention matrices extracted from layers {0, 3, 6, 9, 11} (head 0).
Attention matrix A rescaled by {0.5, 1.0, 2.0} to vary horizon.

**Result: 14/15 configurations show β < 0.48; ALL 15 show β < 0.5.**

The historical report listed spectral reach ‖Σ‖₂ = **19.29** and legacy horizon
values in the sub-parametric regime. Those values were produced before the
paper-correct covariance-geometry calculation and are not current evidence.

| Layer | h_scale | legacy Ψ | β | β<0.5? |
|---|---|---|---|---|
| 0 | 0.5 | 0.88 | 0.471 | ✓ |
| 0 | 1.0 | 3.51 | 0.433 | ✓ |
| 0 | 2.0 | 14.0 | 0.432 | ✓ |
| 3 | 0.5 | 2.55 | 0.479 | ✓ |
| 3 | 1.0 | 10.2 | 0.475 | ✓ |
| 3 | 2.0 | 40.7 | 0.374 | ✓ |
| 6 | 1.0 | 1.92 | 0.435 | ✓ |
| 9 | 2.0 | 9.01 | 0.483 | ✓ |
| 11 | 2.0 | 6.81 | 0.461 | ✓ |

*(Selected legacy rows; the full raw CSV is not committed.)*

[Source](https://github.com/MachineLearning-Nerd/icml26-token-sample-complexity/blob/main/repro/src/claim5_bert.py).

**Downscaling note**: the paper's primary real-data protocol is larger and
BigBird-based; this reproduction uses 50K from WikiText-2 with n up to 4000.
Raw output is absent and the horizon calculation was corrected after the run.


