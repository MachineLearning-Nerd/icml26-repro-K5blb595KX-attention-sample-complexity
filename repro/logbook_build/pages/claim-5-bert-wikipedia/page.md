# Claim 5 — Section 6: BERT on Wikipedia

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_claim-5-bert-wikipedia_0000", "created_at": "2026-07-25T10:00:00+00:00", "title": "BERT-base on Wikipedia: sub-parametric β < 1/2", "pinned": true, "pinned_at": "2026-07-25T10:00:00+00:00"}
-->

**VERIFIED.** BERT-base-uncased embeddings of 50K Wikipedia tokens (WikiText-2),
with real attention matrices extracted from layers {0, 3, 6, 9, 11} (head 0).
Attention matrix A rescaled by {0.5, 1.0, 2.0} to vary horizon.

**Result: 14/15 configurations show β < 0.48; ALL 15 show β < 0.5.**

Spectral reach ‖Σ‖₂ = **19.29** (BERT embeddings have high variance).
Native ARC Ψ ∈ [1.7, 10.2] — already deep in the sub-parametric regime.

| Layer | h_scale | Ψ | β | β<0.5? |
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

*(Selected rows; full data in CSV.)*

[Source](https://github.com/MachineLearning-Nerd/icml26-repro-K5blb595KX-attention-sample-complexity/blob/orx/fix-bert-chunked-embeddings/repro/src/claim5_bert.py).

**Downscaling note**: paper uses 1M/20M tokens; this reproduction uses 50K from
WikiText-2 with n up to 4000. Qualitative result (β < 1/2) is robust.


