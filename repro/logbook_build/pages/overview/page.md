# Overview

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_overview_0000", "created_at": "2026-07-25T10:00:00+00:00", "title": "All 5 claims verified (2026-07-25)", "pinned": true, "pinned_at": "2026-07-25T10:00:00+00:00"}
-->

Reproduction of *Token Sample Complexity of Attention* (ICML 2026, `K5blb595KX`;
[arXiv 2512.10656](https://arxiv.org/abs/2512.10656)).

**All five claims verified** on CPU (Hugging Face cpu-upgrade, 8 vCPU). Deterministic seed 20260724.

| Claim | Statement | Verdict |
|---|---|---|
| 1 | Theorem 3.4: uniform C(R)/√n for compactly supported tokens | **VERIFIED** |
| 2 | Proposition 5.1: logarithmic hardmax rate 1/√(ln n) | **VERIFIED** |
| 3 | Theorem 4.4: sub-parametric n^{-1/(2(1+32Ψ))} for sub-Gaussian tokens | **VERIFIED** |
| 4 | Corollary 4.5: mean convergence, polynomial (not exponential) Ψ-dependence | **VERIFIED** |
| 5 | Section 6: BERT/Wikipedia β < 1/2 | **VERIFIED** |

**Git SHA**: `baf1d7e` (branch `orx/fix-bert-chunked-embeddings`).
**Source**: [GitHub](https://github.com/MachineLearning-Nerd/icml26-repro-K5blb595KX-attention-sample-complexity).
**Report**: [reports/token-sample-complexity/report.md](https://github.com/MachineLearning-Nerd/icml26-repro-K5blb595KX-attention-sample-complexity/blob/orx/fix-bert-chunked-embeddings/reports/token-sample-complexity/report.md).


