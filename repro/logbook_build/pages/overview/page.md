# Overview

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_overview_0000", "created_at": "2026-07-25T10:00:00+00:00", "title": "Historical campaign status (2026-07-25)", "pinned": true, "pinned_at": "2026-07-25T10:00:00+00:00"}
-->

Reproduction of *Token Sample Complexity of Attention* (ICML 2026, `K5blb595KX`;
[arXiv 2512.10656](https://arxiv.org/abs/2512.10656)).

The historical run covered all five claim paths on CPU (Hugging Face cpu-upgrade,
8 vCPU) with deterministic seed 20260724. The current repository distinguishes
persisted evidence from report-only results.

| Claim | Statement | Verdict |
|---|---|---|
| 1 | Theorem 4.2: uniform C(R)/√n for compactly supported tokens | **VERIFIED — persisted** |
| 2 | Proposition 5.5: logarithmic hardmax rate 1/√(ln n) | **VERIFIED — persisted** |
| 3 | Theorem 5.3: sub-parametric moment convergence | **REPORTED — unsealed** |
| 4 | Corollary D.4: mean convergence and horizon dependence | **REPORTED — unsealed** |
| 5 | Section 6.2 / Appendix D.8.6: real-token slow rates | **BLOCKED — rerun required** |

**Historical Git SHA**: `baf1d7e` (former branch `orx/fix-bert-chunked-embeddings`).
**Source**: [GitHub](https://github.com/MachineLearning-Nerd/icml26-token-sample-complexity).
**Report**: [reports/token-sample-complexity/report.md](https://github.com/MachineLearning-Nerd/icml26-token-sample-complexity/blob/main/reports/token-sample-complexity/report.md).


