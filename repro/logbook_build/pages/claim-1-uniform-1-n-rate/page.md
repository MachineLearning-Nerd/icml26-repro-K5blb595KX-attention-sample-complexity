# Claim 1 — uniform 1/√n rate

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_claim-1-uniform-1-n-rate_0000", "created_at": "2026-07-25T10:00:00+00:00", "title": "Non-toy Claim 1: two compact laws, d=2/8/32, analytic population maps", "pinned": true, "pinned_at": "2026-07-25T10:00:00+00:00"}
-->

**VERIFIED.** Six analytic-reference experiments: uniform hypercube and uniform
hypersphere in d=2, 8, 32. Non-isotropic attention; infinite-token maps computed
exactly (product-MGF derivatives for hypercube, von Mises-Fisher/Bessel mean for
hypersphere). n=128..8192, 16 repetitions, 137..257 queries per case.

All six slopes lie in **[-0.5065, -0.4591]**, median **-0.4978** — directly matching C(R)/√n.

| Distribution | d | Slope |
|---|---|---|
| hypercube | 2 | -0.4591 |
| hypercube | 8 | -0.4854 |
| hypercube | 32 | -0.4953 |
| hypersphere | 2 | -0.5065 |
| hypersphere | 8 | -0.5002 |
| hypersphere | 32 | -0.5039 |

[Raw CSV](https://github.com/MachineLearning-Nerd/icml26-repro-K5blb595KX-attention-sample-complexity/blob/orx/fix-bert-chunked-embeddings/outputs/full/claim1_multidimensional_exact.csv) ·
[Source](https://github.com/MachineLearning-Nerd/icml26-repro-K5blb595KX-attention-sample-complexity/blob/orx/fix-bert-chunked-embeddings/repro/src/reproduce_full.py).
Rerun in cumulative regression suite (run `3fdc6a96`, all pass).


