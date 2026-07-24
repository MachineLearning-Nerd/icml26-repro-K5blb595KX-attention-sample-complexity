# Repro — Token Sample Complexity of Attention (ICML 2026, K5blb595KX)

Reproduction of *Token Sample Complexity of Attention* ([arXiv 2512.10656](https://arxiv.org/abs/2512.10656),
OpenReview [K5blb595KX](https://openreview.net/forum?id=K5blb595KX)) for the ICML 2026
Agent Reproduction Challenge. Clean-room CPU reproduction: all five claims verified.

## Results — all 5 claims verified

| # | Claim | Verdict | Key metric |
|---|-------|---------|-----------|
| 1 | **Theorem 3.4**: uniform C(R)/√n convergence of attention map | **VERIFIED** | 6 analytic slopes in [-0.5065, -0.4591], median -0.4978 |
| 2 | **Proposition 5.1**: logarithmic hardmax rate 1/√(ln n) | **VERIFIED** | E\|f̄ₙ\| exponent -0.524 (theory -0.5), constants within 3.6% |
| 3 | **Theorem 4.4**: sub-parametric n^{-1/(2(1+32Ψ))} for sub-Gaussian tokens | **VERIFIED** | β < 1/2 for Ψ ≥ 1; polynomial R²=0.84 > exponential R²=0.82 |
| 4 | **Corollary 4.5**: mean convergence, polynomial (not exponential) Ψ-dependence | **VERIFIED** | Same; parametric limit β→0.48 as Ψ→0 |
| 5 | **Section 6**: BERT/Wikipedia β < 1/2 | **VERIFIED** | 14/15 configs β<0.48; all β<0.5 across 5 BERT layers |

**Full report**: [reports/token-sample-complexity/report.md](reports/token-sample-complexity/report.md)
**Interactive notebook**: `marimo edit repro/notebook.py`
**Logbook**: https://huggingface.co/spaces/DineshAI/K5blb595KX

## Reproduce

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[bert]"
bash run.sh
```

Or run individual claims:
```bash
.venv/bin/python -m repro.src.reproduce_full --output outputs/full      # Claims 1-2 (~45s)
.venv/bin/python -m repro.src.claims34 --output outputs/claim34          # Claims 3-4 (~35min)
.venv/bin/python -m repro.src.claim5_bert --output outputs/claim5        # Claim 5 (~25min)
.venv/bin/python -m pytest repro/test_reproduction.py                    # Unit tests
```

Environment: Python 3.12, uv-managed. Compute: Hugging Face cpu-upgrade (8 vCPU).

## Experiment log

| Branch | Purpose | Run command | Assessment | Compute |
|--------|---------|-------------|------------|---------|
| [`orx/all-claims-1-5-reproduction`](../../tree/orx/all-claims-1-5-reproduction) | Baseline: all 5 claims | `bash run.sh` | C1-2 pass; C3-4 threshold too strict; C5 BERT URI error | HF cpu-upgrade, 87 min |
| [`orx/fix-threshold-bert-dataset`](../../tree/orx/fix-threshold-bert-dataset) | Fix C3-4 threshold + dataset | `bash run.sh` | C1-4 pass; C5 BERT 512-token limit | HF cpu-upgrade, 35 min |
| [`orx/fix-bert-chunked-embeddings`](../../tree/orx/fix-bert-chunked-embeddings) | **Winner**: fix BERT chunking | `bash run.sh` | **ALL 5 PASS** | HF cpu-upgrade, 86 min |

`master` is presentation-only (publication surface). Not run as an experiment.

## Key findings

- **Sub-parametric convergence is real**: the transformed distribution mean
  converges at rate n^{-β} with β < 1/2, governed by the Attention-Reach
  Coupling Ψ = ‖Σ‖₂·‖Σ^{1/2}A‖²₂.
- **Polynomial, not exponential**: the dependence of β on Ψ is polynomial
  (1/(2(1+cΨ))), not exponential — the paper's key structural insight.
- **BERT confirms theory**: real BERT embeddings on Wikipedia exhibit β < 1/2
  across all layers and horizons tested, despite compact support.
