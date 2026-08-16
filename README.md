# ICML 2026 reproduction — Token Sample Complexity of Attention

Independent reproduction companion and evidence inventory for *Token Sample
Complexity of Attention* (OpenReview `K5blb595KX`, arXiv `2512.10656`). The
canonical repository name is `icml26-token-sample-complexity`.

This repository is deliberately paper-first: it explains what was run, where a
claim's result comes from, what is actually committed, and which conclusions
still require a fresh run. “Reported” never means “independently sealed.”

## Paper

- Paper: [Token Sample Complexity of Attention](https://arxiv.org/abs/2512.10656)
  ([HTML](https://arxiv.org/html/2512.10656), current arXiv v3)
- OpenReview: [K5blb595KX](https://openreview.net/forum?id=K5blb595KX)
- Authors: Léa Bohbot, Cyril Letrouit, Gabriel Peyré, and François-Xavier Vialard
- Official implementation cited by the paper:
  [`leabbt/token-sample-complexity`](https://github.com/leabbt/token-sample-complexity),
  inspected at commit `834241ced9ff09410426e270aee876ef534c2b75`
- Collection repository: [`MachineLearning-Nerd/icml26-token-sample-complexity`](https://github.com/MachineLearning-Nerd/icml26-token-sample-complexity)

The paper studies the rate at which attention computed from `n` tokens approaches
its infinite-token limit. It gives a uniform `1/√n` attention-map result,
horizon-dependent sub-parametric rates for transformed token distributions, and
an exact Gaussian hardmax rate of `1/√(ln n)`. Experiments connect those rates to
synthetic and real transformer-token data.

The current arXiv v3 numbering is used here: Theorem 4.2 (uniform map),
Definition 5.1 (attention horizon), Theorem 5.3 (moment convergence),
Corollary D.4 (mean convergence), Proposition D.5 (Gaussian mean rate), and
Proposition 5.5 (hardmax). Older challenge notes use earlier numbers; they are
historical labels, not a second set of claims.

## Evidence status

| Claim | Paper statement | Current status | Committed evidence |
|---|---|---|---|
| C1 | Theorem 4.2: uniform `C(R)/√n` convergence of the attention map | **VERIFIED — persisted** | `outputs/full/full_summary.json` and `outputs/full/claim1_multidimensional_exact.csv` |
| C2 | Proposition 5.5: Gaussian hardmax moments decay logarithmically | **VERIFIED — persisted** | `outputs/full/full_summary.json` and `outputs/full/claim2_gaussian_hardmax_exact.csv` |
| C3 | Theorem 5.3: sub-parametric transformed-distribution convergence | **REPORTED — unsealed** | report figures/logbook; raw C3 JSON/CSV is not in this commit |
| C4 | Corollary D.4: mean convergence with polynomial horizon dependence | **REPORTED — unsealed** | report figures/logbook; raw C4 JSON/CSV is not in this commit |
| C5 | Section 6.2 and Appendix D.8.6: slow rates on real transformer tokens | **BLOCKED — rerun required** | downscaled BERT report/logbook only; raw output is absent and the horizon convention was corrected |

The status table is the authoritative summary for this repository. The older
claim that “all five claims are verified” is preserved only as historical
challenge-run context in the branch audit and logbook history.

## What each claim does

### C1 — uniform attention-map rate

`repro/src/reproduce_full.py` compares finite-token attention with analytic
infinite-token maps for uniform hypercube and hypersphere laws in dimensions
`2`, `8`, and `32`. It samples `n = 128 … 8192`, repeats each case 16 times,
and fits the log-log slope of the sup-error over a fixed query set.

The committed result has six slopes from `-0.5065` to `-0.4591`, with median
`-0.4978`. This supports the observed `1/√n` rate on these analytic references;
it does not by itself prove the theorem's high-probability constants.

### C2 — Gaussian hardmax rate

The same module samples Gaussian extreme values by inverse CDF, conditional on
the positive/negative counts, so it can reach `n = 2²⁴` without allocating that
many tokens. It uses 200,000 trials per `n`, checks both asymptotic constants,
and runs two negative controls: compact-uniform hardmax and finite-softmax
approach to hardmax.

The committed result gives exponents `-0.5241` for `E|f̄ₙ|` versus `ln n` and
`-1.0181` for `E[f̄ₙ²]`, with constant ratios `1.029` and `1.036`.

### C3 — transformed-distribution convergence

`repro/src/claims34.py` samples Gaussian tokens in dimensions `5` and `10`,
computes the empirical attention outputs, compares their mean and covariance
with analytic Gaussian population references, repeats over six token counts and
20 repetitions, and fits `β` from error versus `n`.

The historical report says that measured `β` decreases with the attention
horizon and is below `1/2` in the high-horizon regime. The report is useful
context, but the generated `claim34_summary.json`, detail CSV, and beta CSV were
not committed. The current lightweight verifier therefore does not call C3
sealed evidence.

### C4 — mean and polynomial horizon dependence

C4 is the mean (`h(x)=x`) view of the C3 experiment. The script fits the
reported `β(H²)` observations to a rational/polynomial form and an exponential
form, then compares their `R²` values. This is an empirical model comparison,
not a proof of the corollary.

The historical report records polynomial `R²=0.84` versus exponential `R²=0.82`
and a small-horizon limit near `0.48`. Because the raw fit output is absent,
those values remain report-level evidence only.

### C5 — BERT real-token experiment

`repro/src/claim5_bert.py` loads `bert-base-uncased`, tokenizes the
`Salesforce/wikitext` `wikitext-2-raw-v1` training split, embeds a 50,000-token
pool in 512-token chunks, extracts one query/key head from layers
`{0, 3, 6, 9, 11}`, and measures mean-convergence error for `n` in
`{500, 1000, 2000, 4000}` across 10 repetitions and three horizon scales.

The historical run reports 14/15 configurations below `β=0.48` and all 15
below `β=0.5`. This is smaller than the paper's primary BigBird/real-data
protocol, which uses much larger token pools and additional text settings. The
raw BERT result files are absent, and the horizon implementation was corrected
to match Definition 5.1 after that run. C5 must therefore be rerun before it is
called verified.

## Reproduce

The C1/C2 path is short and uses only the core dependencies. C3/C4 are a
multi-minute CPU sweep; C5 downloads a model and dataset and is substantially
more expensive.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[bert]"

# Full campaign; writes fresh results under .openresearch/artifacts/
bash run.sh
```

Individual commands:

```bash
.venv/bin/python -m repro.src.reproduce_full --output outputs/full
.venv/bin/python -m repro.src.claims34 --output outputs/claim34
.venv/bin/python -m repro.src.claim5_bert --output outputs/claim5
.venv/bin/python -m pytest repro/test_reproduction.py
```

`python verify_final.py` is a lightweight documentation/evidence gate. It does
not rerun the expensive experiments and intentionally refuses to promote the
report-only C3–C5 results to persisted verification.

## Repository map

| Path | Purpose |
|---|---|
| `repro/src/reproduce_full.py` | persisted C1/C2 experiments and outputs |
| `repro/src/claims34.py` | C3/C4 synthetic experiment runner |
| `repro/src/claim5_bert.py` | C5 BERT/WikiText runner |
| `repro/test_reproduction.py` | focused checks over committed C1/C2 outputs |
| `outputs/full/` | committed C1/C2 evidence |
| `reports/token-sample-complexity/` | figures and historical campaign report |
| `repro/logbook_build/` | generated experiment logbook snapshot |
| `CLAIM_EVIDENCE.md` | claim-to-evidence production paths and limits |
| `BRANCH_AUDIT.md` | old-to-new branch map and responsibilities |
| `SOURCE_MANIFEST.md` | paper, code, data, model, and environment provenance |
| `EVIDENCE_MANIFEST.json` | machine-readable evidence boundary |
| `CITATION.cff` | machine-readable citation |

## Citation

```bibtex
@inproceedings{bohbot2026token,
  title     = {Token Sample Complexity of Attention},
  author    = {Bohbot, Léa and Letrouit, Cyril and Peyré, Gabriel and Vialard, François-Xavier},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  year      = {2026},
  address   = {Seoul, South Korea},
  url       = {https://arxiv.org/abs/2512.10656},
  doi       = {10.48550/arXiv.2512.10656}
}
```

Please cite the paper when using the ideas or results, and cite this repository
when using its reproduction scripts or evidence inventory.

## Thank you

Thank you to Léa Bohbot, Cyril Letrouit, Gabriel Peyré, and François-Xavier
Vialard for the paper, the mathematical framing of token sample complexity, and
the released implementation that makes the experimental protocol inspectable.
This repository is an independent reproduction and documentation companion; it
does not claim authorship of the method or the original experiments.

## Attribution

Documentation and audit maintenance are published by `MachineLearning-Nerd`.
The paper and the official implementation remain the authors' work; consult
their repositories and licenses for upstream terms.
