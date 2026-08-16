# Claim-to-evidence map

This file explains how each paper claim is produced in this repository and
where the current evidence boundary is. The current arXiv v3 HTML is the source
for theorem numbering and definitions.

## Verdict vocabulary

- **VERIFIED — persisted:** the expected result, raw output, focused checker,
  and relevant negative control are all in the committed tree.
- **REPORTED — unsealed:** a script and report describe a result, but the raw
  output or independent checking contract is missing from the committed tree.
- **BLOCKED:** the result cannot fairly be accepted until a known protocol or
  implementation gap is rerun.

These labels describe this repository's evidence, not the validity of the paper
or the authors' intent.

## Contract table

| Claim | Paper source | Producer | Evidence currently in Git | Result/status | Boundary |
|---|---|---|---|---|---|
| C1 | Theorem 4.2, uniform attention-map convergence | `repro/src/reproduce_full.py::claim1` | `outputs/full/full_summary.json`, `outputs/full/claim1_multidimensional_exact.csv`, `outputs/full/full_claim_evidence.png` | Six slopes `[-0.5065, -0.4591]`, median `-0.4978`; **VERIFIED — persisted** | Supports the observed rate on six analytic laws/cases; it does not verify every theorem constant or probability statement. |
| C2 | Proposition 5.5, Gaussian hardmax rate | `repro/src/reproduce_full.py::claim2` | `outputs/full/full_summary.json`, `outputs/full/claim2_gaussian_hardmax_exact.csv`, `outputs/full/claim2_compact_control_executed.csv`, `outputs/full/claim2_softmax_to_hardmax.csv` | Exponents `-0.5241` and `-1.0181`; constant ratios `1.029` and `1.036`; **VERIFIED — persisted** | This is the one-dimensional Gaussian hardmax setting in the proposition. |
| C3 | Theorem 5.3, sub-parametric moment convergence | `repro/src/claims34.py::run_claim34` | `reports/token-sample-complexity/images/beta_vs_horizon.png`, `poly_vs_exp.png`, report/logbook text | Historical report says `β<1/2` at high horizon; **REPORTED — unsealed** | `claim34_summary.json` and its raw CSVs were generated during the run but are not in this commit. |
| C4 | Corollary D.4, mean convergence; Proposition D.5 is the sharper Gaussian comparison | same C3 runner, `f=id` | `reports/token-sample-complexity/images/poly_vs_exp.png`, report/logbook text | Historical fit `R²=0.84` polynomial vs `0.82` exponential; **REPORTED — unsealed** | The fit is exploratory and its raw rows/uncertainty are absent. |
| C5 | Section 6.2 and Appendix D.8.6, real-token slow rates | `repro/src/claim5_bert.py::run_claim5` | `reports/token-sample-complexity/images/bert_convergence.png`, report/logbook text | Historical BERT result: 14/15 `<0.48`, 15/15 `<0.5`; **BLOCKED** | 50K WikiText-2 tokens and `n≤4000` are smaller than the paper's primary real-data protocol; raw output is absent; the horizon convention was corrected after the run. |

## Production paths

### C1 and C2 — persisted path

```text
reproduce_full.py
  -> outputs/full/*.csv
  -> outputs/full/full_summary.json
  -> repro/test_reproduction.py
  -> verify_final.py persisted-evidence checks
```

For C1, the infinite-token reference is analytic: product-MGF derivatives for
the hypercube and a von Mises–Fisher/Bessel mean for the hypersphere. For C2,
Gaussian extrema are sampled by inverse CDF instead of materializing `n` tokens.
The negative controls are part of the committed C2 summary and focused tests.

### C3 and C4 — report-only path

```text
claims34.py
  -> outputs/claim34/claim34_*.csv + claim34_summary.json
  -> figures/report/logbook
```

The script draws Gaussian token matrices, computes finite-sample attention
outputs in chunks, compares empirical mean/covariance with analytic Gaussian
references, fits log-log slopes, and compares rational and exponential fits in
`H²`. Because the output directory from the historical run was not committed,
the report is not independently replayable from a saved result snapshot. A
future run should preserve the output directory and add seed, package, model,
and runtime metadata before changing the status to persisted verification.

### C5 — blocked real-data path

```text
claim5_bert.py
  -> Hugging Face model + WikiText dataset
  -> outputs/claim5/claim5_bert_*.csv + claim5_summary.json
  -> report figure/logbook
```

The runner embeds the token pool, extracts a query/key matrix for one head per
selected layer, rescales that matrix, samples token subsets, compares each
subset's transformed mean with a large reference subset, and fits `β`. A clean
rerun must preserve the generated CSV/JSON, model revision, dataset revision,
tokenization policy, and the corrected horizon calculation. It should also state
whether it is reproducing the paper's BigBird protocol or the smaller BERT
appendix-style check.

## Reproduction commands

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[bert]"
bash run.sh
```

The full command is intentionally expensive for C3–C5. To inspect the
persisted evidence without rerunning it:

```bash
python verify_final.py
```
