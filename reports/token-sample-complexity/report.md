# Token Sample Complexity of Attention — campaign report

![Sub-parametric convergence of the transformed distribution](images/beta_vs_horizon.png)

## Reading this report

This is the report produced by the historical 2026-07 campaign. It records
useful measurements, but the repository's current evidence status is defined in
[`CLAIM_EVIDENCE.md`](../../CLAIM_EVIDENCE.md). In particular, only C1 and C2
have their raw result snapshots committed. C3 and C4 are report-level results,
and C5 is blocked pending a corrected, provenance-complete rerun.

## Central question

The paper studies how attention computed on `n` tokens approaches its
infinite-token limit. Its current arXiv v3 statements use Theorem 4.2 for the
uniform attention-map rate, Definition 5.1 for the attention horizon, Theorem
5.3 and Corollary D.4 for sub-parametric moment/mean convergence, and
Proposition 5.5 for the Gaussian hardmax rate.

## Claim status

| ID | Paper statement | Status in this repository | Result recorded by the campaign |
|---|---|---|---|
| C1 | Theorem 4.2: uniform `C(R)/√n` map convergence | **VERIFIED — persisted** | Six analytic-reference slopes in `[-0.5065, -0.4591]`, median `-0.4978` |
| C2 | Proposition 5.5: Gaussian hardmax `1/√(ln n)` | **VERIFIED — persisted** | `E|f̄ₙ|` exponent `-0.524`, second-moment exponent `-1.018`, constants within 3.6% |
| C3 | Theorem 5.3: horizon-dependent transformed-distribution rate | **REPORTED — unsealed** | `β` decreases with horizon and enters a sub-parametric regime |
| C4 | Corollary D.4: mean convergence and horizon dependence | **REPORTED — unsealed** | Polynomial fit `R²=0.84` versus exponential fit `R²=0.82` |
| C5 | Section 6.2 / Appendix D.8.6: real-token slow rates | **BLOCKED** | Historical BERT run reports 14/15 `<0.48`, but raw output and corrected provenance are missing |

## C1–C2: persisted evidence

### Uniform map rate

`repro/src/reproduce_full.py` uses analytic population maps for uniform
hypercube and hypersphere distributions in dimensions `2`, `8`, and `32`. For
each case, it samples `n=128…8192`, repeats 16 times, and measures the maximum
query error over a fixed query set. The six committed slopes are:

| Distribution | Dimension | Slope |
|---|---:|---:|
| hypercube | 2 | `-0.4591` |
| hypercube | 8 | `-0.4854` |
| hypercube | 32 | `-0.4953` |
| hypersphere | 2 | `-0.5065` |
| hypersphere | 8 | `-0.5002` |
| hypersphere | 32 | `-0.5039` |

The reference is analytic rather than a large Monte Carlo proxy. The result
supports the expected rate on these six cases; it is not a proof of the full
high-probability theorem.

### Gaussian hardmax rate

The same module samples the positive and negative Gaussian extrema by inverse
CDF, reaching `n=2²⁴` with 200,000 trials per `n`. The committed summary records:

- `E|f̄ₙ|` versus `ln n`: slope `-0.5241` (theory `-0.5`)
- `E[f̄ₙ²]` versus `ln n`: slope `-1.0181` (theory `-1.0`)
- ratios to the exact asymptotic constants: `1.029` and `1.036`
- compact-uniform control slope: `-0.5007`
- finite-softmax-to-hardmax error reduction: `27.74×`

The compact-uniform control is important: bounded extremes do not produce the
Gaussian logarithmic regime.

## C3–C4: synthetic transformed-distribution campaign

`repro/src/claims34.py` samples Gaussian tokens in dimensions `5` and `10`,
computes chunked attention outputs, compares empirical mean/covariance against
analytic Gaussian references, and fits log-log slopes over `n=200…5000` with 20
repetitions. It varies `H²` from `0.01` to `4.0` and compares a rational fit to
an exponential fit.

The historical report records three observations:

1. high-horizon cases have measured `β<1/2`;
2. `β` decreases as `H²` grows;
3. the rational/polynomial fit is slightly better than the exponential fit.

The generated `claim34_summary.json`, `claim34_beta_vs_horizon.csv`, and
`claim34_convergence_detail.csv` were not committed. These observations are
therefore not sealed evidence in the current repository.

![Polynomial versus exponential fit](images/poly_vs_exp.png)

## C5: BERT real-token campaign

The historical runner used `bert-base-uncased`, 50K tokens from WikiText-2,
layers `{0,3,6,9,11}`, head `0`, three attention-matrix scales, `n` from 500 to
4000, and 10 repetitions per configuration. It reported 14/15 configurations
below `β=0.48` and all 15 below `β=0.5`.

This is a downscaled BERT check, not the paper's primary real-data protocol. The
paper's Section 6 centers on BigBird–RoBERTa and multiple larger text settings;
the BERT repetition appears in the appendix. In addition, the old run used an
incorrect one-sided covariance factor when reporting the horizon. The runner
now uses `||Lᵀ A L||₂`, with `L Lᵀ=Σ`, so C5 must be rerun before its numerical
result can be accepted.

![BERT convergence](images/bert_convergence.png)

## Compute and reproduction

The historical run used Hugging Face `cpu-upgrade` (8 vCPU, 16 GB RAM) and no
GPU. Reported runtimes were approximately 44 seconds for C1–C2, 35 minutes for
C3–C4, and 25 minutes for C5. These timings are historical and are not treated
as a reproducibility guarantee.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[bert]"
bash run.sh
```

The full run writes fresh result files under `.openresearch/artifacts/`. Use
`python verify_final.py` to inspect the committed evidence boundary without
rerunning the expensive jobs.
