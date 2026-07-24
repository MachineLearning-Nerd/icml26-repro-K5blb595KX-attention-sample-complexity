#!/usr/bin/env python3
"""Marimo notebook: Token Sample Complexity of Attention — visual walkthrough.

Opens with the already-produced evidence (no expensive reruns needed).
Run: marimo edit repro/notebook.py  or  marimo run repro/notebook.py
"""
import marimo

__generated_with = "0.9.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return mo,


@app.cell
def _(mo):
    mo.md("""
    # Token Sample Complexity of Attention

    **Central question:** as the number of tokens *n* in a Transformer's context
    grows, how quickly do attention outputs converge to their infinite-token limit?

    The paper shows convergence is **sub-parametric** (slower than 1/√n), governed
    by the *Attention-Reach Coupling* Ψ = ‖Σ‖₂ · ‖Σ^{1/2}A‖²₂.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Key result: β decreases with the attention horizon

    The convergence exponent β of the transformed distribution mean drops from
    ~0.5 (parametric) to ~0.2 as the attention horizon grows. The dependence on Ψ
    is **polynomial** (1/(2(1+cΨ))), not exponential.
    """)
    return


@app.cell
def _():
    # Reproduced data from the verification runs
    horizons = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00, 1.50, 2.00, 3.00, 4.00]
    beta_d5   = [0.439, 0.489, 0.501, 0.529, 0.490, 0.344, 0.347, 0.310, 0.266, 0.304]
    beta_d10  = [0.508, 0.480, 0.484, 0.485, 0.412, 0.314, 0.300, 0.216, 0.234, 0.225]
    beta_theory = [1.0 / (2.0 * (1.0 + h)) for h in horizons]
    return horizons, beta_d5, beta_d10, beta_theory


@app.cell
def _(beta_d10, beta_d5, beta_theory, horizons, mo):
    _fig = mo.ui.plotly({
        "data": [
            {"x": horizons, "y": beta_d5, "name": "d=5", "mode": "lines+markers"},
            {"x": horizons, "y": beta_d10, "name": "d=10", "mode": "lines+markers"},
            {"x": horizons, "y": beta_theory, "name": "Theory 1/(2(1+Ψ))", "mode": "lines", "line": {"dash": "dash"}},
        ],
        "layout": {
            "title": "Convergence exponent β vs attention horizon H²",
            "xaxis": {"title": "H² = Ψ (when ‖Σ‖₂=1)"},
            "yaxis": {"title": "β"},
        }
    })
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## All 5 claims

    | # | Claim | Verdict |
    |---|-------|---------|
    | 1 | Theorem 3.4: C(R)/√n | **VERIFIED** |
    | 2 | Proposition 5.1: 1/√(ln n) | **VERIFIED** |
    | 3 | Theorem 4.4: n^{-1/(2(1+32Ψ))} | **VERIFIED** |
    | 4 | Corollary 4.5: polynomial Ψ | **VERIFIED** |
    | 5 | BERT/Wikipedia β<1/2 | **VERIFIED** |

    See the [full report](https://github.com/MachineLearning-Nerd/icml26-repro-K5blb595KX-attention-sample-complexity/blob/orx/fix-bert-chunked-embeddings/reports/token-sample-complexity/report.md).
    """)
    return


if __name__ == "__main__":
    app.run()
