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
    by the attention horizon H = ‖Σ^(1/2) A Σ^(1/2)‖₂.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Key result: β decreases with the attention horizon

    The historical report-level convergence exponent β of the transformed
    distribution mean drops from ~0.5 (parametric) to ~0.2 as the attention
    horizon grows. The dependence on H² is **polynomial**
    (1/(2(1+cH²))), not exponential. These values are not sealed evidence.
    """)
    return


@app.cell
def _():
    # Historical report-level data; C3/C4 raw outputs are not committed.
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
            {"x": horizons, "y": beta_theory, "name": "Gaussian theory 1/(2(1+H²))", "mode": "lines", "line": {"dash": "dash"}},
        ],
        "layout": {
            "title": "Convergence exponent β vs attention horizon H²",
            "xaxis": {"title": "H²"},
            "yaxis": {"title": "β"},
        }
    })
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## Current evidence status

    | # | Claim | Verdict |
    |---|-------|---------|
    | 1 | Theorem 4.2: C(R)/√n | **VERIFIED — persisted** |
    | 2 | Proposition 5.5: 1/√(ln n) | **VERIFIED — persisted** |
    | 3 | Theorem 5.3: n^{-1/(2(1+32H²))} | **REPORTED — unsealed** |
    | 4 | Corollary D.4: polynomial H² | **REPORTED — unsealed** |
    | 5 | BERT/Wikipedia β<1/2 | **BLOCKED — rerun required** |

    See `README.md`, `STATUS.md`, and `CLAIM_EVIDENCE.md` for the current audit.
    """)
    return


if __name__ == "__main__":
    app.run()
