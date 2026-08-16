#!/usr/bin/env python3
"""Historical 1-D proxy for Token Sample Complexity of Attention.

This module is retained to explain the rejected baseline.  The default
non-toy path is ``reproduce_full.py``.

Verifies the two finite-sample convergence-rate claims numerically on synthetic
compactly-supported tokens (1-D instance of the theorem):

  attention map  A_n(x) = sum_i softmax(beta*x*y_i)*y_i / sum_i softmax(beta*x*y_i)
                A(x)   = population limit  (large-Monte-Carlo proxy)

C1 (Theorem 4.2 in arXiv v3): sup_{x in B_R}|A_n-A| = O(C(R)/sqrt(n)).
   => log-log slope of sup-error vs n  ~ -1/2  (stable across R), and the
   sup-error at fixed n INCREASES with R (the C(R) growth).
C2 (Proposition 5.5, hardmax): as softmax parameter beta -> inf, rate degrades to
   logarithmic => the fitted slope (vs n) moves toward 0.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def attn(x, Y, beta):
    z = beta * x * Y
    z -= z.max()
    w = np.exp(z)
    return float((w * Y).sum() / w.sum())


def sup_err(R, n, beta, rng, xs, Apop, seeds, dist="uniform"):
    errs = []
    for _ in range(seeds):
        Y = rng.standard_normal(n) if dist == "gauss" else rng.uniform(-1.0, 1.0, n)
        An = np.array([attn(x, Y, beta) for x in xs])
        errs.append(np.max(np.abs(An - Apop)))
    return float(np.mean(errs))


def slope_of(df_sub):
    return float(np.polyfit(np.log(df_sub.n), np.log(df_sub.err), 1)[0])


def claim1(rng):
    NS = [50, 100, 200, 400, 800, 1600, 3200]
    RS = [0.5, 1.0, 1.5, 2.0, 2.5]
    rows, slopes, err_at_1600 = [], {}, {}
    for R in RS:
        xs = np.linspace(-R, R, 41)
        Ap = np.array([attn(x, rng.uniform(-1, 1, 300_000), 1.0) for x in xs])
        for n in NS:
            m = sup_err(R, n, 1.0, rng, xs, Ap, seeds=30)
            rows.append({"R": R, "n": n, "err": m})
            if n == 1600:
                err_at_1600[R] = m
        slopes[R] = slope_of(pd.DataFrame(rows).query("R==@R"))
    df = pd.DataFrame(rows)
    med_slope = float(np.median(list(slopes.values())))
    increases = sum(1 for a, b in zip(RS[:-1], RS[1:]) if err_at_1600[b] > err_at_1600[a])
    return df, {"slopes_by_R": slopes, "err_at_n1600_by_R": err_at_1600,
                "median_slope": med_slope, "R_increases": f"{increases}/{len(RS)-1}",
                "c1_verified": bool(-0.62 < med_slope < -0.42 and increases >= len(RS) - 2)}


def claim2(rng):
    NS = [100, 200, 400, 800, 1600, 3200]
    BETAS = [1, 2, 5, 10, 25, 50, 100, 200]
    R = 1.0
    xs = np.linspace(-R, R, 41)
    rows, slopes = [], {}
    for beta in BETAS:
        Ap = np.array([attn(x, rng.standard_normal(300_000), beta) for x in xs])  # sub-Gaussian tokens
        for n in NS:
            m = sup_err(R, n, beta, rng, xs, Ap, seeds=20, dist="gauss")
            rows.append({"beta": beta, "n": n, "err": m})
        slopes[beta] = slope_of(pd.DataFrame(rows).query("beta==@beta"))
    df = pd.DataFrame(rows)
    s1, sM = slopes[BETAS[0]], slopes[BETAS[-1]]
    return df, {"slopes_by_beta": slopes, "slope_beta1": s1, "slope_beta_max": sM,
                "degradation": sM - s1,
                "c2_verified": bool((sM - s1) > 0.20 and sM > -0.30)}


def run(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    c1, c1s = claim1(rng); c1.to_csv(out / "claim1_uniform_rate.csv", index=False)
    c2, c2s = claim2(rng); c2.to_csv(out / "claim2_hardmax.csv", index=False)
    summary = {"claim_1": "verified" if c1s["c1_verified"] else "not-verified",
               "claim_2": "verified" if c2s["c2_verified"] else "not-verified",
               **c1s, **c2s, "runtime_seconds": time.perf_counter() - t0}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for R, g in c1.groupby("R"):
        ax[0].loglog(g.n, g.err, "o-", label=f"R={R}")
    ax[0].set(title=f"C1 rate (median slope {c1s['median_slope']:.3f} ~ -0.5)", xlabel="n", ylabel="sup|A_n-A|"); ax[0].legend()
    ax[1].plot(list(c2s["slopes_by_beta"]), list(c2s["slopes_by_beta"].values()), "o-")
    ax[1].axhline(-0.5, ls="--", color="gray", label="-0.5"); ax[1].set(title="C2 hardmax slope -> 0", xlabel="beta", ylabel="slope vs n"); ax[1].legend()
    fig.tight_layout(); fig.savefig(out / "claim_evidence.png", dpi=160); plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--output", type=Path, default=Path("outputs"))
    run(p.parse_args().output)
