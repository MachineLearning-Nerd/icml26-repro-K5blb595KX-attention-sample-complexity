#!/usr/bin/env python3
"""Prototype: measure transformed-distribution convergence rate vs ARC Psi.

Claims 3 (Thm 4.4) and 4 (Cor 4.5): for sub-Gaussian tokens the transformed
distribution F(mu) = (Gamma_mu)_# mu converges at rate n^{-beta} with
beta = 1/(2(1+c*Psi)), where Psi = ||Sigma||_2 * H^2, H = ||Sigma^{1/2} A||_2.
"""
import time
import numpy as np
from numpy.linalg import norm


def attention_outputs(X, A, chunk=512):
    """Compute Gamma_{mu_n}(x_i) for every query x_i in X (n x d).

    Gamma_{mu_n}(x_i) = sum_j softmax(<A x_i, x_j>) x_j.
    Returns O (n x d): row i is the attention output for query x_i.
    """
    XA = X @ A.T                      # (n, d) : A x_i for each query
    n = X.shape[0]
    out = np.empty_like(X)
    for s in range(0, n, chunk):
        e = n if s + chunk > n else s + chunk
        scores = XA[s:e] @ X.T        # (chunk, n) scores for this query block
        scores -= scores.max(axis=1, keepdims=True)
        W = np.exp(scores)
        W /= W.sum(axis=1, keepdims=True)
        out[s:e] = W @ X
    return out


def transformed_stats(X, A):
    """Empirical mean m_n and covariance C_n of attention outputs."""
    O = attention_outputs(X, A)
    m = O.mean(axis=0)
    centered = O - m
    C = centered.T @ centered / (len(O) - 1)
    return m, C


def population_reference(Sigma, A):
    """Analytic population mean and covariance for Gaussian N(0, Sigma).

    Gamma_mu(x) = Sigma A x  (exactly linear for Gaussian).
    mean = Sigma A E[X] = 0.
    Cov  = Sigma A Sigma A^T Sigma.
    """
    SA = Sigma @ A
    mean = np.zeros(Sigma.shape[0])
    Cov = SA @ Sigma @ SA.T
    return mean, Cov


def compute_arc(Sigma, A):
    """Spectral reach, attention horizon H, ARC Psi."""
    from numpy.linalg import svd
    spectral_reach = np.linalg.norm(Sigma, 2)        # lambda_max(Sigma)
    Sigma_half = np.linalg.cholesky(Sigma)           # Sigma^{1/2}
    H = norm(Sigma_half @ A, 2)                       # ||Sigma^{1/2} A||_2
    Psi = spectral_reach * H ** 2
    return spectral_reach, H, Psi


def beta_gaussian(Psi):
    return 1.0 / (2.0 * (1.0 + Psi))


def beta_subgaussian(Psi):
    return 1.0 / (2.0 * (1.0 + 32.0 * Psi))


def run_single(d=10, sigma=1.0, a=1.0, ns=None, reps=20, seed=0):
    """Run one horizon setting; return per-n mean/cov errors."""
    if ns is None:
        ns = [100, 200, 400, 800, 1600]
    rng = np.random.default_rng(seed)
    Sigma = sigma ** 2 * np.eye(d)
    A = a * np.eye(d)
    sr, H, Psi = compute_arc(Sigma, A)
    m_pop, C_pop = population_reference(Sigma, A)
    rows = []
    for n in ns:
        mean_errs, cov_errs = [], []
        for r in range(reps):
            X = rng.standard_normal((n, d)) * sigma
            m_n, C_n = transformed_stats(X, A)
            mean_errs.append(norm(m_n - m_pop))
            cov_errs.append(norm(C_n - C_pop, 2))
        rows.append({
            "n": n, "reps": reps,
            "mean_err": np.mean(mean_errs),
            "mean_err_std": np.std(mean_errs, ddof=1),
            "cov_err": np.mean(cov_errs),
            "cov_err_std": np.std(cov_errs, ddof=1),
        })
    return rows, (sr, H, Psi)


if __name__ == "__main__":
    t0 = time.perf_counter()
    # Quick test: d=10, sigma=1, sweep horizon
    for a in [0.1, 0.5, 1.0, 2.0]:
        rows, (sr, H, Psi) = run_single(d=10, sigma=1.0, a=a,
                                        ns=[100, 200, 400, 800, 1600],
                                        reps=10, seed=42)
        ns = np.array([r["n"] for r in rows], float)
        me = np.array([r["mean_err"] for r in rows])
        ce = np.array([r["cov_err"] for r in rows])
        b_mean = np.polyfit(np.log(ns), np.log(me + 1e-30), 1)[0]
        b_cov = np.polyfit(np.log(ns), np.log(ce + 1e-30), 1)[0]
        bg = beta_gaussian(Psi)
        print(f"a={a:.1f}  Psi={Psi:.4f}  H^2={H**2:.4f}  "
              f"beta_mean={b_mean:+.3f}  beta_cov={b_cov:+.3f}  "
              f"theory_gauss={bg:.4f}  theory_subg={beta_subgaussian(Psi):.4f}")
    print(f"\nElapsed: {time.perf_counter()-t0:.1f}s")
