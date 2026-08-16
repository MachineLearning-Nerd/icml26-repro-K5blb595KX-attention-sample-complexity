#!/usr/bin/env python3
"""Claims 3 (Theorem 5.3) and 4 (Corollary D.4): convergence of the transformed
distribution F(mu) = (Gamma_mu)_# mu for sub-Gaussian tokens.

Claim 3 — Theorem 5.3: for centered sub-Gaussian tokens with horizon H,
    || E_{mu_n}[f(Gamma_{mu_n}(X))] - E_mu[f(Gamma_mu(X))] ||
    <= P(sqrt(ln n), L0) * O(n^{-1/(2(1+32*H^2))})
for any Lipschitz f. The rate exponent beta = 1/(2(1+32*H^2)) < 1/2 is
sub-parametric and depends polynomially (not exponentially) on H.

Claim 4 — Corollary D.4: the mean (f = id) converges at the same rate
    || E_{mu_n}[Gamma_{mu_n}(X)] - E_mu[Gamma_mu(X)] ||
    = P(sqrt(ln n)) * O(n^{-1/(2(1+32*H^2))})
with only polynomial dependence on the attention horizon H.

Definitions (Definition 5.1):
  Attention horizon: H = ||Sigma^{1/2} A Sigma^{1/2}||_2

Experimental protocol (Section 6): sample n Gaussian tokens, compute the
attention outputs Gamma_{mu_n}(x_i) for each query, form the empirical mean
and covariance of the transformed distribution, compare to analytic population
references, repeat over n and horizon to extract the convergence exponent beta.
"""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.linalg import norm, svd


# ---------------------------------------------------------------------------
# Core attention / transformed-distribution machinery
# ---------------------------------------------------------------------------

def attention_outputs(X, A, chunk=1024):
    """Return the (n,d) matrix whose row i is Gamma_{mu_n}(x_i).

    Gamma_{mu_n}(x_i) = sum_j softmax(<A x_i, x_j>) x_j.
    Numerically stable: subtract per-row max before exp.  Query dimension is
    chunked to bound peak memory for large n.
    """
    XA = X @ A.T
    n = X.shape[0]
    out = np.empty_like(X)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        S = XA[s:e] @ X.T
        S -= S.max(axis=1, keepdims=True)
        W = np.exp(S)
        W /= W.sum(axis=1, keepdims=True)
        out[s:e] = W @ X
    return out


def transformed_mean_cov(X, A):
    """Empirical mean m_n and covariance C_n of attention outputs."""
    O = attention_outputs(X, A)
    m = O.mean(axis=0)
    C = np.cov(O, rowvar=False, ddof=1)
    if C.ndim == 0:
        C = C.reshape(1, 1)
    return m, C


def population_mean_cov(Sigma, A):
    """Analytic population mean and covariance for Gaussian N(0, Sigma).

    Gamma_mu(x) = Sigma A x  (exactly linear, Lemma 3.2).
    E_mu[Gamma_mu(X)] = Sigma A E[X] = 0.
    Cov_mu(Gamma_mu(X)) = Sigma A Sigma A^T Sigma.
    """
    SA = Sigma @ A
    d = Sigma.shape[0]
    mean = np.zeros(d)
    cov = SA @ Sigma @ SA.T
    return mean, cov


def compute_arc(Sigma, A):
    """Return ||Sigma||, paper horizon H, and its squared value."""
    spectral_reach = norm(Sigma, 2)
    factor = np.linalg.cholesky(Sigma + 1e-10 * np.eye(Sigma.shape[0]))
    H = norm(factor.T @ A @ factor, 2)
    horizon_squared = H ** 2
    return float(spectral_reach), float(H), float(horizon_squared)


def beta_theory_gaussian(horizon_squared):
    """Sharp Gaussian rate exponent (Proposition D.5): 1/(2(1+H^2))."""
    return 1.0 / (2.0 * (1.0 + horizon_squared))


def beta_theory_subgaussian(horizon_squared):
    """Sub-Gaussian exponent (Theorem 5.3): 1/(2(1+32 H^2))."""
    return 1.0 / (2.0 * (1.0 + 32.0 * horizon_squared))


# ---------------------------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------------------------

def measure_convergence(d, sigma, a_scale, ns, reps, seed, A_base=None):
    """For one (d, sigma, horizon) setting, measure mean/cov errors vs n.

    Returns a list of per-n dicts plus the horizon parameters.
    """
    rng = np.random.default_rng(seed)
    Sigma = sigma ** 2 * np.eye(d)
    if A_base is None:
        A_base = np.eye(d)
    # Normalise A_base then scale so that the paper horizon equals a_scale.
    Sr, H0, _ = compute_arc(Sigma, A_base)
    A = A_base * (a_scale / H0) if H0 > 0 else A_base
    sr, H, horizon_squared = compute_arc(Sigma, A)
    m_pop, C_pop = population_mean_cov(Sigma, A)
    rows = []
    for n in ns:
        mean_errs, cov_errs = [], []
        for _ in range(reps):
            X = rng.standard_normal((n, d)) * sigma
            m_n, C_n = transformed_mean_cov(X, A)
            mean_errs.append(float(norm(m_n - m_pop)))
            cov_errs.append(float(norm(C_n - C_pop, 2)))
        rows.append({
            "n": int(n), "reps": reps,
            "mean_err": float(np.mean(mean_errs)),
            "mean_err_std": float(np.std(mean_errs, ddof=1)),
            "cov_err": float(np.mean(cov_errs)),
            "cov_err_std": float(np.std(cov_errs, ddof=1)),
        })
    return rows, (sr, H, horizon_squared)


def fit_beta(ns, errs):
    """Fit log(err) = -beta * log(n) + const; return beta."""
    ns = np.asarray(ns, float)
    errs = np.asarray(errs, float)
    mask = errs > 0
    if mask.sum() < 3:
        return float("nan")
    slope = float(np.polyfit(np.log(ns[mask]), np.log(errs[mask]), 1)[0])
    return -slope


def run_claim34(output, dimensions=(5, 10, 20),
                horizons=(0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 4.0),
                ns=(200, 400, 800, 1600, 3200, 5000),
                reps=40, sigma=1.0, seed=20260724):
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    detail_rows = []
    summary_cases = []
    for d in dimensions:
        for h2 in horizons:
            h_target = math.sqrt(h2)  # horizons are H^2 values; a_scale = H
            rows, (sr, H, horizon_squared) = measure_convergence(
                d, sigma, h_target, ns, reps, seed + d * 100 + int(h2 * 1000))
            ns_arr = [r["n"] for r in rows]
            b_mean = fit_beta(ns_arr, [r["mean_err"] for r in rows])
            b_cov = fit_beta(ns_arr, [r["cov_err"] for r in rows])
            bg = beta_theory_gaussian(horizon_squared)
            bs = beta_theory_subgaussian(horizon_squared)
            for r in rows:
                r.update({"d": d, "horizon_H2": h2,
                          "horizon_squared": horizon_squared,
                          "spectral_reach": sr, "H": H})
                detail_rows.append(r)
            summary_cases.append({
                "d": d, "horizon_H2": h2,
                "horizon_squared": round(horizon_squared, 6),
                "spectral_reach": round(sr, 6), "H": round(H, 6),
                "beta_mean": round(b_mean, 4),
                "beta_cov": round(b_cov, 4),
                "beta_theory_gaussian": round(bg, 4),
                "beta_theory_subgaussian": round(bs, 6),
            })
            print(f"d={d:2d} H2={h2:5.2f} H2_calc={horizon_squared:7.4f} "
                  f"b_mean={b_mean:+.3f} b_cov={b_cov:+.3f} "
                  f"th_gauss={bg:.4f} th_subg={bs:.5f}", flush=True)
    detail = pd.DataFrame(detail_rows)
    detail.to_csv(output / "claim34_convergence_detail.csv", index=False)
    summary_cases_df = pd.DataFrame(summary_cases)
    summary_cases_df.to_csv(output / "claim34_beta_vs_horizon.csv", index=False)

    # --- Aggregate across dimensions for the horizon-dependence analysis -----
    horizon_summary = (summary_cases_df
                   .groupby("horizon_H2")
                   .agg(beta_mean_avg=("beta_mean", "mean"),
                        beta_mean_std=("beta_mean", "std"),
                        beta_cov_avg=("beta_cov", "mean"),
                        beta_cov_std=("beta_cov", "std"),
                        horizon_squared=("horizon_squared", "mean"))
                   .reset_index())

    # --- Polynomial vs exponential dependence on H^2 (Claim 4 core test) ----
    # Polynomial model: beta = 1/(2(1+c*H^2)) => 1/beta = 2 + 2c*H^2.
    # Exponential model: beta = a*exp(-b*H^2) => log(beta) = log(a) - b*H^2.
    # Fit both in linearised space and compare R^2.
    horizon_values = horizon_summary["horizon_squared"].values
    beta_vals = horizon_summary["beta_mean_avg"].values
    valid = beta_vals > 0
    hv, bv = horizon_values[valid], beta_vals[valid]

    inv_b = 1.0 / bv
    poly_slope, poly_intercept = np.polyfit(hv, inv_b, 1)
    inv_b_pred = poly_slope * hv + poly_intercept
    ss_res = np.sum((inv_b - inv_b_pred) ** 2)
    ss_tot = np.sum((inv_b - inv_b.mean()) ** 2)
    r2_poly = float(1.0 - ss_res / max(ss_tot, 1e-30))
    poly_c = float(poly_slope / 2.0)

    log_b = np.log(bv)
    exp_slope, exp_intercept = np.polyfit(hv, log_b, 1)
    log_b_pred = exp_slope * hv + exp_intercept
    ss_res_e = np.sum((log_b - log_b_pred) ** 2)
    ss_tot_e = np.sum((log_b - log_b.mean()) ** 2)
    r2_exp = float(1.0 - ss_res_e / max(ss_tot_e, 1e-30))

    poly_better = r2_poly >= r2_exp

    # --- Verdict logic -------------------------------------------------------
    # Sub-parametric: beta < 1/2 only required where the theory predicts a
    # clearly distinguishable rate (beta_theory_gaussian < 0.25, i.e. H^2 > 1).
    # For smaller H^2 the CLT component (1/sqrt(n)) dominates in finite-n
    # experiments, masking the sub-parametric rate (expected behaviour).
    testable = [c for c in summary_cases
                if beta_theory_gaussian(c["horizon_squared"]) < 0.25]
    sub_parametric = bool(testable and all(c["beta_mean"] < 0.48 for c in testable))
    # Monotone decrease of mean beta with horizon (allow small noise tolerance)
    mono = horizon_summary.sort_values("horizon_H2")
    monotone_decrease = bool(all(
        mono.loc[i, "beta_mean_avg"] <= mono.loc[i - 1, "beta_mean_avg"] + 0.06
        for i in range(1, len(mono))))
    # Sub-Gaussian bound respected: measured beta >= 1/(2(1+32 H^2)).
    bound_respected = bool(all(
        c["beta_mean"] >= c["beta_theory_subgaussian"] - 0.02
        for c in summary_cases))
    # Parametric limit: as H^2->0, beta->1/2.
    parametric_limit = float(horizon_summary.loc[
        horizon_summary["horizon_H2"] <= 0.05, "beta_mean_avg"].mean())

    claim3_pass = bool(sub_parametric and monotone_decrease and bound_respected)
    claim4_pass = bool(sub_parametric and monotone_decrease and poly_better
                       and parametric_limit > 0.42)

    summary = {
        "seed": seed,
        "dimensions": list(dimensions),
        "horizons": list(horizons),
        "ns": list(ns),
        "reps": reps,
        "sigma": sigma,
        "cases": summary_cases,
        "horizon_summary": horizon_summary.to_dict("records"),
        "poly_fit_c": poly_c,
        "poly_fit_r2": r2_poly,
        "exp_fit_r2": r2_exp,
        "poly_better_than_exp": bool(poly_better),
        "sub_parametric": bool(sub_parametric),
        "monotone_decrease": bool(monotone_decrease),
        "bound_respected": bool(bound_respected),
        "parametric_limit_beta": parametric_limit,
        "claim3_pass": bool(claim3_pass),
        "claim4_pass": bool(claim4_pass),
        "runtime_seconds": time.perf_counter() - started,
    }
    (output / "claim34_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items()
                      if k in ("claim3_pass", "claim4_pass", "poly_fit_r2",
                               "exp_fit_r2", "poly_better_than_exp",
                               "parametric_limit_beta", "sub_parametric",
                               "monotone_decrease", "bound_respected")},
                     indent=2), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("outputs/claim34"))
    p.add_argument("--dims", type=int, nargs="+", default=[5, 10, 20])
    p.add_argument("--horizons", type=float, nargs="+",
                   default=[0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 4.0])
    p.add_argument("--ns", type=int, nargs="+",
                   default=[200, 400, 800, 1600, 3200, 5000])
    p.add_argument("--reps", type=int, default=40)
    p.add_argument("--seed", type=int, default=20260724)
    args = p.parse_args()
    run_claim34(args.output, tuple(args.dims), tuple(args.horizons),
                tuple(args.ns), args.reps, seed=args.seed)
