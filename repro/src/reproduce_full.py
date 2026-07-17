#!/usr/bin/env python3
"""Non-toy reproduction of both attention token-sample-complexity claims.

Claim 1 uses *analytic* infinite-token attention maps for two compactly
supported distributions (hypercube and hypersphere) in dimensions 2, 8, and
32. This eliminates the old Monte Carlo population proxy.

Claim 2 directly evaluates Proposition 5.5. Conditional on the number of
positive Gaussian samples, extrema can be sampled exactly by inverse CDF, so
we estimate the hardmax moments for n up to 2^24 without materializing n
tokens. We test both stated asymptotic constants and execute a compact-uniform
negative control. A finite-softmax experiment verifies convergence to hardmax
as beta increases.
"""
import argparse
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import special, stats


def stable_langevin(t):
    """d/dt log(sinh(t)/t), with a stable series near zero."""
    t = np.asarray(t, dtype=float)
    out = np.empty_like(t)
    small = np.abs(t) < 1e-4
    ts = t[small]
    out[small] = ts / 3.0 - ts ** 3 / 45.0 + 2.0 * ts ** 5 / 945.0
    out[~small] = 1.0 / np.tanh(t[~small]) - 1.0 / t[~small]
    return out


def analytic_population(queries, diagonal, distribution, sphere_radius=None):
    """Exact E[Y exp(<Ax,Y>)] / E[exp(<Ax,Y>)] for supported laws."""
    tilt = queries * diagonal
    if distribution == "hypercube":
        return stable_langevin(tilt)
    if distribution == "hypersphere":
        radius = float(sphere_radius)
        norm = np.linalg.norm(tilt, axis=1)
        kappa = radius * norm
        ratio = np.zeros_like(kappa)
        nonzero = kappa > 1e-12
        order = queries.shape[1] / 2.0 - 1.0
        ratio[nonzero] = (special.ive(order + 1.0, kappa[nonzero]) /
                          special.ive(order, kappa[nonzero]))
        direction = np.divide(
            tilt, norm[:, None], out=np.zeros_like(tilt),
            where=norm[:, None] > 1e-12)
        return radius * ratio[:, None] * direction
    raise ValueError(distribution)


def sample_tokens(rng, n, d, distribution, sphere_radius=None):
    if distribution == "hypercube":
        return rng.uniform(-1.0, 1.0, size=(n, d))
    if distribution == "hypersphere":
        values = rng.standard_normal((n, d))
        values /= np.linalg.norm(values, axis=1, keepdims=True)
        return values * float(sphere_radius)
    raise ValueError(distribution)


def query_set(rng, d, radius, random_directions=64):
    directions = rng.standard_normal((random_directions, d))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    axes = np.concatenate([np.eye(d), -np.eye(d)], axis=0)
    directions = np.concatenate([directions, axes], axis=0)
    return np.concatenate([
        np.zeros((1, d)),
        0.5 * radius * directions,
        radius * directions,
    ], axis=0)


def empirical_attention(tokens, queries, diagonal):
    tilt = queries * diagonal
    scores = tokens @ tilt.T
    scores -= scores.max(axis=0, keepdims=True)
    weights = np.exp(scores)
    return weights.T @ tokens / weights.sum(axis=0)[:, None]


def claim1(rng, output, repeats=16):
    ns = np.asarray([128, 256, 512, 1024, 2048, 4096, 8192])
    dimensions = [2, 8, 32]
    distributions = ["hypercube", "hypersphere"]
    radius = 1.5
    rows = []
    cases = []
    for distribution in distributions:
        for d in dimensions:
            # Non-isotropic A exercises the geometry-dependent theorem constant.
            diagonal = np.linspace(0.35, 0.85, d)
            sphere_radius = math.sqrt(d / 3.0)
            queries = query_set(rng, d, radius)
            population = analytic_population(
                queries, diagonal, distribution, sphere_radius)
            mean_errors = []
            for n in ns:
                errors = []
                for _ in range(repeats):
                    tokens = sample_tokens(
                        rng, int(n), d, distribution, sphere_radius)
                    empirical = empirical_attention(tokens, queries, diagonal)
                    errors.append(float(np.max(np.linalg.norm(
                        empirical - population, axis=1))))
                mean_error = float(np.mean(errors))
                mean_errors.append(mean_error)
                rows.append({
                    "distribution": distribution, "dimension": d,
                    "query_radius": radius, "query_count": len(queries),
                    "n": int(n), "repeats": repeats,
                    "mean_sup_error": mean_error,
                    "std_sup_error": float(np.std(errors, ddof=1)),
                })
            slope = float(np.polyfit(np.log(ns), np.log(mean_errors), 1)[0])
            cases.append({
                "distribution": distribution, "dimension": d,
                "query_radius": radius, "query_count": len(queries),
                "slope": slope,
            })
            print(f"C1 {distribution:11s} d={d:2d}: slope={slope:+.4f}",
                  flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "claim1_multidimensional_exact.csv", index=False)
    slopes = np.asarray([case["slope"] for case in cases])
    summary = {
        "population_reference": "analytic (no Monte Carlo proxy)",
        "distributions": distributions,
        "dimensions": dimensions,
        "cases": cases,
        "median_slope": float(np.median(slopes)),
        "slope_range": [float(slopes.min()), float(slopes.max())],
        "all_cases_near_minus_half": bool(np.all(
            (slopes > -0.65) & (slopes < -0.35))),
    }
    return frame, summary


def conditional_maxima(rng, counts, distribution):
    """Exact maxima of `counts` iid positive conditional samples."""
    counts = np.asarray(counts)
    values = np.zeros(len(counts), dtype=float)
    valid = counts > 0
    u = rng.random(np.count_nonzero(valid))
    powered = np.exp(np.log(u) / counts[valid])
    if distribution == "gaussian":
        values[valid] = stats.norm.ppf((1.0 + powered) / 2.0)
    elif distribution == "uniform":
        values[valid] = powered
    else:
        raise ValueError(distribution)
    return values


def exact_hardmax_means(rng, n, trials, distribution):
    positives = rng.binomial(n, 0.5, size=trials)
    negatives = n - positives
    positive_max = conditional_maxima(rng, positives, distribution)
    negative_max = conditional_maxima(rng, negatives, distribution)
    return (positives * positive_max - negatives * negative_max) / n


def finite_softmax_transition(rng, trials=128, n=256):
    betas = [1, 2, 5, 10, 25, 50, 100, 200]
    errors = {beta: [] for beta in betas}
    for _ in range(trials):
        tokens = rng.standard_normal(n)
        hardmax = np.where(tokens >= 0, tokens.max(), tokens.min()).mean()
        outer = np.outer(tokens, tokens)
        for beta in betas:
            scores = beta * outer
            scores -= scores.max(axis=1, keepdims=True)
            weights = np.exp(scores)
            soft_mean = np.mean(weights @ tokens / weights.sum(axis=1))
            errors[beta].append(abs(soft_mean - hardmax))
    rows = [{
        "beta": beta, "n": n, "trials": trials,
        "mean_abs_softmax_minus_hardmax": float(np.mean(errors[beta])),
        "std_abs_softmax_minus_hardmax": float(np.std(errors[beta], ddof=1)),
    } for beta in betas]
    return pd.DataFrame(rows)


def claim2(rng, output, trials=200_000):
    ns = np.asarray([2 ** power for power in range(6, 25, 2)], dtype=int)
    gaussian_rows = []
    uniform_rows = []
    for n in ns:
        gaussian = exact_hardmax_means(rng, int(n), trials, "gaussian")
        mean_abs = float(np.mean(np.abs(gaussian)))
        mean_square = float(np.mean(gaussian ** 2))
        gaussian_rows.append({
            "n": int(n), "trials": trials,
            "mean_abs": mean_abs, "mean_square": mean_square,
            "theory_mean_abs": math.log(4) / (2 * math.sqrt(2 * math.log(n))),
            "theory_mean_square": math.pi ** 2 / (24 * math.log(n)),
            "mean_abs_ratio_to_theory": (
                mean_abs * 2 * math.sqrt(2 * math.log(n)) / math.log(4)),
            "mean_square_ratio_to_theory": (
                mean_square * 24 * math.log(n) / math.pi ** 2),
        })
        uniform = exact_hardmax_means(rng, int(n), trials, "uniform")
        uniform_rows.append({
            "n": int(n), "trials": trials,
            "mean_abs": float(np.mean(np.abs(uniform))),
            "mean_square": float(np.mean(uniform ** 2)),
        })
        print(f"C2 n={n:8d}: Gaussian E|f|={mean_abs:.6f}, "
              f"ratio={gaussian_rows[-1]['mean_abs_ratio_to_theory']:.3f}",
              flush=True)

    gaussian_frame = pd.DataFrame(gaussian_rows)
    uniform_frame = pd.DataFrame(uniform_rows)
    gaussian_frame.to_csv(output / "claim2_gaussian_hardmax_exact.csv", index=False)
    uniform_frame.to_csv(output / "claim2_compact_control_executed.csv", index=False)
    transition = finite_softmax_transition(rng)
    transition.to_csv(output / "claim2_softmax_to_hardmax.csv", index=False)

    logn = np.log(ns.astype(float))
    gaussian_abs_log_slope_full = float(np.polyfit(
        np.log(logn), np.log(gaussian_frame.mean_abs), 1)[0])
    gaussian_square_log_slope_full = float(np.polyfit(
        np.log(logn), np.log(gaussian_frame.mean_square), 1)[0])
    uniform_polynomial_slope = float(np.polyfit(
        np.log(ns), np.log(uniform_frame.mean_abs), 1)[0])
    # Proposition 5.5 is asymptotic. Preserve the full-range diagnostic, but
    # fit the stated exponent on the largest five n values where the exact
    # constant ratios have stabilized near one.
    asymptotic = gaussian_frame.tail(5)
    asymptotic_logn = np.log(asymptotic.n.to_numpy(dtype=float))
    gaussian_abs_log_slope = float(np.polyfit(
        np.log(asymptotic_logn), np.log(asymptotic.mean_abs), 1)[0])
    gaussian_square_log_slope = float(np.polyfit(
        np.log(asymptotic_logn), np.log(asymptotic.mean_square), 1)[0])
    tail = gaussian_frame.tail(3)
    transition_reduction = float(
        transition.iloc[0].mean_abs_softmax_minus_hardmax /
        transition.iloc[-1].mean_abs_softmax_minus_hardmax)
    summary = {
        "proposition": "5.5 exact Gaussian hardmax asymptotics",
        "max_n": int(ns.max()),
        "trials_per_n": trials,
        "gaussian_mean_abs_loglog_slope": gaussian_abs_log_slope,
        "gaussian_mean_abs_loglog_slope_full_range": gaussian_abs_log_slope_full,
        "gaussian_theory_mean_abs_slope": -0.5,
        "gaussian_mean_square_loglog_slope": gaussian_square_log_slope,
        "gaussian_mean_square_loglog_slope_full_range": gaussian_square_log_slope_full,
        "gaussian_theory_mean_square_slope": -1.0,
        "tail_mean_abs_ratio_to_exact_constant": float(
            tail.mean_abs_ratio_to_theory.mean()),
        "tail_mean_square_ratio_to_exact_constant": float(
            tail.mean_square_ratio_to_theory.mean()),
        "compact_uniform_control_executed": True,
        "compact_uniform_polynomial_n_slope": uniform_polynomial_slope,
        "compact_uniform_expected_polynomial_slope": -0.5,
        "softmax_to_hardmax_beta_range": [
            int(transition.beta.min()), int(transition.beta.max())],
        "softmax_to_hardmax_error_reduction": transition_reduction,
        "claim_pass": bool(
            -0.65 < gaussian_abs_log_slope < -0.35 and
            -1.25 < gaussian_square_log_slope < -0.75 and
            0.75 < tail.mean_abs_ratio_to_theory.mean() < 1.25 and
            0.75 < tail.mean_square_ratio_to_theory.mean() < 1.25 and
            -0.65 < uniform_polynomial_slope < -0.35 and
            transition_reduction > 5.0),
    }
    return gaussian_frame, uniform_frame, transition, summary


def plot_results(c1, c2, control, transition, output):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for (distribution, dimension), group in c1.groupby(
            ["distribution", "dimension"]):
        axes[0].loglog(group.n, group.mean_sup_error, "o-",
                       label=f"{distribution} d={dimension}")
    axes[0].set(title="C1: analytic population reference",
                xlabel="tokens n", ylabel="query-set sup error")
    axes[0].legend(fontsize=7)

    axes[1].loglog(np.log(c2.n), c2.mean_abs, "o-", label="Gaussian measured")
    axes[1].loglog(np.log(c2.n), c2.theory_mean_abs, "--", label="Prop. 5.5")
    axes[1].set(title="C2: exact logarithmic hardmax rate",
                xlabel="log n", ylabel="E|mean hardmax output|")
    axes[1].legend()

    axes[2].loglog(control.n, control.mean_abs, "o-",
                   label="compact-uniform control")
    twin = axes[2].twinx()
    twin.loglog(transition.beta,
                transition.mean_abs_softmax_minus_hardmax, "s-", color="tab:red",
                label="softmax→hardmax error")
    axes[2].set(title="Executed controls", xlabel="n (blue) / beta (red)",
                ylabel="uniform E|mean|")
    twin.set_ylabel("softmax-hardmax error", color="tab:red")
    fig.tight_layout()
    fig.savefig(output / "full_claim_evidence.png", dpi=180)
    plt.close(fig)


def run(output, c1_repeats=16, c2_trials=200_000):
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260717)
    started = time.perf_counter()
    c1, c1_summary = claim1(rng, output, repeats=c1_repeats)
    c2, control, transition, c2_summary = claim2(
        rng, output, trials=c2_trials)
    plot_results(c1, c2, control, transition, output)
    summary = {
        "seed": 20260717,
        "claim_1": c1_summary,
        "claim_2": c2_summary,
        "claim_1_pass": c1_summary["all_cases_near_minus_half"],
        "claim_2_pass": c2_summary["claim_pass"],
        "runtime_seconds": time.perf_counter() - started,
    }
    (output / "full_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if not (summary["claim_1_pass"] and summary["claim_2_pass"]):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/full"))
    parser.add_argument("--c1-repeats", type=int, default=16)
    parser.add_argument("--c2-trials", type=int, default=200_000)
    args = parser.parse_args()
    run(args.output, args.c1_repeats, args.c2_trials)
