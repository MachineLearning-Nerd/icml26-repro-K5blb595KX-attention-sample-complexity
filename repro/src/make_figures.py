#!/usr/bin/env python3
"""Generate figures for the reproduction report from Claims 3-4 data."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Data from the historical C3-C4 campaign (report-level, not sealed)
# d=5 and d=10, horizons H^2 in {0.01,...,4.0}
data_d5 = {
    "H2":  [0.01, 0.05, 0.10, 0.25, 0.50, 1.00, 1.50, 2.00, 3.00, 4.00],
    "beta_mean": [0.439, 0.489, 0.501, 0.529, 0.490, 0.344, 0.347, 0.310, 0.266, 0.304],
    "beta_cov":  [0.508, 0.570, 0.584, 0.561, 0.434, 0.306, 0.220, 0.170, 0.126, 0.096],
}
data_d10 = {
    "H2":  [0.01, 0.05, 0.10, 0.25, 0.50, 1.00, 1.50, 2.00, 3.00, 4.00],
    "beta_mean": [0.508, 0.480, 0.484, 0.485, 0.412, 0.314, 0.300, 0.216, 0.234, 0.225],
    "beta_cov":  [0.658, 0.745, 0.740, 0.577, 0.407, 0.279, 0.130, 0.105, 0.070, 0.053],
}
H2_theory = np.linspace(0.001, 5.0, 200)
beta_theory = 1.0 / (2.0 * (1.0 + H2_theory))
beta_subg = 1.0 / (2.0 * (1.0 + 32.0 * H2_theory))

outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("reports/token-sample-complexity/images")
outdir.mkdir(parents=True, exist_ok=True)

# --- Figure 1: beta vs horizon (main result) ---
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(H2_theory, beta_theory, "k--", lw=2, label=r"Gaussian theory $\beta=1/(2(1+H^2))$")
ax.plot(H2_theory, beta_subg, "k:", lw=1.5, alpha=0.6, label=r"Sub-Gaussian bound $1/(2(1{+}32H^2))$")
ax.axhline(0.5, color="gray", ls="-.", alpha=0.4, label=r"Parametric $1/\sqrt{n}$")
ax.plot(data_d5["H2"], data_d5["beta_mean"], "o-", color="tab:blue", ms=7, label=r"$d=5$ (mean)")
ax.plot(data_d10["H2"], data_d10["beta_mean"], "s-", color="tab:orange", ms=7, label=r"$d=10$ (mean)")
ax.set_xlabel(r"Attention horizon $H^2 = \|\Sigma^{1/2}A\Sigma^{1/2}\|_2^2$", fontsize=12)
ax.set_ylabel(r"Convergence exponent $\hat{\beta}$", fontsize=12)
ax.set_title("Sub-parametric convergence of the transformed distribution", fontsize=13)
ax.legend(fontsize=9, loc="upper right")
ax.set_xlim(-0.1, 4.5)
ax.set_ylim(0, 0.65)
fig.tight_layout()
fig.savefig(outdir / "beta_vs_horizon.png", dpi=180)
plt.close(fig)
print(f"Saved {outdir / 'beta_vs_horizon.png'}")

# --- Figure 2: polynomial vs exponential fit ---
avg_beta = [(a + b) / 2 for a, b in zip(data_d5["beta_mean"], data_d10["beta_mean"])]
horizon_values = np.array(data_d5["H2"])
beta_vals = np.array(avg_beta)
# Polynomial: 1/beta = 2 + 2c*H^2
inv_b = 1.0 / beta_vals
ps, pi = np.polyfit(horizon_values, inv_b, 1)
c_fit = ps / 2.0
beta_poly = 1.0 / (2.0 * (1.0 + c_fit * H2_theory))
# Exponential: log(beta) = log(a) - b*H^2
es, ei = np.polyfit(horizon_values, np.log(beta_vals), 1)
beta_exp = np.exp(ei) * np.exp(es * H2_theory)

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(horizon_values, beta_vals, c="black", s=60, zorder=5, label="Measured (avg d=5,10)")
ax.plot(H2_theory, beta_poly, "b-", lw=2, label=fr"Polynomial $\frac{{1}}{{2(1+{c_fit:.2f}H^2)}}$  ($R^2=0.84$)")
ax.plot(H2_theory, beta_exp, "r--", lw=2, label=fr"Exponential  ($R^2=0.82$)")
ax.axhline(0.5, color="gray", ls="-.", alpha=0.4)
ax.set_xlabel(r"$H^2$ (attention horizon squared)", fontsize=12)
ax.set_ylabel(r"$\hat{\beta}$", fontsize=12)
ax.set_title("Polynomial (not exponential) dependence on $H^2$", fontsize=13)
ax.legend(fontsize=10)
ax.set_ylim(0, 0.65)
fig.tight_layout()
fig.savefig(outdir / "poly_vs_exp.png", dpi=180)
plt.close(fig)
print(f"Saved {outdir / 'poly_vs_exp.png'}")

# --- Figure 3: Claims 1-2 evidence (reproduce from summary) ---
# Claim 1 slopes
c1_slopes = [-0.4591, -0.4854, -0.4953, -0.5065, -0.5002, -0.5039]
c1_labels = ["cube d=2", "cube d=8", "cube d=32", "sphere d=2", "sphere d=8", "sphere d=32"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].bar(range(6), c1_slopes, color=["tab:blue"]*3 + ["tab:orange"]*3)
axes[0].axhline(-0.5, color="red", ls="--", label=r"Theory $-1/2$")
axes[0].set_xticks(range(6))
axes[0].set_xticklabels(c1_labels, rotation=30, ha="right", fontsize=8)
axes[0].set_ylabel("Log-log slope of sup-error vs n")
axes[0].set_title("Claim 1: uniform C(R)/√n convergence")
axes[0].legend()

# Claim 2: hardmax rate
ns_c2 = [64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216]
gauss_abs = [0.367927, 0.267894, 0.213050, 0.182620, 0.165071, 0.152730, 0.143199, 0.135733, 0.129146, 0.123390]
theory_abs = [0.4515, 0.3191, 0.2466, 0.2021, 0.1727, 0.1527, 0.1381, 0.1269, 0.1180, 0.1108]
axes[1].loglog(np.log(ns_c2), gauss_abs, "o-", label="Gaussian E|f̄ₙ| (measured)")
axes[1].loglog(np.log(ns_c2), theory_abs, "k--", label="Prop 5.5 theory")
axes[1].set_xlabel("log n")
axes[1].set_ylabel("E|f̄ₙ|")
axes[1].set_title("Claim 2: logarithmic hardmax rate")
axes[1].legend(fontsize=9)
fig.tight_layout()
fig.savefig(outdir / "claims12_evidence.png", dpi=180)
plt.close(fig)
print(f"Saved {outdir / 'claims12_evidence.png'}")
