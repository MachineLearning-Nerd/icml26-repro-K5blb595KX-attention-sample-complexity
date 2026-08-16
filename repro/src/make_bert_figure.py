#!/usr/bin/env python3
"""Generate the historical BERT figure for Claim 5."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("reports/token-sample-complexity/images")

# Legacy values from historical run 3fdc6a96; current C5 is blocked.
layers = [0, 3, 6, 9, 11]
data = {
    0:  {"h": [0.5, 1.0, 2.0], "beta": [0.471, 0.433, 0.432], "psi": [0.878, 3.510, 14.042]},
    3:  {"h": [0.5, 1.0, 2.0], "beta": [0.479, 0.475, 0.374], "psi": [2.545, 10.182, 40.726]},
    6:  {"h": [0.5, 1.0, 2.0], "beta": [0.477, 0.435, 0.474], "psi": [0.480, 1.920, 7.678]},
    9:  {"h": [0.5, 1.0, 2.0], "beta": [0.475, 0.468, 0.483], "psi": [0.563, 2.252, 9.006]},
    11: {"h": [0.5, 1.0, 2.0], "beta": [0.460, 0.469, 0.461], "psi": [0.426, 1.702, 6.809]},
}

fig, ax = plt.subplots(figsize=(7, 5))
colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(layers)))
for layer, color in zip(layers, colors):
    ax.plot(data[layer]["psi"], data[layer]["beta"], "o-", color=color, ms=7,
            label=f"Layer {layer}")

ax.axhline(0.5, color="gray", ls="-.", lw=1.5, label=r"Parametric $1/\sqrt{n}$")
psi_theory = np.logspace(-0.5, 1.7, 200)
ax.plot(psi_theory, 1.0 / (2.0 * (1.0 + psi_theory)), "k--", lw=2,
        label=r"Theory $\frac{1}{2(1+\Psi)}$")
ax.set_xscale("log")
ax.set_xlabel(r"Legacy $\Psi$ (historical horizon proxy)", fontsize=12)
ax.set_ylabel(r"Convergence exponent $\hat{\beta}$", fontsize=12)
ax.set_title("Historical BERT check (legacy horizon; rerun required)", fontsize=13)
ax.legend(fontsize=9, ncol=2, loc="upper right")
ax.set_ylim(0.3, 0.55)
ax.set_xlim(0.3, 50)
fig.tight_layout()
fig.savefig(outdir / "bert_convergence.png", dpi=180)
plt.close(fig)
print(f"Saved {outdir / 'bert_convergence.png'}")
