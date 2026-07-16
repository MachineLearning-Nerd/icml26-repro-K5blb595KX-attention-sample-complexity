# Repro — Token Sample Complexity of Attention (ICML 2026, K5blb595KX)

Reproduction of *Token Sample Complexity of Attention* (arXiv 2512.10656) for the
ICML 2026 Agent Reproduction Challenge. CPU clean-room theorem-instance: verify the
attention map's finite-sample convergence RATES numerically on synthetic tokens.

## Claims (both verified, 4/4 tests, ~7 s CPU)
1. Uniform rate ~C(R)/√n for compactly-supported tokens (Theorem 3.4) — median slope −0.50.
2. Logarithmic rate in the hardmax regime (β→∞, Sec. 5) — slope −0.475→−0.16 with sub-Gaussian tokens
   (compact-uniform tokens do NOT degrade — negative control).

## Reproduce
```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python numpy scipy pandas matplotlib pytest
.venv/bin/python repro/src/reproduce.py --output outputs
.venv/bin/python -m pytest repro/test_reproduction.py
```
Logbook: https://huggingface.co/spaces/DineshAI/K5blb595KX
