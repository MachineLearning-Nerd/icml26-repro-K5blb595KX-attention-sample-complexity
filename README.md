# Repro — Token Sample Complexity of Attention (ICML 2026, K5blb595KX)

Reproduction of *Token Sample Complexity of Attention* (arXiv 2512.10656) for the
ICML 2026 Agent Reproduction Challenge. CPU clean-room theorem-instance: verify the
attention map's finite-sample convergence RATES numerically on synthetic tokens.

## Claims (both verified non-toy; 7/7 tests; 10.5 s CPU)

1. Uniform rate ~C(R)/√n for compactly-supported tokens: two compact laws with analytic
   population maps in d=2,8,32 give six slopes from −0.5065 to −0.4591 (median −0.4978).
2. Exact Proposition 5.5 hardmax asymptotics: n through 2²⁴ with 200,000 trials/n gives
   log-rate exponents −0.524 and −1.018 (theory −1/2 and −1), with constants within 3.6%.
   The executed compact-uniform control instead gives polynomial n⁻⁰·⁵⁰⁰⁷.

## Reproduce
```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python numpy scipy pandas matplotlib pytest
.venv/bin/python repro/src/reproduce.py --output outputs
.venv/bin/python repro/src/reproduce_full.py --output outputs/full
.venv/bin/python -m pytest repro/test_reproduction.py
```
Logbook: https://huggingface.co/spaces/DineshAI/K5blb595KX
