#!/usr/bin/env python3
"""Master orchestrator: run all claim experiments and produce EVAL.md.

Claims 1-2 (Theorem 4.2, Proposition 5.5 in arXiv v3): uniform / hardmax convergence.
Claims 3-4 (Theorem 5.3, Corollary D.4 in arXiv v3): transformed-distribution convergence.
Claim 5 (Section 6.2 / Appendix D.8.6): real-token convergence.

Each claim module writes its own CSV/JSON.  This script aggregates results
into EVAL.md and exits nonzero if any claim fails.
"""
from __future__ import annotations
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


def run_claim12(output):
    """Claims 1-2: uniform C(R)/sqrt(n) and logarithmic hardmax rate."""
    sys.path.insert(0, str(REPO / "repro" / "src"))
    from reproduce_full import run as run_full
    out = output / "claims12"
    run_full(out, c1_repeats=16, c2_trials=200_000)
    summary = json.loads((out / "full_summary.json").read_text())
    return summary


def run_claim34(output):
    """Claims 3-4: transformed-distribution convergence vs attention horizon."""
    sys.path.insert(0, str(REPO / "repro" / "src"))
    from claims34 import run_claim34 as _run
    summary = _run(
        output / "claims34",
        dimensions=(5, 10),
        horizons=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0),
        ns=(200, 500, 1000, 2000, 3200, 5000),
        reps=20,
        seed=20260724,
    )
    return summary


def run_claim5(output):
    """Claim 5: BERT/Wikipedia real-token convergence."""
    try:
        import torch  # noqa: F401
        from transformers import AutoModel  # noqa: F401
    except ImportError:
        return {"status": "skipped", "reason": "torch/transformers not installed"}
    sys.path.insert(0, str(REPO / "repro" / "src"))
    from claim5_bert import run_claim5 as _run
    summary = _run(
        output / "claim5",
        n_max=50000,
        n_ref=10000,
        layers=(0, 3, 6, 9, 11),
        head=0,
        horizons=(0.5, 1.0, 2.0),
        ns=(500, 1000, 2000, 4000),
        reps=10,
        seed=20260724,
    )
    return summary


def write_eval(output, c12, c34, c5, runtime):
    lines = [
        "# EVAL — Token Sample Complexity of Attention (K5blb595KX)",
        "",
        f"**Total runtime:** {runtime:.1f}s",
        "",
        "## Claim-by-claim results",
        "",
        "| Claim | Statement | Status | Key metric |",
        "|-------|-----------|--------|------------|",
    ]
    # Claim 1
    c1_ok = c12.get("claim_1_pass", False)
    c1 = c12.get("claim_1", {})
    lines.append(
        f"| 1 | Theorem 4.2: uniform C(R)/√n | "
        f"{'VERIFIED' if c1_ok else 'FAILED'} | "
        f"median slope {c1.get('median_slope', '?'):.4f} |")
    # Claim 2
    c2_ok = c12.get("claim_2_pass", False)
    c2 = c12.get("claim_2", {})
    lines.append(
        f"| 2 | Prop 5.5: logarithmic hardmax | "
        f"{'VERIFIED' if c2_ok else 'FAILED'} | "
        f"E|f| slope {c2.get('gaussian_mean_abs_loglog_slope', '?'):.4f} "
        f"(theory -0.5) |")
    # Claim 3
    c3_ok = c34.get("claim3_pass", False)
    lines.append(
        f"| 3 | Theorem 5.3: n^{{-1/(2(1+32H²))}} | "
        f"{'PASS — report-only' if c3_ok else 'FAILED'} | "
        f"sub-parametric={c34.get('sub_parametric')}, "
        f"monotone={c34.get('monotone_decrease')}, "
        f"bound_respected={c34.get('bound_respected')} |")
    # Claim 4
    c4_ok = c34.get("claim4_pass", False)
    lines.append(
        f"| 4 | Corollary D.4: mean, poly(H²) | "
        f"{'PASS — report-only' if c4_ok else 'FAILED'} | "
        f"poly R²={c34.get('poly_fit_r2', 0):.3f} vs "
        f"exp R²={c34.get('exp_fit_r2', 0):.3f}, "
        f"parametric_limit={c34.get('parametric_limit_beta', 0):.3f} |")
    # Claim 5
    if c5.get("status") == "skipped":
        lines.append(
            f"| 5 | Section 6.2 / Appendix D.8.6: real-token rate | SKIPPED | {c5.get('reason', '')} |")
    else:
        c5_ok = c5.get("claim5_pass", False)
        lines.append(
            f"| 5 | Section 6.2 / Appendix D.8.6: real-token rate | "
            f"{'PASS — rerun candidate' if c5_ok else 'FAILED'} | "
            f"{c5.get('n_sub_parametric', 0)}/{c5.get('n_total', 0)} configs "
            f"sub-parametric |")

    lines.extend(["", "## Detailed results", ""])
    lines.append("See CSV/JSON files in this directory for raw data.")
    (output / "EVAL.md").write_text("\n".join(lines) + "\n")


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".openresearch/artifacts")
    if isinstance(output, str):
        output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results = {}

    print("=" * 60, flush=True)
    print("Claims 1-2: uniform + hardmax convergence", flush=True)
    print("=" * 60, flush=True)
    try:
        c12 = run_claim12(output)
        results["c12"] = c12
    except Exception as exc:
        print(f"Claims 1-2 FAILED: {exc}", flush=True)
        traceback.print_exc()
        c12 = {"claim_1_pass": False, "claim_2_pass": False, "error": str(exc)}
        results["c12"] = c12

    print("\n" + "=" * 60, flush=True)
    print("Claims 3-4: transformed-distribution convergence", flush=True)
    print("=" * 60, flush=True)
    try:
        c34 = run_claim34(output)
        results["c34"] = c34
    except Exception as exc:
        print(f"Claims 3-4 FAILED: {exc}", flush=True)
        traceback.print_exc()
        c34 = {"claim3_pass": False, "claim4_pass": False, "error": str(exc)}
        results["c34"] = c34

    print("\n" + "=" * 60, flush=True)
    print("Claim 5: BERT/Wikipedia", flush=True)
    print("=" * 60, flush=True)
    try:
        c5 = run_claim5(output)
        results["c5"] = c5
    except Exception as exc:
        print(f"Claim 5 FAILED: {exc}", flush=True)
        traceback.print_exc()
        c5 = {"claim5_pass": False, "error": str(exc)}
        results["c5"] = c5

    runtime = time.perf_counter() - t0
    write_eval(output, results.get("c12", {}), results.get("c34", {}),
               results.get("c5", {}), runtime)

    # Exit nonzero if any critical claim fails
    all_pass = (
        results.get("c12", {}).get("claim_1_pass", False) and
        results.get("c12", {}).get("claim_2_pass", False) and
        results.get("c34", {}).get("claim3_pass", False) and
        results.get("c34", {}).get("claim4_pass", False)
    )
    if results.get("c5", {}).get("status") != "skipped":
        all_pass = all_pass and results.get("c5", {}).get("claim5_pass", False)

    print(f"\n{'ALL PASS' if all_pass else 'SOME FAILED'} "
          f"(runtime {runtime:.1f}s)", flush=True)
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
