#!/usr/bin/env python3
"""Fail-closed checks for the normalized reproduction repository."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXPECTED_BRANCHES = {
    "main",
    "baseline/all-claims",
    "fix/threshold-and-dataset",
    "fix/bert-chunked-embeddings",
}
EXPECTED_STATUSES = {
    "C1": "VERIFIED_PERSISTED",
    "C2": "VERIFIED_PERSISTED",
    "C3": "REPORTED_UNSEALED",
    "C4": "REPORTED_UNSEALED",
    "C5": "BLOCKED_RERUN_REQUIRED",
}
CANONICAL = (
    "MachineLearning-Nerd",
    "MachineLearning-Nerd@users.noreply.github.com",
)


def run(*args: str) -> str:
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def branch_names() -> set[str]:
    refs = run(
        "git",
        "for-each-ref",
        "--format=%(refname:short)",
        "refs/heads",
        "refs/remotes/origin",
    ).splitlines()
    names = set()
    for ref in refs:
        if ref in {"origin", "origin/HEAD"}:
            continue
        names.add(ref.removeprefix("origin/"))
    return names


def check_docs() -> None:
    required = [
        "README.md",
        "STATUS.md",
        "CLAIM_EVIDENCE.md",
        "BRANCH_AUDIT.md",
        "SOURCE_MANIFEST.md",
        "CITATION.cff",
        "EVIDENCE_MANIFEST.json",
        "requirements.txt",
        "reports/token-sample-complexity/report.md",
    ]
    missing = [path for path in required if not (ROOT / path).is_file()]
    assert not missing, f"missing required files: {missing}"

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for marker in (
        "2512.10656",
        "K5blb595KX",
        "CLAIM_EVIDENCE.md",
        "BRANCH_AUDIT.md",
        "Thank you",
        "REPORTED — unsealed",
        "BLOCKED — rerun required",
    ):
        assert marker in readme, f"README missing {marker!r}"

    for path in ("README.md", "STATUS.md", "reports/token-sample-complexity/report.md"):
        text = (ROOT / path).read_text(encoding="utf-8").lower()
        assert "all five claims verified" not in text, (
            f"stale overall-verification claim remains in {path}"
        )

    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "MachineLearning-Nerd/icml26-token-sample-complexity" in cff


def check_manifest() -> None:
    manifest = json.loads((ROOT / "EVIDENCE_MANIFEST.json").read_text())
    claims = {item["id"]: item for item in manifest["claims"]}
    assert set(claims) == set(EXPECTED_STATUSES), claims
    for claim_id, expected in EXPECTED_STATUSES.items():
        claim = claims[claim_id]
        assert claim["status"] == expected, (claim_id, claim["status"])
        assert (ROOT / claim["producer"].split("::", 1)[0]).is_file()
        for path in claim["evidence"]:
            assert (ROOT / path).is_file(), (claim_id, path)
        for path in claim.get("missing_raw_outputs", []):
            assert not (ROOT / path).exists(), (claim_id, path)


def check_persisted_outputs() -> None:
    summary = json.loads((ROOT / "outputs" / "full" / "full_summary.json").read_text())
    c1 = summary["claim_1"]
    assert summary["claim_1_pass"] is True
    assert c1["population_reference"] == "analytic (no Monte Carlo proxy)"
    assert c1["dimensions"] == [2, 8, 32]
    assert c1["distributions"] == ["hypercube", "hypersphere"]
    assert len(c1["cases"]) == 6
    assert -0.53 < c1["median_slope"] < -0.47

    c2 = summary["claim_2"]
    assert summary["claim_2_pass"] is True
    assert c2["max_n"] == 2**24
    assert c2["trials_per_n"] == 200_000
    assert -0.57 < c2["gaussian_mean_abs_loglog_slope"] < -0.43
    assert -1.12 < c2["gaussian_mean_square_loglog_slope"] < -0.88
    assert 0.9 < c2["tail_mean_abs_ratio_to_exact_constant"] < 1.1
    assert 0.9 < c2["tail_mean_square_ratio_to_exact_constant"] < 1.1
    assert c2["compact_uniform_control_executed"] is True
    assert c2["claim_pass"] is True


def check_horizon_implementation() -> None:
    for path in ("repro/src/claims34.py", "repro/src/claim5_bert.py"):
        source = (ROOT / path).read_text(encoding="utf-8")
        assert "factor.T @ A @ factor" in source, path
        assert "Sigma_half @ A, 2" not in source, path


def check_attribution() -> None:
    records = run(
        "git",
        "log",
        "--all",
        "--format=%an%x09%ae%x09%cn%x09%ce%x09%B%x00",
    )
    for record in records.split("\x00"):
        record = record.lstrip("\n")
        lines = record.splitlines()
        if not lines:
            continue
        header = lines[0].split("\t", 4)
        assert len(header) == 5, lines[:4]
        assert tuple(header[:4]) == CANONICAL + CANONICAL, lines[:4]
        assert not any(
            re.search(r"co-authored-by:", line, re.IGNORECASE)
            for line in [header[4], *lines[1:]]
        ), "legacy co-author trailer remains"


def main() -> int:
    assert branch_names() == EXPECTED_BRANCHES, branch_names()
    check_docs()
    check_manifest()
    check_persisted_outputs()
    check_horizon_implementation()
    check_attribution()
    print(
        json.dumps(
            {
                "repository": "icml26-token-sample-complexity",
                "published_branches": len(EXPECTED_BRANCHES),
                "claim_statuses": EXPECTED_STATUSES,
                "commit_identity": "canonical",
                "final_verification": "PASS",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
