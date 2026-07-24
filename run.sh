#!/usr/bin/env bash
set -euo pipefail

# Environment setup (idempotent)
pip install -q uv 2>/dev/null || true
uv venv --python 3.12 .venv 2>/dev/null || true

# Install dependencies; prefer full (with BERT extras), fall back to core only
if ! uv pip install --python .venv/bin/python -e ".[bert]" 2>/dev/null; then
    echo "[run.sh] BERT extras unavailable; installing core deps only" >&2
    uv pip install --python .venv/bin/python -e .
fi

# Run all claim experiments
.venv/bin/python -m repro.run_all --output .openresearch/artifacts
