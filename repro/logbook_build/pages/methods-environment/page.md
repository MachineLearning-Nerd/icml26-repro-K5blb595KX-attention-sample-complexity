# Methods & environment

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_methods-environment_0000", "created_at": "2026-07-25T10:00:00+00:00", "title": "Environment and reproduction"}
-->

**Environment**: Python 3.12, uv-managed. Dependencies in `pyproject.toml` + `uv.lock`.
Core: numpy, scipy, pandas, matplotlib. BERT: torch, transformers, datasets.

**Compute**: Hugging Face cpu-upgrade (8 vCPU, 16 GB RAM). No GPU used.

**Run command** (fixed across all experiment nodes):
```bash
bash run.sh
```

**Full reproduction**:
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[bert]"
bash run.sh  # runs all 5 claims, writes EVAL.md
```

**Deterministic seed**: 20260724.

**Runtime**: Claims 1-2 ~44s, Claims 3-4 ~35min, Claim 5 ~25min. Total ~86min.


