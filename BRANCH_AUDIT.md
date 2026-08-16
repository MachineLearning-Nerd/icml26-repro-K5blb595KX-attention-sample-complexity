# Branch audit

The source repository used `master` plus three `orx/*` experiment branches.
The cleaned collection keeps the experiment history but gives every published
branch a purpose-oriented name.

## Final branch map

| Final branch | Former branch | Responsibility |
|---|---|---|
| `main` | `master` | Paper-first default branch. It contains the winning BERT-chunking state, persisted C1/C2 evidence, the claim audit, and the normalized documentation. |
| `baseline/all-claims` | `orx/all-claims-1-5-reproduction` | First all-claims attempt plus the editable-install build system. Its historical notes record C1/C2 passing, a too-strict C3/C4 gate, and a BERT dataset URI failure. |
| `fix/threshold-and-dataset` | `orx/fix-threshold-bert-dataset` | Fixes the C3/C4 high-horizon threshold and switches the BERT dataset lookup to `Salesforce/wikitext`; it still exposes the 512-position BERT limitation. |
| `fix/bert-chunked-embeddings` | `orx/fix-bert-chunked-embeddings` | Adds 512-token embedding chunks, then adds the report, figures, notebook, and logbook snapshot. This is the historical winner and the source of current `main`. |

## How to read the history

These branches are cumulative research stages, not independent implementations.
The final default branch is based on the chunked-embedding winner, while the
earlier branches remain useful for understanding why the dataset and threshold
changes happened. The current claim statuses are defined in
[CLAIM_EVIDENCE.md](CLAIM_EVIDENCE.md), not inferred from a branch name or the
old “all verified” logbook title.

## Branch hygiene

1. Use lowercase, descriptive names with one responsibility.
2. Use `baseline/` for frozen experiment stages, `fix/` for corrective stages,
   and `main` for the paper-first publication surface.
3. Keep old names in this audit file so links and provenance remain traceable;
   do not publish `orx/*` as active branch names.
4. New evidence should include raw outputs, the seed/environment record, and a
   focused checker before it is promoted to **VERIFIED — persisted**.
