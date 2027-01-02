# Operator reference

Use the operator's local Aura compact workflow notes as the canonical command reference; this file records the decision points only.

## Decision points

| State | Action |
|---|---|
| Manifest is not parent retrieval | Stop; this workflow targets the Aura compact projection only. |
| Target confirmation differs | Stop and resolve the correct manifest. |
| Capacity headroom fails | Stop; resize or build another projection. |
| Ledger identity conflicts or has multiple matches | Stop without embedding or database writes; resolve exact evidence. |
| NotebookLM source has no original URL | Infer its source type and use exact normalized content as the temporary canonical identity; retain the NotebookLM ID as an alias. |
| Ledger source is `LEGACY_ONLY` | Report it as already ingested; require explicit `--force-refresh` to materialize it. |
| Source checksum is unchanged in Aura | Record it as unchanged; do not re-embed. |
| Parent persistence fails | Keep or restore the prior active revision. |
| Quality fails | Roll back the corpus revision. |
| All gates pass | Accept the active revision, then garbage-collect inactive revisions. |
