---
name: update-aura-compact-corpus
description: Safely add or update sources in the Aura-authoritative compact parent-vector corpus, validate the result, and accept or roll back the revision. Use for routine corpus growth.
---

# Update Aura Compact Corpus

Read [references/workflow.md](references/workflow.md) before taking any mutating action.

## Required sequence

1. Locate the active compact manifest and verify its parent retrieval profile.
2. Resolve Aura only from that manifest and require the exact target confirmation. Never substitute a local Neo4j instance. Confirm reachability first with the read-only `scripts/check_corpus_connection.py --manifest-path <compact-manifest.json>` and require exit code `0` before any mutating step.
3. Run `scripts/source_ledger.py audit`, inventory capacity, and establish a pre-update retrieval baseline.
4. Add only explicitly named files or YouTube URLs with `scripts/update_compact_corpus.py`. Resolve exact ledger identity before embedding and preserve the emitted new and previous revision IDs.
5. Repeat the quality and capacity gates on the new revision. Roll back to the previous revision if one fails; accept and garbage-collect only after they pass.

## Safety rules

- Aura is authoritative; local databases are disposable caches unless freshly restored from Aura.
- Never scan a directory and infer deletions. Routine updates use explicit source paths.
- Aura's ledger overrides stale local manifest identity. Resolve canonical provider identity, NotebookLM alias, URI, then exact normalized-content fingerprint. Never deduplicate by title or fuzzy similarity.
- Treat NotebookLM as an acquisition alias and infer the original `youtube` or `document` provider from its metadata.
- Treat `LEGACY_ONLY` as already ingested unless the user explicitly authorizes `--force-refresh`.
- Never store child chunks in the compact database.
- Never garbage-collect the previous revision before validation.
- If a gate fails, stop; do not lower thresholds or capacity headroom silently.

## Handoff

Report the exact Aura target; ledger audit; added, revised, unchanged, conflicted, and legacy-only sources; new and previous revision IDs; parent and transient child counts; validation; capacity; and revision retention.
