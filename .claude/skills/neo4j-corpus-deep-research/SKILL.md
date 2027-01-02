---
name: neo4j-corpus-deep-research
description: Iterative source-grounded research across the local corpus retrieval MCP.
---

# Corpus Deep Research

Treat `corpus_answer` as the high-context, cited reader and `corpus_search` as the way to read and check passages. Use only active local corpus revisions.

## Workflow

1. Select the requested corpus with `corpus_list` and state its key. Check whether a titled source is present with `source_list` and a title fragment as `query`, not `corpus_get`.
2. Ask `corpus_answer` for a direct cited answer and 5-10 concrete entities, aliases, related subtopics, ambiguities, and overly generic seeds.
3. Keep specific, source-supported seeds; drop generic ones.
4. Turn the strongest seeds into 1-3 focused follow-up questions and check each with `corpus_search` passages.
5. Score each branch from 0-2 on relevance, novelty, and source support. Keep branches scoring at least 4/6 with nonzero relevance and source support.
6. Stop after two low-yield rounds, when no branch reaches 4/6, or after three iterations.

## Evidence rules

- Claims in the final answer require citations returned by `corpus_answer` or `corpus_search`.
- `corpus_search` passages are cut to `max_passage_chars` (default 2000); raise it with a smaller `top_k` to read a few passages in full.
- Distinguish hypotheses from source-supported conclusions.
- Never write to Neo4j unless the user explicitly asks.

## Output

Return: final answer, iteration log, corpus concepts and aliases, seeds, accepted branches, rejected branches, stop reason, and self-critique.
