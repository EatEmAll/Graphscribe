---
name: neo4j-corpus-deep-research
description: Source-grounded iterative research using the local corpus MCP.
---

Use `corpus_answer` as the cited reader and `corpus_search` to read and check passages. Start with a cited corpus answer, extract specific seeds, and turn them into focused follow-up searches. Score branches from 0-2 on relevance, novelty, and source support; retain only branches scoring at least 4/6. Stop after three iterations or two low-yield rounds. Return the final answer, iteration log, concepts and aliases, seeds, accepted and rejected branches, stop reason, and self-critique.
