# Local Neo4j Corpus RAG

The primary pipeline is self-hosted and does not use NotebookLM. Original local files and declared YouTube URLs are normalized into structured documents, hierarchically chunked, embedded with `all-MiniLM-L6-v2`, and persisted in a corpus-specific Neo4j runtime.

## Install

Use Python 3.12 and install the repository requirements plus the vendored backend constraints:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c vendor\llm-graph-builder\backend\constraints.txt
```

Docling is used for PDF structure, OCR, and tables. `youtube-transcript-api` is primary for YouTube captions, with `yt-dlp` as the subtitle fallback.

## Create and update a corpus

```powershell
.\.venv\Scripts\python.exe scripts\sync_corpus_graph.py create `
  --dataset-dir C:\path\to\corpus `
  --corpus-title research-corpus

.\.venv\Scripts\python.exe scripts\sync_corpus_graph.py update `
  --dataset-dir C:\path\to\corpus `
  --corpus-key research-corpus
```

Supported local formats are `.txt`, `.md`, `.markdown`, and `.pdf`. Add YouTube sources with `sources.yaml` in the corpus root:

```yaml
version: 1
youtube:
  - url: https://www.youtube.com/watch?v=VIDEO_ID
    preferred_languages: [en]
```

The manifest, canonical JSON, readable Markdown projections, sync reports, and job reports are stored under `data/corpora/<corpus-key>/`. These generated artifacts are ignored by Git.

## Hosted Neo4j and AuraDB

The corpus workflow supports AuraDB and other hosted Neo4j 5.23+ deployments. Use the provider's TLS URI and keep the password in an environment variable:

```powershell
$env:NEO4J_URI = "neo4j+s://your-instance.databases.neo4j.io"
$env:NEO4J_USERNAME = "neo4j"
$env:NEO4J_PASSWORD = "your-password"
$env:NEO4J_DATABASE = "neo4j"

.\.venv\Scripts\python.exe scripts\sync_corpus_graph.py create `
  --dataset-dir C:\path\to\corpus `
  --corpus-title research-corpus
```

Use `--neo4j-password-env NAME` when different corpora use different credentials. The manifest stores `password_env` and connection metadata, never the password. REST, MCP, graph extraction, evaluation, and background sync resolve the same environment variable. Legacy corpus manifests containing a password are accepted with a warning and rewritten without it on the next save.

Before ingestion, the hosted preflight verifies database/write access, Neo4j version, the required uniqueness/range/full-text/vector schema, index readiness, and native query procedures. Corpus ingestion and retrieval do not require APOC. Use a fresh database or Aura instance for a v3 corpus when an existing legacy `Chunk.embedding` index has an incompatible name, dimension, or similarity function; the preflight fails rather than dropping existing schema.

## Verify a connection

`scripts/check_corpus_connection.py` is the read-only smoke test for an existing corpus. It resolves the connection from the manifest exactly as REST, MCP, graph extraction, evaluation, and background sync do, so a passing check means those paths can reach the same database. It never writes, so it is safe to run against a production corpus at any time.

```powershell
.\.venv\Scripts\python.exe scripts\check_corpus_connection.py `
  --manifest-path data\corpora\<corpus-key>\manifest.json
```

The report covers connection identity (URI, database, user, resolved `password_env`, server address and version, connect latency), whether the manifest's `Corpus` node exists in the database, the manifest's configured vector and full-text indexes with their type, state, and population percent, and node/relationship counts. Add `--json` for a machine-readable report and `--relationship-limit N` to widen the relationship breakdown.

Exit codes are `0` when the corpus node is present and both retrieval indexes are `ONLINE`, `1` when the database is reachable but the corpus is missing or an index is not online, and `2` when the connection itself could not be established — a missing manifest, an unset password variable, an unresolvable host, or rejected credentials. A `2` with `Cannot resolve address` means the instance no longer exists at that hostname; a paused Aura instance still resolves and fails later, during the Bolt handshake.

Do not use `scripts/check_neo4j.py` for this. It reads the bare `NEO4J_URI`/`NEO4J_USERNAME`/`NEO4J_PASSWORD` variables and defaults to `bolt://localhost:7687`, so against a manifest-configured hosted corpus it either tests the wrong database or fails for the wrong reason.

## Graph extraction

Vector and full-text retrieval becomes active before graph extraction completes. Process pending parent chunks with:

```powershell
.\.venv\Scripts\python.exe scripts\process_graph_queue.py `
  --manifest-path data\corpora\research-corpus\manifest.json `
  --llm-routing-config config\llm-routing.json `
  --limit 100
```

Graph extraction has no default model, so the routing file must configure `single_prompt.graph_extraction`: a model through `genai` or `openai` (set the API key it selects) or a `codex` or `claude` subscription CLI, or `{"client": "none"}` to link only the entity vocabulary's concepts. It may also configure `single_prompt.answer`.

An extracted entity is labelled by its type, except that a type naming a corpus-schema label (`Document`, `Claim`, `Chunk`, `ParentChunk`, `Corpus`, `Community`, and the rest) is kept in `entity_type` and labelled `Entity`. A node named by its parent chunk's own id is dropped with its relationships. Entities written before this rule can be relabelled the same way with `scripts/repair_schema_entity_labels.py --manifest-path <manifest>`. Without flags it only prints the plan. `--apply --journal <path> --confirm-target "<neo4j-uri>|<database>"` relabels every such entity in one transaction and records each one's before and after state in the journal. `--revert` with the same journal restores the before state. Both refuse while the corpus sync lock is held and change only entities still in the state the journal expects.

## REST API

```powershell
.\.venv\Scripts\python.exe scripts\serve_corpus_api.py `
  --llm-routing-config config\llm-routing.json
```

The service binds to `127.0.0.1:8765`. On first start it creates a bearer token at `.local/api_token`. `/health` is public on loopback; all `/v1` endpoints require `Authorization: Bearer <token>`.
Corpus metadata returned by REST or MCP omits the stored Neo4j password.

REST and MCP keep conversation history in `.local/conversations.sqlite3` by default. A deployment that must keep runtime state outside the checkout passes `--registry-root`, `--token-path`, `--write-token-path`, `--ingestion-root`, and `--conversations-path` (the source-resolution service takes `--registry-root` and `--token-path`).

Key endpoints:

- `GET /v1/corpora`
- `POST /v1/corpora/{key}/search`
- `POST /v1/corpora/{key}/answer`
- `POST /v1/corpora/{key}/sync`
- `GET /v1/jobs/{job_id}`
- `GET/DELETE /v1/corpora/{key}/documents/{document_id}`

Typed source-package ingestion uses the separate write token (`--write-token-path`):

- `POST /v1/corpora/{key}/ingestions` stages a package. Staging embeds the parents and extracts the graph of that revision only, with the capacity-headroom guard; the revision stays invisible to active search.
- `GET /v1/ingestions/{id}` and `GET /v1/ingestions/{id}/evaluation-context` report status and the measured graph, canary, and capacity metrics.
- `POST /v1/ingestions/{id}:measure` takes up to 20 fixed questions, answers each in `hybrid` and `graph_hybrid` on the active corpus and on a read-only preview in which the staged revision replaces its document's active one, judges both with each cited context in full by one [evaluation judge](#evaluation-judge), and returns `baseline_quality_ratio`, `effective_citation_ratio`, and `unsupported_claim_delta` plus per-question scores. Identical answers reuse one judgment. The response, the report and the record name the judge. The full report is kept beside the ingestion record.
- `POST /v1/ingestions/{id}:evaluate` gates those metrics; `:accept` activates a passing revision atomically.
- `POST /v1/ingestions/{id}:rollback` retires a pre-acceptance revision and removes a `Document` left with no revision. Repeating it on a rolled-back ingestion reruns only that cleanup.

Retrieval modes are `vector`, `lexical`, `hybrid`, and `graph_hybrid`. `graph_hybrid` is the default. These four are the only accepted values; any other `mode` is rejected with `Unsupported retrieval mode`. Evaluation output and prose elsewhere call `hybrid` "text-hybrid" to contrast it with `graph_hybrid`, but `hybrid` is the value the API accepts.

Candidates carry `rrf_score`, `reranker_score`, and per-channel `channel_ranks` rather than a single `score` field. Rank on those; a bare `score` key is absent from search results.

## MCP

```powershell
.\.venv\Scripts\python.exe scripts\serve_corpus_mcp.py `
  --llm-routing-config config\llm-routing.json
```

The stdio MCP exposes `corpus_list`, `corpus_get`, `corpus_search`, `corpus_answer`, `source_list`, `source_get`, `graph_neighbors`, and `sync_status`.

The MCP tools are shaped for agent clients with a 25K-token tool-result limit; each tool description states its payload size and recommended call pattern.

- Lexical retrieval escapes Lucene query syntax, so any natural-language question is searched literally. A question with no searchable term skips the lexical channel instead of failing.
- `corpus_search` returns each passage's text once, in `results[].text`, bounded by `max_passage_chars` (default 2000) and `max_total_chars` across all results (default 24000). `text_chars` and `text_truncated` report each cut and `omitted_results` counts results dropped by the total bound; `contexts` carry citation metadata without text. A default call returns about 40K characters, roughly 15K tokens. The REST `/search` response is unchanged and still carries full passage and context text.
- `source_list` returns one page (`offset`, `limit` up to 100, default 50) of `source_key`, `document_id`, `title`, `source_uri`, and `status`, with the total matching count. `query` keeps sources whose title, source URI, source key, or document id contains it, ignoring case, so a client can check whether a titled source is present with one small call.
- Start with `corpus_answer` for a cited answer, read supporting passages with a focused `corpus_search`, and explore entities with `graph_neighbors`. `corpus_get` returns the whole manifest, which grows with the corpus.

## Evaluation

Compare vector/full-text retrieval against graph-enhanced retrieval with a fixed question set:

```powershell
.\.venv\Scripts\python.exe scripts\run_corpus_evaluation.py `
  --manifest-path data\corpora\research-corpus\manifest.json `
  --questions-file evaluation_questions.json
```

The evaluator records both answers, deterministic citation-validity metrics, a four-factor judge, unsupported-claim counts, and condition winners. Omit `--questions-file` to generate eight primary and two reserve questions from retrieved corpus evidence. A supplied question file contains either a JSON list or `{ "questions": [...] }` with `text`, optional `question_id`, and optional `reserve`.

### Evaluation judge

`single_prompt.evaluation_judge` defaults to `gpt-6-luna` at medium effort through the `codex` client. The `command` client hands each judgment to an external program, so a deployment can choose the judge and contain it:

```json
{"single_prompt": {"evaluation_judge": {"client": "command", "command": ["/path/to/judge"]}}}
```

The program reads one JSON object on stdin with `system_instruction`, `prompt` and `judge`, which is `null` until a judge has answered. It writes one JSON object on stdout with `judge` (`provider`, `model`, `effort`), `text` (the judge's reply) and `usage` (`input_tokens`, `cached_input_tokens`, `output_tokens`). Without a usable answer it exits nonzero and gives `error` instead of `text`; the measurement then fails rather than running the program again. After the first answer every request of the same measurement names that judge, and the program answers with it or fails, so one paper's two sides are never judged by different judges. The program inherits the caller's environment and is responsible for what reaches the model it runs. `LLM_CLI_TIMEOUT_SECONDS` bounds each run.

## Updates, failure handling, and deletion

- New revisions are built without disturbing the active revision.
- A revision becomes active only after all expected child embeddings are present.
- Failed updates retain the previous active revision.
- Sync and delete operations share a per-corpus file lock, including direct CLI runs, so manifest and Neo4j mutations cannot overlap.
- Graph extraction may be retried independently.
- Extracted graph relationships retain parent-chunk provenance; retired revision relationships are excluded from retrieval and removed by garbage collection.
- Removed files are deactivated before inactive revisions and their graph provenance are garbage-collected.
- REST deletion also suppresses that source key, preventing a still-present file or YouTube declaration from being re-ingested. Remove the key from `suppressed_sources` in the manifest to enable it again.
- An embedding-model fingerprint change requires a blue-green rebuild.
- An update cannot change the corpus key or Neo4j runtime in place; use a separate export directory for blue-green migration.

## Blue-green migration

1. Keep the existing NotebookLM-derived Neo4j runtime unchanged as blue.
2. Create a separate v3 corpus/runtime from original files as green.
3. Run source, chunk, vector, citation, and evaluation checks on green.
4. Point REST/MCP registry usage at green.
5. Keep blue read-only for seven days.
6. Roll back by restoring the prior registry/manifest location.
7. Remove blue only after explicit confirmation.

NotebookLM chats, notes, and generated audio are not migrated automatically. Export any required artifacts as ordinary source documents before cutover.

The running REST/MCP service detects a changed Neo4j URI, database, credential, corpus ID, or embedding fingerprint in the registry manifest and replaces its cached runtime on the next request.

### Move an existing v3 corpus to hosted Neo4j

For smaller corpora or a generic hosted provider, use portable mode. It copies nodes, relationships, vector properties, constraints, and indexes, then compares graph fingerprints and v3 corpus inventory before activating the new manifest target:

```powershell
$env:NEO4J_SOURCE_PASSWORD = "local-password"
$env:NEO4J_TARGET_PASSWORD = "hosted-password"

.\.venv\Scripts\python.exe scripts\migrate_neo4j.py `
  --source-uri bolt://127.0.0.1:7687 `
  --target-uri neo4j+s://your-instance.databases.neo4j.io `
  --manifest-path data\corpora\research-corpus\manifest.json `
  --execute `
  --activate-target
```

Portable mode streams and fingerprints every embedding. For a large Aura corpus, prefer a whole-database upload from a Neo4j 5.26 LTS-or-newer managed container:

```powershell
.\.venv\Scripts\python.exe scripts\migrate_neo4j.py `
  --mode aura-upload `
  --source-container llm-graph-builder-neo4j-research-corpus `
  --source-uri bolt://127.0.0.1:7687 `
  --dump-dir C:\path\to\temporary-dumps `
  --target-uri neo4j+s://your-instance.databases.neo4j.io `
  --manifest-path data\corpora\research-corpus\manifest.json `
  --overwrite-target `
  --confirm-target "neo4j+s://your-instance.databases.neo4j.io|neo4j" `
  --execute `
  --activate-target
```

Both modes require an empty destination unless overwrite is explicitly confirmed. Post-migration verification checks corpus/document/revision/chunk counts, active embeddings, required schema, index state, and a vector-query smoke test. A NotebookLM-derived legacy graph is not converted into the v3 chunk/revision model by this command; build that corpus from original sources using the blue-green procedure above.

## Scale validation

Prepare fixed query JSON and run the benchmark once at each staged corpus size:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_corpus_scale.py `
  --manifest-path data\corpora\research-corpus\manifest.json `
  --queries-file evaluation_questions.json `
  --stage 100k `
  --iterations 100 `
  --output reports\scale-100k.json
```

Repeat with `--stage 1m` and `--stage 5m`. The report records actual active document, parent, and child counts plus throughput and min/p50/p95/p99/max latency for both `hybrid` and `graph_hybrid`. Treat the stage label as descriptive and verify the recorded `child_chunks` count before accepting the run.

## Known constraints

- `all-MiniLM-L6-v2` is English-centric and child chunks are limited to 220 word pieces to prevent truncation.
- Whisper transcription for videos without captions is not included.
- The service is local single-user software; internet-facing deployment and RBAC are not implemented.
- Several corpora may share a compatible database, but native Neo4j 5.x vector/full-text ranking is global. Retrieval widens queries to preserve corpus-scoped recall; use a dedicated database or Aura instance per corpus at large scale to avoid that extra work.
- Scale targets must be validated on the actual host. Use staged corpora at 100K, 1M, and 5M chunks and record ingestion throughput plus p50/p95/p99 retrieval latency.
