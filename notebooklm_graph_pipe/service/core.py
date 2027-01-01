from __future__ import annotations

from dataclasses import asdict
from typing import Any

from filelock import FileLock, Timeout

from notebooklm_graph_pipe.ingestion.manifest import save_manifest
from notebooklm_graph_pipe.ingestion.neo4j_store import Neo4jCorpusStore
from notebooklm_graph_pipe.retrieval.hybrid import SearchRequest

from .conversation import ConversationStore, contextualize_question
from .ingestions import CorpusIngestionManager
from .jobs import CorpusJobManager
from .registry import CorpusRegistry
from .runtime import RuntimeFactory
from .source_resolution import resolve_source_probes


class CorpusService:
    def __init__(
        self,
        registry: CorpusRegistry,
        runtimes: RuntimeFactory,
        jobs: CorpusJobManager,
        conversations: ConversationStore | None = None,
        ingestions: CorpusIngestionManager | None = None,
    ):
        self.registry = registry
        self.runtimes = runtimes
        self.jobs = jobs
        self.conversations = conversations
        self.ingestions = ingestions

    def resolve_sources(self, key: str, probes: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        return resolve_source_probes(
            self.registry, lambda entry: self.runtimes.get(entry).driver, key, probes,
        )

    def submit_ingestion(self, key: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.ingestions is None:
            raise RuntimeError("Typed ingestion is not configured.")
        return asdict(
            self.ingestions.submit(
                key,
                idempotency_key=str(payload["idempotency_key"]),
                package_sha256=str(payload["package_sha256"]),
                package_path=str(payload["package_path"]),
            )
        )

    def get_ingestion(self, ingestion_id: str) -> dict[str, Any]:
        if self.ingestions is None:
            raise RuntimeError("Typed ingestion is not configured.")
        return asdict(self.ingestions.get(ingestion_id))

    def get_ingestion_evaluation_context(self, ingestion_id: str) -> dict[str, Any]:
        if self.ingestions is None:
            raise RuntimeError("Typed ingestion is not configured.")
        return self.ingestions.evaluation_context(ingestion_id)

    def evaluate_ingestion(self, ingestion_id: str, metrics: dict[str, Any]) -> dict[str, Any]:
        if self.ingestions is None:
            raise RuntimeError("Typed ingestion is not configured.")
        return asdict(self.ingestions.evaluate(ingestion_id, metrics))

    def measure_ingestion(self, ingestion_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Answer fixed questions on the active corpus and on a staged-revision preview."""
        from dataclasses import replace

        from notebooklm_graph_pipe.retrieval.hybrid import HybridRetriever
        from scripts.run_corpus_evaluation import EvaluationModel

        from .staged_evaluation import measure_staged_revision

        if self.ingestions is None:
            raise RuntimeError("Typed ingestion is not configured.")
        record, entry = self.ingestions.staged_preview(ingestion_id)
        runtime = self.runtimes.get(entry)
        base = runtime.retriever
        if base.vector_retriever is not runtime.backend:
            raise ValueError("Staged preview requires the corpus's Neo4j vector retrieval.")
        preview = HybridRetriever(
            runtime.backend.with_preview(record.document_id, record.revision_id),
            base.embedder,
            base.reranker,
            context_tokenizer=base.context_tokenizer,
            context_budget=base.context_budget,
            max_parents=base.max_parents,
        )
        baseline_answerer = self.runtimes.get_answerer(entry)
        preview_answerer = replace(baseline_answerer, retriever=preview)
        judge_model = EvaluationModel.from_routing_config(self.runtimes.llm_routing_config)
        measurement = measure_staged_revision(
            list(payload["questions"]),
            staged_document_id=record.document_id,
            baseline_answer=lambda question, mode: baseline_answerer.answer(
                question, mode=mode, include_cited_text=True
            ),
            preview_answer=lambda question, mode: preview_answerer.answer(
                question, mode=mode, include_cited_text=True
            ),
            judge=judge_model.judge,
        )
        measurement["judge"] = judge_model.judge_identity()
        binding = self.ingestions.record_measurement(ingestion_id, measurement)
        return {
            "schema_version": "graphscribe-staged-measurement-v1",
            "id": record.id,
            "corpus_key": record.corpus_key,
            "document_id": record.document_id,
            "revision_id": record.revision_id,
            "report_sha256": binding["report_sha256"],
            "question_set_sha256": measurement["question_set_sha256"],
            "judge": measurement["judge"],
            "metrics": measurement["metrics"],
            "diagnostics": measurement["diagnostics"],
            "questions": measurement["questions"],
        }

    def accept_ingestion(self, ingestion_id: str) -> dict[str, Any]:
        if self.ingestions is None:
            raise RuntimeError("Typed ingestion is not configured.")
        return asdict(self.ingestions.accept(ingestion_id))

    def rollback_ingestion(self, ingestion_id: str) -> dict[str, Any]:
        if self.ingestions is None:
            raise RuntimeError("Typed ingestion is not configured.")
        return asdict(self.ingestions.rollback(ingestion_id))

    def list_corpora(self) -> list[dict[str, Any]]:
        return [
            {
                "key": entry.key,
                "id": entry.manifest.corpus_id,
                "title": entry.manifest.title,
                "source_count": len(entry.manifest.sources),
            }
            for entry in self.registry.entries().values()
        ]

    def get_corpus(self, key: str) -> dict[str, Any]:
        entry = self.registry.get(key)
        payload = entry.manifest.to_dict()
        payload["neo4j"] = {
            field: value
            for field, value in payload.get("neo4j", {}).items()
            if field != "password"
        }
        return payload

    def search(self, key: str, payload: dict[str, Any]) -> dict[str, Any]:
        entry = self.registry.get(key)
        request = SearchRequest(
            query=str(payload["query"]),
            mode=str(payload.get("mode") or "graph_hybrid"),
            top_k=int(payload.get("top_k") or 12),
            graph_hops=int(payload.get("graph_hops") or 1),
            include_diagnostics=bool(payload.get("include_diagnostics", False)),
            filters=dict(payload.get("filters") or {}),
        )
        result = self.runtimes.get(entry).retriever.search(request)
        return {
            "results": [
                {
                    **asdict(candidate),
                    "channels": sorted(candidate.channels),
                    "section_path": list(candidate.section_path),
                }
                for candidate in result.candidates
            ],
            "contexts": [asdict(context) for context in result.contexts],
            "diagnostics": result.diagnostics,
        }

    def answer(self, key: str, payload: dict[str, Any]) -> dict[str, Any]:
        entry = self.registry.get(key)
        question = str(payload["question"])
        conversation_id = str(payload.get("conversation_id") or "").strip() or None
        history = (
            self.conversations.history(conversation_id, entry.manifest.corpus_id)
            if conversation_id and self.conversations
            else []
        )
        contextualized = contextualize_question(question, history)
        mode = str(payload.get("mode") or "graph_hybrid")
        if mode == "global":
            result = self.runtimes.get_community_answerer(entry).global_answer(contextualized)
        elif mode == "drift":
            result = self.runtimes.get_community_answerer(entry).drift_answer(
                contextualized,
                graph_hops=int(payload.get("graph_hops") or 1),
            )
        else:
            result = self.runtimes.get_answerer(entry).answer(
                contextualized,
                mode=mode,
                graph_hops=int(payload.get("graph_hops") or 1),
            )
        if conversation_id and self.conversations:
            self.conversations.append_exchange(
                conversation_id,
                entry.manifest.corpus_id,
                question,
                str(result.get("answer") or ""),
                list(result.get("citations") or []),
            )
            result["conversation_id"] = conversation_id
            result["conversation_turns_used"] = len(history)
        return result

    def answer_stream(self, key: str, payload: dict[str, Any]):
        yield {"event": "started", "data": {"mode": str(payload.get("mode") or "graph_hybrid")}}
        result = self.answer(key, payload)
        for chunk in _text_chunks(str(result.get("answer") or "")):
            yield {"event": "answer_delta", "data": {"text": chunk}}
        yield {"event": "citations", "data": result.get("citations") or []}
        yield {
            "event": "diagnostics",
            "data": {
                "retrieval": result.get("retrieval") or {},
                "warnings": result.get("warnings") or [],
                "conversation_id": result.get("conversation_id"),
                "cost_usd": result.get("cost_usd"),
                "cancellation": "cooperative_between_sse_events",
            },
        }
        yield {"event": "done", "data": {"cancelled": False}}

    def list_documents(self, key: str) -> list[dict[str, Any]]:
        entry = self.registry.get(key)
        return [
            {
                "source_key": source_key,
                **asdict(source),
            }
            for source_key, source in sorted(entry.manifest.sources.items())
        ]

    def list_sources(
        self,
        key: str,
        *,
        query: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Return one page of active sources with titles, optionally filtered by a substring."""
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100.")
        if offset < 0:
            raise ValueError("offset cannot be negative.")
        entry = self.registry.get(key)
        sources = sorted(entry.manifest.sources.items())
        titles = self.runtimes.get(entry).backend.document_titles([source.document_id for _, source in sources])
        rows = [
            {
                "source_key": source_key,
                "document_id": source.document_id,
                "title": titles.get(source.document_id, {}).get("title", ""),
                "source_uri": titles.get(source.document_id, {}).get("source_uri", ""),
                "status": source.status,
            }
            for source_key, source in sources
        ]
        needle = (query or "").strip().casefold()
        if needle:
            rows = [
                row
                for row in rows
                if any(needle in row[field].casefold() for field in ("title", "source_uri", "source_key", "document_id"))
            ]
        return {"total": len(rows), "offset": offset, "limit": limit, "sources": rows[offset : offset + limit]}

    def get_document(self, key: str, document_id: str) -> dict[str, Any]:
        documents = self.list_documents(key)
        for document in documents:
            if document["document_id"] == document_id:
                return document
        raise KeyError(f"Document not found: {document_id}")

    def delete_document(self, key: str, document_id: str) -> dict[str, Any]:
        entry_hint = self.registry.get(key)
        try:
            with FileLock(str(entry_hint.manifest_path.parent / "sync.lock"), timeout=0):
                entry = self.registry.get(key)
                source_key = next(
                    (source_key for source_key, source in entry.manifest.sources.items() if source.document_id == document_id),
                    None,
                )
                if source_key is None:
                    raise KeyError(f"Document not found: {document_id}")
                source = entry.manifest.sources[source_key]
                runtime = entry.manifest.neo4j
                store = Neo4jCorpusStore(
                    self.runtimes.get(entry).driver,
                    runtime.get("database") or "neo4j",
                    corpus_id=entry.manifest.corpus_id,
                )
                store.deactivate_document(document_id)
                try:
                    del entry.manifest.sources[source_key]
                    entry.manifest.removed_sources = sorted(set(entry.manifest.removed_sources) | {source_key})
                    entry.manifest.suppressed_sources = sorted(set(entry.manifest.suppressed_sources) | {source_key})
                    save_manifest(entry.manifest_path, entry.manifest)
                except Exception:
                    store.restore_revision(document_id, source.active_revision_id)
                    raise
                result = {"document_id": document_id, "status": "deleted"}
                try:
                    store.garbage_collect()
                except Exception as exc:
                    result["warning"] = f"Document was deleted, but garbage collection must be retried: {exc}"
                return result
        except Timeout as exc:
            raise RuntimeError(f"A mutating job is already running for corpus {key}.") from exc

    def submit_sync(self, key: str) -> dict[str, Any]:
        return asdict(self.jobs.submit_sync(self.registry.get(key)))

    def get_job(self, job_id: str) -> dict[str, Any]:
        return asdict(self.jobs.get(job_id))

    def graph_neighbors(self, key: str, entity_id: str, hops: int = 1, limit: int = 50) -> list[dict[str, Any]]:
        entry = self.registry.get(key)
        return self.runtimes.get(entry).backend.graph_neighbors(entity_id, hops, limit)

    def close(self) -> None:
        self.jobs.close()
        if self.ingestions is not None:
            self.ingestions.close()
        self.runtimes.close()


def _text_chunks(text: str, size: int = 80):
    for start in range(0, len(text), size):
        yield text[start : start + size]
