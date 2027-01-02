from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from notebooklm_graph_pipe.ingestion.adapters import ExtractionContext, SourcePackage, SourcePackageAdapter
from notebooklm_graph_pipe.ingestion.manifest import CorpusManifest, save_manifest
from notebooklm_graph_pipe.ingestion.neo4j_store import Neo4jCorpusStore
from notebooklm_graph_pipe.ingestion.ids import corpus_id
from notebooklm_graph_pipe.ingestion.source_ledger import (
    SourceIdentity,
    SourceIdentityConflict,
    identity_from_document,
)
from notebooklm_graph_pipe.service.ingestions import CorpusIngestionManager, package_digest
from notebooklm_graph_pipe.service.registry import CorpusRegistry


def make_package(root: Path) -> Path:
    root.mkdir(parents=True)
    content = b"# Synthetic paper\n\nMechanism and failure evidence.\n"
    (root / "content.md").write_bytes(content)
    (root / "source.json").write_text(
        json.dumps(
            {
                "provider": "doi",
                "provider_source_id": "10.1000/synthetic",
                "canonical_uri": "https://example.invalid/paper",
                "title": "Synthetic paper",
                "source_type": "paper",
                "language": "en",
                "content_sha256": hashlib.sha256(content).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    return root


def test_source_package_uses_declared_exact_identity(tmp_path: Path) -> None:
    package = make_package(tmp_path / "package")
    document = SourcePackageAdapter().extract(
        SourcePackage(package), ExtractionContext(corpus_id("corpus"), tmp_path)
    )
    identity = identity_from_document(document)

    assert identity.provider == "doi"
    assert identity.provider_source_id == "10.1000/synthetic"
    assert identity.canonical_uri == "https://example.invalid/paper"
    assert document.text.startswith("Synthetic paper")


def test_source_package_rejects_changed_content(tmp_path: Path) -> None:
    package = make_package(tmp_path / "package")
    (package / "content.md").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        SourcePackageAdapter().extract(SourcePackage(package), ExtractionContext("corpus", tmp_path))


def test_package_digest_binds_paths_and_bytes(tmp_path: Path) -> None:
    package = make_package(tmp_path / "package")
    before = package_digest(package)
    (package / "content.md").write_text("different", encoding="utf-8")
    assert package_digest(package) != before


def test_ingestion_root_rejects_absolute_and_traversal_paths(tmp_path: Path) -> None:
    ingestion_root = tmp_path / "ingestion"
    ingestion_root.mkdir()
    manager = CorpusIngestionManager(
        CorpusRegistry(tmp_path / "registry"),
        SimpleNamespace(),
        ingestion_root,
        chunker_factory=lambda: SimpleNamespace(),
    )
    try:
        with pytest.raises(ValueError, match="relative"):
            manager._package_path(str(tmp_path.resolve()))
        with pytest.raises(ValueError, match="escapes"):
            manager._package_path("../outside")
    finally:
        manager.close()


def test_staging_marks_vector_ready_without_creating_active_revision() -> None:
    calls: list[str] = []

    class Result:
        def single(self):
            return {"actual": 1}

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **parameters):
            calls.append(query)
            return Result()

    store = Neo4jCorpusStore(SimpleNamespace(session=lambda **kwargs: Session()))
    store.stage_compact_revision("document", "revision", 1)

    query = calls[0]
    assert "status = 'STAGED'" in query
    assert "vector_ready = true" in query
    assert "MERGE (document)-[:ACTIVE_REVISION]" not in query


def test_staged_evaluation_context_is_measured_from_graph_state() -> None:
    class Store:
        def staged_revision_state(self, document_id, revision_id):
            assert (document_id, revision_id) == ("document", "revision")
            return {
                "status": "STAGED",
                "vector_ready": True,
                "graph_ready": True,
                "parent_count": 2,
                "completed_parents": 2,
                "retrievable_parents": 2,
                "is_active": False,
            }

        def capacity_counts(self):
            return {"nodes": 50_000, "relationships": 100_000}

        def staged_revision_failures(self, document_id, revision_id):
            assert (document_id, revision_id) == ("document", "revision")
            return [
                {
                    "parent_id": "parent-2",
                    "attempts": 2,
                    "graph_error": "RuntimeError: upstream rejected request",
                }
            ]

        def close(self):
            pass

    record = SimpleNamespace(
        id="ingestion",
        status="staged",
        corpus_key="demo",
        document_id="document",
        revision_id="revision",
        expected_parents=2,
    )
    manager = object.__new__(CorpusIngestionManager)
    manager._records = {record.id: record}
    manager.registry = SimpleNamespace(
        get=lambda _key: SimpleNamespace(
            manifest=SimpleNamespace(neo4j={"database": "neo4j"}, corpus_id="corpus")
        )
    )
    manager.runtimes = SimpleNamespace(
        get=lambda _entry: SimpleNamespace(driver="driver")
    )
    manager.store_factory = lambda *_args, **_kwargs: Store()
    manager.maximum_nodes = 200_000
    manager.maximum_relationships = 400_000

    context = manager.evaluation_context(record.id)

    assert context["metrics"] == {
        "graph_expansion_ratio": 1.0,
        "capacity_headroom_ratio": 0.75,
        "source_canary_retrieved": True,
    }
    assert context["capacity"] == {
        "nodes": 50_000,
        "relationships": 100_000,
        "maximum_nodes": 200_000,
        "maximum_relationships": 400_000,
    }
    assert context["failures"] == [
        {
            "parent_id": "parent-2",
            "attempts": 2,
            "error_type": "RuntimeError",
            "error_sha256": hashlib.sha256(
                b"RuntimeError: upstream rejected request"
            ).hexdigest(),
            "message": "RuntimeError: upstream rejected request",
        }
    ]


_STORED = {
    "state": {"graph_ready": True, "completed_parents": 2},
    "metrics": {
        "graph_expansion_ratio": 1.0,
        "capacity_headroom_ratio": 0.25,
        "source_canary_retrieved": True,
    },
}


def _evaluate(context: dict) -> SimpleNamespace:
    entry = object()
    saved: list[tuple[object, object]] = []
    record = SimpleNamespace(
        id="ingestion",
        status="staged",
        corpus_key="demo",
        document_id="document",
        revision_id="revision",
        expected_parents=2,
        evaluation={},
    )
    manager = object.__new__(CorpusIngestionManager)
    manager._records = {record.id: record}
    manager.registry = SimpleNamespace(get=lambda key: entry if key == "demo" else None)
    manager.evaluation_context = lambda _record_id: context
    manager._save = lambda saved_entry, saved_record: saved.append((saved_entry, saved_record))
    result = manager.evaluate(record.id)
    assert result is record and saved == [(entry, record)]
    return record


def test_evaluate_passes_a_stored_revision_and_persists_it() -> None:
    record = _evaluate(_STORED)

    assert record.status == "evaluated"
    assert record.evaluation == {"passed": True, "failures": [], **_STORED}


@pytest.mark.parametrize(
    ("state", "metrics", "failure"),
    [
        ({}, {"source_canary_retrieved": False}, "source_canary_retrieved"),
        ({}, {"capacity_headroom_ratio": 0.249}, "capacity_headroom_ratio"),
        ({"graph_ready": False}, {}, "graph_ready"),
        ({"completed_parents": 1}, {}, "graph_ready"),
        ({}, {"graph_expansion_ratio": 0.89}, "graph_expansion_ratio"),
    ],
)
def test_evaluate_refuses_a_revision_that_is_not_wholly_stored(state, metrics, failure) -> None:
    record = _evaluate({"state": _STORED["state"] | state, "metrics": _STORED["metrics"] | metrics})

    assert record.evaluation["passed"] is False
    assert record.evaluation["failures"] == [failure]


def test_a_paper_is_staged_evaluated_and_accepted_without_a_model_call(tmp_path: Path, monkeypatch) -> None:
    """Graph extraction is faked here; ``test_entity_vocabulary.py`` runs its real worker routed to "none"."""
    import subprocess

    from notebooklm_graph_pipe.retrieval.answering import GroundedAnswerer
    from notebooklm_graph_pipe.runtime import llm_json_utils, model_adapters
    from notebooklm_graph_pipe.runtime.model_executor import ModelExecutor

    def no_model(*_args, **_kwargs):
        raise AssertionError("adding a paper must call no model")

    monkeypatch.setattr(subprocess, "run", no_model)
    monkeypatch.setattr(llm_json_utils, "generate_json_payload", no_model)
    monkeypatch.setattr(llm_json_utils, "build_single_prompt_clients", no_model)
    monkeypatch.setattr(model_adapters.RoutedJsonAdapter, "__init__", no_model)
    monkeypatch.setattr(ModelExecutor, "execute_json", no_model)
    monkeypatch.setattr(GroundedAnswerer, "answer", no_model)

    class Store:
        activated: list[str] = []

        def resolve_ledger_source(self, identity):
            return None

        def active_revision_for_document(self, document_id):
            return None

        def assert_existing_corpus(self, *_args):
            pass

        def assert_embedding_fingerprint(self, *_args):
            pass

        def begin_compact_revision(self, **_kwargs):
            pass

        def stage_compact_revision(self, *_args):
            pass

        def staged_revision_state(self, document_id, revision_id):
            return {"status": "STAGED", "graph_ready": True, "completed_parents": 1,
                    "retrievable_parents": 1, "is_active": False}

        def staged_revision_failures(self, *_args):
            return []

        def capacity_counts(self):
            return {"nodes": 1, "relationships": 1}

        def activate_compact_revision(self, document_id, *_args, **_kwargs):
            self.activated.append(document_id)

        def close(self):
            pass

    package = make_package(tmp_path / "ingestion" / "package")
    manifest = CorpusManifest(
        corpus_id("demo"), "demo", "Demo", {"database": "neo4j"}, retrieval_unit="parent",
        retrieval_vector_index="parent_embedding_v1", retrieval_keyword_index="parent_keyword_v1",
    )
    save_manifest(tmp_path / "registry" / "demo" / "manifest.json", manifest)

    async def run_batch(limit, *, revision_id):
        return {"requested": limit, "failed": 0}

    chunks = SimpleNamespace(
        parents=[SimpleNamespace(id="parent")],
        children=[SimpleNamespace(parent_id="parent", text="Mechanism", token_count=1)],
    )
    manager = CorpusIngestionManager(
        CorpusRegistry(tmp_path / "registry"),
        SimpleNamespace(get=lambda _entry: SimpleNamespace(driver="driver"), get_answerer=no_model),
        tmp_path / "ingestion",
        store_factory=lambda *_args, **_kwargs: Store(),
        embedder_factory=lambda: SimpleNamespace(
            fingerprint="f", embed_documents=lambda texts: [[1.0] for _ in texts]
        ),
        chunker_factory=lambda: SimpleNamespace(chunk=lambda _document: chunks),
        graph_worker_factory=lambda *_args: SimpleNamespace(run_batch=run_batch),
    )
    record = manager.submit(
        "demo", idempotency_key="k", package_sha256=package_digest(package), package_path="package"
    )
    manager._executor.shutdown(wait=True)

    assert (record.status, record.error) == ("staged", "")
    assert manager.evaluate(record.id).evaluation["passed"] is True
    assert manager.accept(record.id).status == "accepted"
    assert Store.activated == [record.document_id]


def test_staged_revision_failures_are_scoped_and_failed_only() -> None:
    calls: list[tuple[str, dict]] = []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **parameters):
            calls.append((query, parameters))
            return [
                {
                    "parent_id": "parent",
                    "attempts": 3,
                    "graph_error": "ValueError: invalid graph",
                }
            ]

    store = Neo4jCorpusStore(SimpleNamespace(session=lambda **kwargs: Session()))

    assert store.staged_revision_failures("document", "revision") == [
        {
            "parent_id": "parent",
            "attempts": 3,
            "graph_error": "ValueError: invalid graph",
        }
    ]
    query, parameters = calls[0]
    assert "Document {id: $document_id}" in query
    assert "DocumentRevision {id: $revision_id}" in query
    assert "parent.graph_status = 'FAILED'" in query
    assert parameters == {"document_id": "document", "revision_id": "revision"}


def test_capacity_counts_preserve_empty_relationship_inventory() -> None:
    calls = []

    class Result:
        def single(self):
            return {"nodes": 3, "relationships": 0}

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **_parameters):
            calls.append(query)
            return Result()

    store = Neo4jCorpusStore(SimpleNamespace(session=lambda **kwargs: Session()))

    assert store.capacity_counts() == {"nodes": 3, "relationships": 0}
    assert "OPTIONAL MATCH ()-[relationship]->()" in calls[0]


def test_acceptance_can_require_graph_ready_staged_revision() -> None:
    calls: list[tuple[str, dict]] = []

    class Result:
        def single(self):
            return {"actual": 1}

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **parameters):
            calls.append((query, parameters))
            return Result()

    store = Neo4jCorpusStore(SimpleNamespace(session=lambda **kwargs: Session()), corpus_id="corpus")
    store.activate_compact_revision(
        "document", "revision", 1, ledger=None, require_staged=True
    )

    query, parameters = calls[0]
    assert "revision.status = 'STAGED'" in query
    assert "revision.graph_ready = true" in query
    assert "WITH document, revision, actual" in query
    assert parameters["require_staged"] is True


def test_conflicting_exact_ledger_identities_are_quarantined() -> None:
    class Session:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def run(self, query, **parameters):
            return iter(
                [
                    {"ledger_source_id": "source-a", "provider": "doi",
                     "provider_source_id": "10.1/a", "canonical_uri": "https://example/a",
                     "content_checksum": "f" * 64},
                    {"ledger_source_id": "source-b", "provider": "doi",
                     "provider_source_id": "10.1/b", "canonical_uri": "https://example/b",
                     "content_checksum": "f" * 64},
                ]
            )

    store = Neo4jCorpusStore(SimpleNamespace(session=lambda **kwargs: Session()))
    identity = SourceIdentity(
        corpus_id("corpus"), "doi", "10.1/a", "Synthetic", "paper",
        "https://example/b", "f" * 64,
    )
    with pytest.raises(SourceIdentityConflict):
        store.resolve_ledger_source(identity)


def test_failed_accept_rollback_restores_previous_revision_and_removes_new_ledger() -> None:
    calls: list[tuple[str, dict]] = []

    class Result:
        def single(self):
            return {"document_id": "document"}

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, **parameters):
            calls.append((query, parameters))
            return Result()

    store = Neo4jCorpusStore(SimpleNamespace(session=lambda **kwargs: Session()))
    store.rollback_failed_accept(
        "document", "new", "old", "ledger", remove_new_ledger=True,
        previous_ledger={"title": "Old title"},
        previous_document={"title": "Old document title"},
    )

    query, parameters = calls[0]
    assert "previous.status = 'ACTIVE'" in query
    assert "DELETE source" in query
    assert "MERGE (source)-[:MATERIALIZED_AS]->(document)" in query
    assert "source.title = coalesce($previous_ledger.title" in query
    assert parameters["remove_new_ledger"] is True
    assert parameters["previous_ledger"]["title"] == "Old title"
    assert parameters["previous_document"]["title"] == "Old document title"


class _RecordingSession:
    def __init__(self, calls, row=None):
        self.calls = calls
        self.row = row or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def run(self, query, **parameters):
        self.calls.append((query, parameters))
        row = self.row

        class Result:
            def single(self):
                return row

            def __iter__(self):
                return iter(())

        return Result()


def test_rollback_removes_the_document_it_alone_created_and_reruns_cleanup() -> None:
    calls: list[str] = []

    class Store:
        def fail_revision(self, revision_id, message):
            calls.append(f"fail:{revision_id}")

        def garbage_collect(self, *, revision_ids):
            calls.append(f"gc:{revision_ids}")
            return {"revisions": 1, "chunks": 0, "parents": 5, "relationships": 0, "entities": 0}

        def remove_unrevisioned_document(self, document_id):
            calls.append(f"orphan:{document_id}")
            return 1

        def active_revision_for_document(self, document_id):
            return None

        def close(self):
            pass

    record = SimpleNamespace(
        id="ingestion", status="staged", corpus_key="demo", document_id="document",
        revision_id="revision", previous_revision_id=None, rollback_cleanups=[],
    )
    manager = object.__new__(CorpusIngestionManager)
    manager._records = {record.id: record}
    manager.registry = SimpleNamespace(
        get=lambda _key: SimpleNamespace(
            manifest=SimpleNamespace(neo4j={"database": "neo4j"}, corpus_id="corpus")
        )
    )
    manager.runtimes = SimpleNamespace(get=lambda _entry: SimpleNamespace(driver="driver"))
    manager.store_factory = lambda *_args, **_kwargs: Store()
    manager._save = lambda _entry, _record: None

    manager.rollback(record.id)
    manager.rollback(record.id)

    assert record.status == "rolled_back"
    assert calls == [
        "fail:revision", "gc:['revision']", "orphan:document",
        "gc:['revision']", "orphan:document",
    ]
    assert [cleanup["documents"] for cleanup in record.rollback_cleanups] == [1, 1]


def test_rollback_of_a_revision_update_keeps_the_existing_document() -> None:
    class Store:
        def fail_revision(self, revision_id, message):
            pass

        def garbage_collect(self, *, revision_ids):
            return {}

        def remove_unrevisioned_document(self, document_id):
            raise AssertionError("an updated document must survive rollback")

        def active_revision_for_document(self, document_id):
            return {"revision_id": "old"}

        def close(self):
            pass

    record = SimpleNamespace(
        id="ingestion", status="staged", corpus_key="demo", document_id="document",
        revision_id="new", previous_revision_id="old", rollback_cleanups=[],
    )
    manager = object.__new__(CorpusIngestionManager)
    manager._records = {record.id: record}
    manager.registry = SimpleNamespace(
        get=lambda _key: SimpleNamespace(
            manifest=SimpleNamespace(neo4j={"database": "neo4j"}, corpus_id="corpus")
        )
    )
    manager.runtimes = SimpleNamespace(get=lambda _entry: SimpleNamespace(driver="driver"))
    manager.store_factory = lambda *_args, **_kwargs: Store()
    manager._save = lambda _entry, _record: None

    manager.rollback(record.id)

    assert record.rollback_cleanups[0]["documents"] == 0


def test_unrevisioned_document_removal_is_guarded() -> None:
    calls: list[tuple[str, dict]] = []
    store = Neo4jCorpusStore(
        SimpleNamespace(session=lambda **kwargs: _RecordingSession(calls, {"documents": 1}))
    )

    assert store.remove_unrevisioned_document("document") == 1
    query, parameters = calls[0]
    assert "NOT (document)-[:HAS_REVISION]->()" in query
    assert "NOT (document)-[:ACTIVE_REVISION]->()" in query
    assert "NOT ()-[:MATERIALIZED_AS]->(document)" in query
    assert parameters == {"document_id": "document"}


def test_staging_extracts_the_graph_of_only_its_revision() -> None:
    runs: list[tuple[int, str]] = []

    class Worker:
        def __init__(self):
            self.remaining = 1

        async def run_batch(self, limit, *, revision_id):
            runs.append((limit, revision_id))
            failed, self.remaining = self.remaining, 0
            return {"requested": 2, "completed": 2 - failed, "failed": failed, "revisions_finalized": 1 - failed}

    manager = object.__new__(CorpusIngestionManager)
    manager.graph_worker_factory = lambda _store, _entry: Worker()
    record = SimpleNamespace(expected_parents=2, revision_id="revision")

    result = manager._extract_staged_graph(object(), object(), record)

    assert runs == [(2, "revision"), (2, "revision")]
    assert [item["failed"] for item in result["passes"]] == [1, 0]


def test_a_record_stored_with_a_measurement_still_loads(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "registry" / "demo"
    (corpus_dir / "ingestions" / "measurements").mkdir(parents=True)
    record = {
        "id": "ingestion", "corpus_key": "demo", "idempotency_key": "k",
        "package_sha256": "a" * 64, "package_path": "p", "status": "accepted",
        "created_at": "t", "updated_at": "t", "document_id": "document",
        "revision_id": "revision", "measurement": {"report_sha256": "b" * 64, "judge": None},
    }
    (corpus_dir / "ingestions" / "ingestion.json").write_text(json.dumps(record), encoding="utf-8")
    (corpus_dir / "ingestions" / "measurements" / "ingestion.json").write_text("{}", encoding="utf-8")
    manager = object.__new__(CorpusIngestionManager)
    manager.registry = SimpleNamespace(root=tmp_path / "registry")
    manager._records = {}

    manager._load_records()

    assert set(manager._records) == {"ingestion"}
    assert manager.get("ingestion").measurement == record["measurement"]


def test_rollback_refuses_a_revision_that_a_later_ingestion_activated() -> None:
    class Store:
        def active_revision_for_document(self, document_id):
            return {"revision_id": "revision"}

        def fail_revision(self, revision_id, message):
            raise AssertionError("an active revision must never be failed")

        def close(self):
            pass

    record = SimpleNamespace(
        id="ingestion", status="rolled_back", corpus_key="demo", document_id="document",
        revision_id="revision", previous_revision_id=None, rollback_cleanups=[],
    )
    manager = object.__new__(CorpusIngestionManager)
    manager._records = {record.id: record}
    manager.registry = SimpleNamespace(
        get=lambda _key: SimpleNamespace(
            manifest=SimpleNamespace(neo4j={"database": "neo4j"}, corpus_id="corpus")
        )
    )
    manager.runtimes = SimpleNamespace(get=lambda _entry: SimpleNamespace(driver="driver"))
    manager.store_factory = lambda *_args, **_kwargs: Store()

    with pytest.raises(RuntimeError, match="revision is active"):
        manager.rollback(record.id)
    assert record.rollback_cleanups == []
