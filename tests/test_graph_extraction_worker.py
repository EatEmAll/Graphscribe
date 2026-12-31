from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from notebooklm_graph_pipe.retrieval.graph_extraction import GraphCapacityError, GraphExtractionWorker
from notebooklm_graph_pipe.runtime import llm_json_utils
from notebooklm_graph_pipe.runtime.llm_routing import GRAPH_EXTRACTION_ROLE
from notebooklm_graph_pipe.runtime.model_executor import ModelQuotaError


class Store:
    def __init__(self):
        self.saved = []
        self.failed = []
        self.scopes = []

    def pending_graph_parents(self, limit, *, revision_id=None):
        self.scopes.append(("pending", revision_id))
        return [
            {"revision_id": "r1", "parent_id": "ok", "text": "good", "child_ids": ["c1"]},
            {"revision_id": "r1", "parent_id": "bad", "text": "bad", "child_ids": ["c2"]},
        ][:limit]

    def persist_parent_graph(self, parent_id, child_ids, graph_document, revision_id=None):
        self.saved.append((parent_id, child_ids, graph_document, revision_id))

    def fail_parent_graph(self, parent_id, message):
        self.failed.append((parent_id, message))

    def finalize_graph_revisions(self, revision_id=None):
        self.scopes.append(("finalize", revision_id))
        return 1


class Transformer:
    async def transform(self, text, parent_id):
        if parent_id == "bad":
            raise RuntimeError("bad graph")
        return {"graph": text}


def test_worker_isolates_parent_failures_and_finalizes_ready_revisions() -> None:
    store = Store()
    summary = asyncio.run(GraphExtractionWorker(store, Transformer()).run_batch())
    assert summary == {"requested": 2, "completed": 1, "failed": 1, "revisions_finalized": 1}
    assert store.saved[0][0] == "ok"
    assert store.saved[0][3] == "r1"
    assert store.failed == [("bad", "RuntimeError: bad graph")]


def test_worker_stops_without_marking_parent_failed_when_capacity_gate_fails() -> None:
    store = Store()

    class CapacityTransformer:
        async def transform(self, text, parent_id):
            return SimpleNamespace(nodes=[object()], relationships=[])

    def reject_capacity(node_count, relationship_count):
        raise GraphCapacityError("full")

    with pytest.raises(GraphCapacityError, match="full"):
        asyncio.run(GraphExtractionWorker(store, CapacityTransformer(), reject_capacity).run_batch(limit=1))

    assert store.saved == []
    assert store.failed == []


def test_worker_confines_pending_and_finalization_to_one_revision() -> None:
    store = Store()
    asyncio.run(GraphExtractionWorker(store, Transformer()).run_batch(revision_id="r1"))
    assert store.scopes == [("pending", "r1"), ("finalize", "r1")]


def test_worker_stops_the_whole_paper_on_a_quota_refusal() -> None:
    store = Store()

    class RefusedTransformer:
        async def transform(self, text, parent_id):
            raise ModelQuotaError("The claude subscription refused the call for quota.")

    with pytest.raises(ModelQuotaError):
        asyncio.run(GraphExtractionWorker(store, RefusedTransformer()).run_batch())

    assert store.failed == []
    assert store.saved == []
    assert ("finalize", None) not in store.scopes


@pytest.mark.parametrize(("configured", "expected"), [("600", 450.0), ("30", 30.0)])
def test_cli_extraction_shares_its_timeout_and_call_slots(
    monkeypatch: pytest.MonkeyPatch, tmp_path, configured: str, expected: float
) -> None:
    monkeypatch.setattr(llm_json_utils.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setenv("LLM_CLI_TIMEOUT_SECONDS", configured)
    config = tmp_path / "routing.json"
    config.write_text(
        '{"single_prompt": {"graph_extraction": {"client": "claude", "model": "model-1", "reasoning_effort": "low"}}}',
        encoding="utf-8",
    )

    worker = GraphExtractionWorker.from_routing_config(Store(), str(config), max_concurrency=4)

    adapter = worker.transformer.executor.adapters[GRAPH_EXTRACTION_ROLE]
    assert adapter.client.timeout_seconds == expected
    assert worker.max_concurrency == 2
