from __future__ import annotations

import pytest

import notebooklm_graph_pipe.runtime.dataset_registry as dr
import scripts.postprocess_graph as ppg


class FakeGraphAPI:
    def __init__(self, *, healthy: bool = True, connect_status: str = "Success", postprocess_status: str = "Success"):
        self.healthy = healthy
        self.connect_status = connect_status
        self.postprocess_status = postprocess_status
        self.connect_calls: list[tuple[str, str]] = []
        self.postprocess_calls: list[tuple[list[str], str, str]] = []

    def health_check(self) -> bool:
        return self.healthy

    def connect(self, embedding_provider: str = "", embedding_model: str = "") -> dict:
        self.connect_calls.append((embedding_provider, embedding_model))
        return {"status": self.connect_status}

    def post_processing(self, tasks: list[str], embedding_provider: str = "", embedding_model: str = "") -> dict:
        self.postprocess_calls.append((list(tasks), embedding_provider, embedding_model))
        return {"status": self.postprocess_status}


def test_run_backend_postprocess_executes_index_workflow() -> None:
    api = FakeGraphAPI()

    ppg.run_backend_postprocess(
        api,
        embedding_provider="sentence-transformer",
        embedding_model="all-MiniLM-L6-v2",
    )

    assert api.connect_calls == [("sentence-transformer", "all-MiniLM-L6-v2")]
    assert api.postprocess_calls == [
        (
            ["enable_hybrid_search_and_fulltext_search_in_bloom"],
            "sentence-transformer",
            "all-MiniLM-L6-v2",
        )
    ]


def test_run_backend_postprocess_fails_when_backend_unhealthy() -> None:
    api = FakeGraphAPI(healthy=False)

    with pytest.raises(ppg.WorkflowError, match="Neo4j graph runtime health check failed"):
        ppg.run_backend_postprocess(
            api,
            embedding_provider="sentence-transformer",
            embedding_model="all-MiniLM-L6-v2",
        )


def test_parse_args_accepts_dataset_registry_defaults(monkeypatch) -> None:
    entry = dr.DatasetRegistryEntry(
        key="bench-openalex-rag",
        notebook=dr.RegistryNotebook(id="nb-1", title="bench-openalex-rag"),
        neo4j=dr.RegistryNeo4j(
            uri="bolt://127.0.0.1:17687",
            username="neo4j",
            password="pw-123",
            database="neo4j",
        ),
    )
    monkeypatch.setattr(ppg, "load_dataset_entry", lambda dataset_key, registry_path=None: entry)
    monkeypatch.setattr(
        ppg.sys,
        "argv",
        ["postprocess_graph.py", "--dataset-key", "bench-openalex-rag"],
    )

    args = ppg.parse_args()

    assert args.neo4j_uri == "bolt://127.0.0.1:17687"
    assert args.neo4j_user == "neo4j"
    assert args.neo4j_password == "pw-123"
    assert args.neo4j_database == "neo4j"
