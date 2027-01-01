import pytest

from notebooklm_graph_pipe.consolidation import tier1_lemmatize


LEDGER_RELATION_PATTERN = "HAS_SOURCE|MATERIALIZED_AS|LEGACY_EVIDENCE"


class _EmptySession:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def run(self, query: str, **_kwargs):
        self.queries.append(query)
        return []


def test_consolidation_candidate_query_excludes_ledger_graph() -> None:
    session = _EmptySession()

    assert tier1_lemmatize.fetch_entities(session) == []

    query = session.queries[-1]
    assert "NOT n:CorpusSource" in query
    assert LEDGER_RELATION_PATTERN in query


def test_consolidation_merge_excludes_ledger_graph() -> None:
    session = _EmptySession()

    tier1_lemmatize.merge_group(session, ["a", "b"], "name", False)

    query = session.queries[-1]
    assert ":__Entity__" in query
    assert "CorpusSource" in query
    assert LEDGER_RELATION_PATTERN in query


def test_tier1_merge_requires_every_requested_entity() -> None:
    session = _EmptySession()

    tier1_lemmatize.merge_group(session, ["a", "b"], "name", False)

    assert "size(nodes) = size($eids)" in session.queries[-1]
