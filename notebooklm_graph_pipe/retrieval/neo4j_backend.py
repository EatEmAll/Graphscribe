from __future__ import annotations

import re
from typing import Any, Sequence

from .models import Candidate

_LUCENE_SPECIAL = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')
_LUCENE_OPERATOR = re.compile(r"\b(AND|OR|NOT)\b")


def lucene_query_text(text: str) -> str:
    """Return ``text`` as literal fulltext search terms for Lucene's classic query parser.

    Natural-language questions often contain query syntax (``/``, ``:``, quotes, parentheses).
    Escaping every special character and lowercasing the uppercase boolean operators makes
    the parser treat them as plain text, so a question can never fail the whole call.
    Returns an empty string when no searchable term remains.
    """
    if not re.search(r"\w", text):
        return ""
    escaped = _LUCENE_SPECIAL.sub(r"\\\1", text)
    return _LUCENE_OPERATOR.sub(lambda match: match.group(1).lower(), escaped)


class Neo4jRetrievalBackend:
    def __init__(
        self,
        driver: Any,
        database: str,
        corpus_id: str,
        *,
        retrieval_unit: str = "chunk",
        vector_index: str = "chunk_embedding_v1",
        keyword_index: str = "chunk_keyword_v1",
    ):
        if retrieval_unit not in {"chunk", "parent"}:
            raise ValueError(f"Unsupported retrieval unit: {retrieval_unit}")
        if any(not re.fullmatch(r"[A-Za-z0-9_]+", name) for name in (vector_index, keyword_index)):
            raise ValueError("Retrieval index names may contain only letters, digits, and underscores.")
        self.driver = driver
        self.database = database
        self.corpus_id = corpus_id
        self.retrieval_unit = retrieval_unit
        self.vector_index = vector_index
        self.keyword_index = keyword_index

    def _retrieval_match(self) -> str:
        if self.retrieval_unit == "parent":
            return (
                "MATCH (corpus:Corpus {id: $corpus_id})-[:HAS_DOCUMENT]->(document:Document)"
                "-[:ACTIVE_REVISION]->(revision:DocumentRevision)-[:HAS_PARENT]->(unit:ParentChunk)"
            )
        return (
            "MATCH (corpus:Corpus {id: $corpus_id})-[:HAS_DOCUMENT]->(document:Document)"
            "-[:ACTIVE_REVISION]->(revision:DocumentRevision)<-[:IN_REVISION]-(unit:Chunk)"
        )

    def _candidate_projection(self) -> str:
        if self.retrieval_unit == "parent":
            return (
                "unit.id AS chunk_id, unit.id AS parent_id, unit.text AS text, "
                "document.id AS document_id, document.title AS title, document.source_uri AS source_uri, "
                "unit.page_start AS page_start, unit.page_end AS page_end, "
                "unit.timestamp_start_ms AS timestamp_start_ms, "
                "unit.timestamp_end_ms AS timestamp_end_ms, unit.section_path AS section_path"
            )
        return (
            "unit.id AS chunk_id, unit.parent_id AS parent_id, unit.text AS text, "
            "document.id AS document_id, document.title AS title, document.source_uri AS source_uri, "
            "unit.page_start AS page_start, unit.page_end AS page_end, "
            "unit.timestamp_start_ms AS timestamp_start_ms, "
            "unit.timestamp_end_ms AS timestamp_end_ms, unit.section_path AS section_path"
        )

    def _session(self):
        return self.driver.session(database=self.database)

    def active_revision_ids(self) -> list[str]:
        with self._session() as session:
            return [
                str(row["revision_id"])
                for row in session.run(
                    """
                    MATCH (:Corpus {id: $corpus_id})-[:HAS_DOCUMENT]->(:Document)
                          -[:ACTIVE_REVISION]->(revision:DocumentRevision)
                    RETURN DISTINCT revision.id AS revision_id ORDER BY revision_id
                    """,
                    corpus_id=self.corpus_id,
                )
            ]

    @staticmethod
    def _candidate(row: dict[str, Any]) -> Candidate:
        return Candidate(
            chunk_id=str(row["chunk_id"]),
            document_id=str(row["document_id"]),
            parent_id=str(row["parent_id"]),
            text=str(row.get("text") or ""),
            title=str(row.get("title") or ""),
            source_uri=str(row.get("source_uri") or ""),
            page_start=row.get("page_start"),
            page_end=row.get("page_end"),
            timestamp_start_ms=row.get("timestamp_start_ms"),
            timestamp_end_ms=row.get("timestamp_end_ms"),
            section_path=tuple(row.get("section_path") or ()),
        )

    @staticmethod
    def _filters(filters: dict[str, Any] | None) -> dict[str, Any]:
        value = filters or {}
        return {
            "document_ids": list(value.get("document_ids") or []),
            "source_types": list(value.get("source_types") or []),
            "language": value.get("language"),
        }

    def vector_search(
        self,
        embedding: Sequence[float],
        limit: int,
        filters: dict[str, Any] | None = None,
    ) -> list[Candidate]:
        filter_values = self._filters(filters)
        retrieval_match = self._retrieval_match()
        projection = self._candidate_projection()
        with self._session() as session:
            query_limit = max(limit * 3, limit)
            total_indexed: int | None = None
            while True:
                rows = list(
                    session.run(
                        f"""
                        CALL db.index.vector.queryNodes('{self.vector_index}', $query_limit, $embedding)
                        YIELD node AS unit, score
                        {retrieval_match}
                        WHERE revision.vector_ready = true AND document.status = 'READY'
                          AND ($document_ids = [] OR document.id IN $document_ids)
                          AND ($source_types = [] OR document.source_type IN $source_types)
                          AND ($language IS NULL OR document.language = $language)
                        RETURN {projection}, score
                        ORDER BY score DESC
                        LIMIT $limit
                        """,
                        query_limit=query_limit,
                        embedding=list(embedding),
                        limit=limit,
                        corpus_id=self.corpus_id,
                        **filter_values,
                    )
                )
                candidates = [self._candidate(dict(row)) for row in rows]
                if len(candidates) >= limit:
                    return candidates
                if total_indexed is None:
                    count_row = session.run(
                        f"MATCH (n:{'ParentChunk' if self.retrieval_unit == 'parent' else 'Chunk'}) "
                        "WHERE n.embedding IS NOT NULL RETURN count(n) AS count"
                    ).single()
                    if count_row is None:
                        return candidates
                    total_indexed = int(count_row["count"])
                if query_limit >= total_indexed:
                    return candidates
                query_limit = min(total_indexed, query_limit * 4)

    def lexical_search(self, query: str, limit: int, filters: dict[str, Any] | None = None) -> list[Candidate]:
        search_text = lucene_query_text(query)
        if not search_text:
            return []
        filter_values = self._filters(filters)
        retrieval_match = self._retrieval_match()
        projection = self._candidate_projection()
        with self._session() as session:
            query_limit = max(limit * 3, limit)
            total_indexed: int | None = None
            while True:
                rows = list(
                    session.run(
                        f"""
                        CALL db.index.fulltext.queryNodes('{self.keyword_index}', $search_text, {{limit: $query_limit}})
                        YIELD node AS unit, score
                        {retrieval_match}
                        WHERE revision.vector_ready = true AND document.status = 'READY'
                          AND ($document_ids = [] OR document.id IN $document_ids)
                          AND ($source_types = [] OR document.source_type IN $source_types)
                          AND ($language IS NULL OR document.language = $language)
                        RETURN {projection}, score
                        ORDER BY score DESC
                        LIMIT $limit
                        """,
                        search_text=search_text,
                        query_limit=query_limit,
                        limit=limit,
                        corpus_id=self.corpus_id,
                        **filter_values,
                    )
                )
                candidates = [self._candidate(dict(row)) for row in rows]
                if len(candidates) >= limit:
                    return candidates
                if total_indexed is None:
                    count_row = session.run(
                        f"MATCH (n:{'ParentChunk' if self.retrieval_unit == 'parent' else 'Chunk'}) "
                        "WHERE n.text IS NOT NULL RETURN count(n) AS count"
                    ).single()
                    if count_row is None:
                        return candidates
                    total_indexed = int(count_row["count"])
                if query_limit >= total_indexed:
                    return candidates
                query_limit = min(total_indexed, query_limit * 4)

    def parent_contexts(self, parent_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        with self._session() as session:
            rows = session.run(
                """
                UNWIND $parent_ids AS parent_id
                MATCH (corpus:Corpus {id: $corpus_id})-[:HAS_DOCUMENT]->(document:Document)-[:ACTIVE_REVISION]->(revision:DocumentRevision)-[:HAS_PARENT]->(parent:ParentChunk {id: parent_id})
                WHERE revision.vector_ready = true AND document.status = 'READY'
                RETURN parent.id AS parent_id, parent.text AS text,
                       parent.page_start AS page_start, parent.page_end AS page_end,
                       parent.timestamp_start_ms AS timestamp_start_ms,
                       parent.timestamp_end_ms AS timestamp_end_ms,
                       parent.section_path AS section_path,
                       document.id AS document_id, document.title AS title, document.source_uri AS source_uri
                """,
                parent_ids=list(parent_ids),
                corpus_id=self.corpus_id,
            )
            return {str(row["parent_id"]): dict(row) for row in rows}

    def document_titles(self, document_ids: Sequence[str]) -> dict[str, dict[str, str]]:
        """Map each of this corpus's named documents to its title and source URI."""
        with self._session() as session:
            rows = session.run(
                """
                MATCH (:Corpus {id: $corpus_id})-[:HAS_DOCUMENT]->(document:Document)
                WHERE document.id IN $document_ids
                RETURN document.id AS document_id, document.title AS title, document.source_uri AS source_uri
                """,
                corpus_id=self.corpus_id,
                document_ids=list(document_ids),
            )
            return {
                str(row["document_id"]): {
                    "title": str(row["title"] or ""),
                    "source_uri": str(row["source_uri"] or ""),
                }
                for row in rows
            }
