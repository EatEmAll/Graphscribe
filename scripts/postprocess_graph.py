#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from contextlib import contextmanager
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from notebooklm_graph_pipe.runtime.graph_builder_runtime import GraphBuilderAPI
from notebooklm_graph_pipe.runtime.dataset_registry import load_dataset_entry
from notebooklm_graph_pipe.runtime.llm_routing import (
    missing_required_env_vars,
    resolve_graph_build_embedding,
)

DEFAULT_NEO4J_URI = "bolt://127.0.0.1:7687"
DEFAULT_NEO4J_USER = "neo4j"
DEFAULT_NEO4J_PASSWORD = "password123"
DEFAULT_NEO4J_DATABASE = "neo4j"
POSTPROCESS_TASKS = ["enable_hybrid_search_and_fulltext_search_in_bloom"]


class WorkflowError(RuntimeError):
    pass


def log(message: str) -> None:
    print(f"[postprocess_graph] {message}")


@contextmanager
def _temporary_embedding_dimension_override(dimension: int | None):
    original = os.environ.get("EMBEDDING_DIMENSION_OVERRIDE")
    try:
        if dimension is None:
            os.environ.pop("EMBEDDING_DIMENSION_OVERRIDE", None)
        else:
            os.environ["EMBEDDING_DIMENSION_OVERRIDE"] = str(dimension)
        yield
    finally:
        if original is None:
            os.environ.pop("EMBEDDING_DIMENSION_OVERRIDE", None)
        else:
            os.environ["EMBEDDING_DIMENSION_OVERRIDE"] = original


def run_backend_postprocess(
    api: GraphBuilderAPI,
    *,
    embedding_provider: str,
    embedding_model: str,
) -> None:
    if not api.health_check():
        raise WorkflowError("Neo4j graph runtime health check failed.")

    response = api.connect(embedding_provider, embedding_model)
    if response.get("status") != "Success":
        raise WorkflowError(f"Neo4j connection failed: {response.get('message', response)}")

    log(f"Running graph index tasks: {', '.join(POSTPROCESS_TASKS)}")
    response = api.post_processing(POSTPROCESS_TASKS, embedding_provider, embedding_model)
    if response.get("status") != "Success":
        raise WorkflowError(f"Graph index setup failed: {response.get('message', response)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the graph indexes.")
    parser.add_argument("--dataset-key", help="Optional dataset key from a local registry JSON")
    parser.add_argument("--registry-path", help="Path to an optional local dataset registry JSON")
    parser.add_argument("--neo4j-uri", default=os.environ.get("NEO4J_URI", DEFAULT_NEO4J_URI), help="Neo4j Bolt URI")
    parser.add_argument("--neo4j-user", default=os.environ.get("NEO4J_USERNAME", DEFAULT_NEO4J_USER), help="Neo4j username")
    parser.add_argument("--neo4j-password", default=os.environ.get("NEO4J_PASSWORD", DEFAULT_NEO4J_PASSWORD), help="Neo4j password (prefer NEO4J_PASSWORD)")
    parser.add_argument("--neo4j-database", default=os.environ.get("NEO4J_DATABASE", DEFAULT_NEO4J_DATABASE), help="Neo4j database name")
    parser.add_argument("--embedding-provider", default=None, help="Embedding provider override")
    parser.add_argument("--embedding-model", default=None, help="Embedding model override")
    parser.add_argument("--llm-routing-config", default=None, help="Optional JSON config for role-based LLM routing")
    args = parser.parse_args()

    if args.dataset_key:
        try:
            entry = load_dataset_entry(args.dataset_key, args.registry_path)
        except ValueError as exc:
            parser.error(str(exc))
        if args.neo4j_uri == DEFAULT_NEO4J_URI:
            args.neo4j_uri = entry.neo4j.uri
        if args.neo4j_user == DEFAULT_NEO4J_USER:
            args.neo4j_user = entry.neo4j.username
        if args.neo4j_password == DEFAULT_NEO4J_PASSWORD:
            args.neo4j_password = entry.neo4j.password
        if args.neo4j_database == DEFAULT_NEO4J_DATABASE:
            args.neo4j_database = entry.neo4j.database
    return args


def main() -> int:
    args = parse_args()
    graph_build_embedding = resolve_graph_build_embedding(
        config_path=args.llm_routing_config,
        embedding_provider=args.embedding_provider,
        embedding_model=args.embedding_model,
        default_provider="sentence-transformer",
        default_model="all-MiniLM-L6-v2",
    )
    missing_graph_build_envs = missing_required_env_vars(graph_build_embedding.client)
    if missing_graph_build_envs:
        raise WorkflowError(f"Missing required environment variables: {', '.join(missing_graph_build_envs)}")
    api = GraphBuilderAPI(
        neo4j_uri=args.neo4j_uri,
        neo4j_user=args.neo4j_user,
        neo4j_password=args.neo4j_password,
        neo4j_database=args.neo4j_database,
    )
    api.preflight_capabilities()
    with _temporary_embedding_dimension_override(graph_build_embedding.dimension):
        run_backend_postprocess(
            api,
            embedding_provider=graph_build_embedding.client,
            embedding_model=graph_build_embedding.model,
        )
    log("Post-processing workflow completed successfully.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except WorkflowError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
