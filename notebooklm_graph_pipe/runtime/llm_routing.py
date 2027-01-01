from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

SINGLE_PROMPT_CLIENTS = {"genai", "openai", "codex", "claude"}
ANSWER_ROLE = "single_prompt.answer"
COMMUNITY_REPORT_ROLE = "single_prompt.community_report"
GLOBAL_MAP_ROLE = "single_prompt.global_map"
GLOBAL_REDUCE_ROLE = "single_prompt.global_reduce"
DRIFT_PLANNER_ROLE = "single_prompt.drift_planner"
PROMPT_TUNING_ROLE = "single_prompt.prompt_tuning"
CLAIM_EXTRACTION_ROLE = "single_prompt.claim_extraction"
GRAPH_EXTRACTION_ROLE = "single_prompt.graph_extraction"
EVALUATION_JUDGE_ROLE = "single_prompt.evaluation_judge"
EVALUATION_QUESTION_ROLE = "single_prompt.evaluation_question_generation"

GRAPH_BUILD_EMBEDDING_ROLE = "embeddings.graph_build"


@dataclass(frozen=True)
class PromptRoleConfig:
    client: str
    model: str
    reasoning_effort: str | None = None
    # argv of an external judge, for the "command" client only.
    command: tuple[str, ...] = ()


@dataclass(frozen=True)
class EmbeddingRoleConfig:
    client: str
    model: str
    dimension: int | None = None


def api_key_env_var_for_client(client: str) -> str | None:
    return {
        "genai": "GOOGLE_API_KEY",
        "openai": "OPENAI_API_KEY",
    }.get(client)


@lru_cache(maxsize=16)
def _load_config(path: str) -> dict[str, Any]:
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("LLM routing config must be a JSON object.")
    return payload


def load_routing_config(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    return _load_config(str(Path(path).resolve()))


def _lookup_role(config: dict[str, Any], role: str) -> dict[str, Any] | None:
    current: Any = config
    for part in role.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    if current is None:
        return None
    if not isinstance(current, dict):
        raise ValueError(f"Role '{role}' must be configured as a JSON object.")
    return current


def _normalize_client(value: Any, *, allowed: set[str], role: str) -> str:
    client = str(value or "").strip().lower()
    if not client:
        raise ValueError(f"Role '{role}' has no default model; set its client and model in the LLM routing config.")
    if client not in allowed:
        raise ValueError(f"Role '{role}' has unsupported client '{value}'.")
    return client


def resolve_prompt_role(
    config_path: str | None,
    role: str,
    *,
    default_client: str | None = None,
    default_model: str | None = None,
    default_reasoning_effort: str | None = None,
) -> PromptRoleConfig:
    config = load_routing_config(config_path)
    raw = _lookup_role(config, role) or {}
    # "none" leaves a step without a model call, which only graph extraction supports. "command"
    # hands the step to an external program, which only the evaluation judge supports.
    allowed = SINGLE_PROMPT_CLIENTS | {GRAPH_EXTRACTION_ROLE: {"none"}, EVALUATION_JUDGE_ROLE: {"command"}}.get(
        role, set()
    )
    client = _normalize_client(raw.get("client", default_client), allowed=allowed, role=role)
    command: tuple[str, ...] = ()
    if client == "command":
        argv = raw.get("command")
        if not isinstance(argv, list) or not argv or not all(isinstance(item, str) and item for item in argv):
            raise ValueError(f"Role '{role}' command must be a non-empty JSON array of strings.")
        command = tuple(argv)
    if client in {"none", "command"}:
        default_model = client
    model = str(raw.get("model", default_model) or "").strip()
    if not model:
        raise ValueError(f"Role '{role}' must define a non-empty model.")
    inherited_effort = default_reasoning_effort if client == default_client else None
    reasoning_effort_raw = raw.get("reasoning_effort", inherited_effort)
    reasoning_effort = str(reasoning_effort_raw).strip().lower() if reasoning_effort_raw is not None else None
    if reasoning_effort not in {None, "low", "medium", "high", "xhigh"}:
        raise ValueError(f"Role '{role}' has invalid reasoning_effort '{reasoning_effort_raw}'.")
    if reasoning_effort and client not in {"codex", "claude"}:
        raise ValueError(f"Role '{role}' can only set reasoning_effort for a subscription CLI client.")
    if client == "claude" and reasoning_effort == "xhigh":
        raise ValueError(f"Role '{role}' cannot use xhigh reasoning_effort with Claude CLI.")
    return PromptRoleConfig(client=client, model=model, reasoning_effort=reasoning_effort, command=command)


def resolve_graph_build_embedding(
    *,
    config_path: str | None,
    embedding_provider: str | None,
    embedding_model: str | None,
    default_provider: str,
    default_model: str,
) -> EmbeddingRoleConfig:
    config = load_routing_config(config_path)
    raw = _lookup_role(config, GRAPH_BUILD_EMBEDDING_ROLE) or {}
    explicit_provider = str(embedding_provider or "").strip()
    explicit_model = str(embedding_model or "").strip()
    client = explicit_provider or str(raw.get("client", default_provider)).strip()
    model = explicit_model or str(raw.get("model", default_model)).strip()
    if not client:
        raise ValueError(f"Role '{GRAPH_BUILD_EMBEDDING_ROLE}' must define a non-empty client.")
    if not model:
        raise ValueError(f"Role '{GRAPH_BUILD_EMBEDDING_ROLE}' must define a non-empty model.")
    if explicit_provider or explicit_model:
        return EmbeddingRoleConfig(client=client, model=model, dimension=None)
    dimension_raw = raw.get("dimension")
    dimension = None
    if dimension_raw is not None:
        try:
            dimension = int(dimension_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Role '{GRAPH_BUILD_EMBEDDING_ROLE}' has invalid dimension '{dimension_raw}'.") from exc
        if dimension <= 0:
            raise ValueError(f"Role '{GRAPH_BUILD_EMBEDDING_ROLE}' must define a positive dimension.")
    return EmbeddingRoleConfig(
        client=client,
        model=model,
        dimension=dimension,
    )


def missing_required_env_vars(*clients: str) -> list[str]:
    missing: list[str] = []
    seen: set[str] = set()
    for client in clients:
        env_var = api_key_env_var_for_client(client)
        if not env_var or env_var in seen:
            continue
        seen.add(env_var)
        if not os.environ.get(env_var):
            missing.append(env_var)
    return missing
