from __future__ import annotations

import json
from pathlib import Path

import pytest

from notebooklm_graph_pipe.paths import LOCAL_MODEL_DIR
import notebooklm_graph_pipe.runtime.llm_routing as routing
from src.shared import common_fn


def _write_config(tmp_path: Path, payload: dict) -> str:
    path = tmp_path / "llm-routing.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_resolve_graph_build_embedding_uses_role_config(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "embeddings": {
                "graph_build": {
                    "client": "openai",
                    "model": "text-embedding-3-large",
                    "dimension": 1024,
                }
            }
        },
    )

    resolved = routing.resolve_graph_build_embedding(
        config_path=config_path,
        embedding_provider=None,
        embedding_model=None,
        default_provider="sentence-transformer",
        default_model="all-MiniLM-L6-v2",
    )

    assert resolved.client == "openai"
    assert resolved.model == "text-embedding-3-large"
    assert resolved.dimension == 1024


def test_resolve_graph_build_embedding_merges_partial_cli_override_and_clears_dimension(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "embeddings": {
                "graph_build": {
                    "client": "openai",
                    "model": "text-embedding-3-small",
                    "dimension": 1536,
                }
            }
        },
    )

    resolved = routing.resolve_graph_build_embedding(
        config_path=config_path,
        embedding_provider="genai",
        embedding_model=None,
        default_provider="sentence-transformer",
        default_model="all-MiniLM-L6-v2",
    )

    assert resolved.client == "genai"
    assert resolved.model == "text-embedding-3-small"
    assert resolved.dimension is None


def test_resolve_graph_build_embedding_accepts_legacy_default_provider_without_config() -> None:
    resolved = routing.resolve_graph_build_embedding(
        config_path=None,
        embedding_provider=None,
        embedding_model=None,
        default_provider="sentence-transformer",
        default_model="all-MiniLM-L6-v2",
    )

    assert resolved.client == "sentence-transformer"
    assert resolved.model == "all-MiniLM-L6-v2"
    assert resolved.dimension is None


def test_resolve_graph_build_embedding_applies_cli_override_without_validating_legacy_default() -> None:
    resolved = routing.resolve_graph_build_embedding(
        config_path=None,
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        default_provider="sentence-transformer",
        default_model="all-MiniLM-L6-v2",
    )

    assert resolved.client == "openai"
    assert resolved.model == "text-embedding-3-small"
    assert resolved.dimension is None


def test_resolve_prompt_role_rejects_unknown_client(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "single_prompt": {
                "answer": {
                    "client": "anthropic",
                    "model": "bad",
                }
            }
        },
    )

    with pytest.raises(ValueError, match="unsupported client"):
        routing.resolve_prompt_role(
            config_path,
            routing.ANSWER_ROLE,
            default_client="genai",
            default_model="gemini-3.1-flash-lite-preview",
        )


def test_resolve_prompt_role_accepts_subscription_client_effort(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "single_prompt": {
                "answer": {
                    "client": "codex",
                    "model": "gpt-5.6-luna",
                    "reasoning_effort": "medium",
                }
            }
        },
    )

    resolved = routing.resolve_prompt_role(
        config_path,
        routing.ANSWER_ROLE,
        default_client="genai",
        default_model="gemini-3-flash-preview",
    )

    assert resolved == routing.PromptRoleConfig(
        client="codex",
        model="gpt-5.6-luna",
        reasoning_effort="medium",
    )


def test_resolve_prompt_role_rejects_effort_for_api_client(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "single_prompt": {
                "answer": {
                    "client": "openai",
                    "model": "gpt-6-luna",
                    "reasoning_effort": "low",
                }
            }
        },
    )

    with pytest.raises(ValueError, match="subscription CLI"):
        routing.resolve_prompt_role(
            config_path,
            routing.ANSWER_ROLE,
            default_client="genai",
            default_model="gemini-3.1-flash-lite-preview",
        )


def test_sentence_transformer_model_path_is_repo_anchored(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        common_fn,
        "_ensure_sentence_transformer_model_downloaded",
        lambda model_name, model_path: captured.update({"model_name": model_name, "model_path": model_path}),
    )
    monkeypatch.setattr(common_fn, "HuggingFaceEmbeddings", lambda model_name: {"model_name": model_name})
    common_fn._embedding_instances.clear()
    common_fn._embedding_locks.clear()

    embeddings = common_fn._get_sentence_transformer_embedding("all-MiniLM-L6-v2")

    assert embeddings == {"model_name": str(LOCAL_MODEL_DIR)}
    assert captured["model_path"] == str(LOCAL_MODEL_DIR)


def test_only_the_evaluation_judge_can_be_a_command(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "single_prompt": {
                "evaluation_judge": {"client": "command", "command": ["/opt/judge", "--fixed"]},
                "answer": {"client": "command", "command": ["/opt/judge"]},
            }
        },
    )

    judge = routing.resolve_prompt_role(config_path, routing.EVALUATION_JUDGE_ROLE, default_client="codex")

    assert judge == routing.PromptRoleConfig("command", "command", command=("/opt/judge", "--fixed"))
    with pytest.raises(ValueError, match="unsupported client"):
        routing.resolve_prompt_role(config_path, routing.ANSWER_ROLE, default_client="genai", default_model="m")


@pytest.mark.parametrize("command", [None, [], "judge --fixed", ["judge", ""]])
def test_a_command_judge_needs_an_argument_list(tmp_path: Path, command: object) -> None:
    config_path = _write_config(
        tmp_path, {"single_prompt": {"evaluation_judge": {"client": "command", "command": command}}}
    )

    with pytest.raises(ValueError, match="JSON array of strings"):
        routing.resolve_prompt_role(config_path, routing.EVALUATION_JUDGE_ROLE, default_client="codex")
