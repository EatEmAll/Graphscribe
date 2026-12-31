from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
from google import genai
from google.genai import types
from openai import OpenAI

from .model_executor import ModelQuotaError

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
# Route decision requests only to providers that neither collect nor retain request data.
OPENROUTER_DECISIONS_PROVIDER: dict[str, Any] = {"data_collection": "deny", "zdr": True}
# The openrouter_json client asks for JSON output and uses only providers that do not collect request data.
OPENROUTER_JSON_PROVIDER: dict[str, Any] = {"data_collection": "deny"}
CODEX_CLI_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"payload": {"type": "string"}},
    "required": ["payload"],
    "additionalProperties": False,
}
DEFAULT_CLI_TIMEOUT_SECONDS = 600.0
# A subscription CLI reads untrusted source text, so only these variables reach it: no provider
# key or database credential does.
CLI_ENV_ALLOWLIST = (
    "HOME", "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TEMP", "TMP", "CODEX_HOME", "CLAUDE_CONFIG_DIR",
    "SYSTEMROOT", "SystemRoot", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "PATHEXT", "COMSPEC",
)
CLI_CONCURRENCY = 2
_CLI_SLOTS = threading.BoundedSemaphore(CLI_CONCURRENCY)
_CALL_LOG_LOCK = threading.Lock()
# Codex tools and integrations that a call never needs. Code mode stays enabled, because without it
# Codex offers a plain shell tool; what it can still reach is limited by the permission profile.
CODEX_DISABLED_FEATURES = (
    "shell_tool", "unified_exec", "view_image", "apps", "plugins", "hooks", "multi_agent", "browser_use",
    "browser_use_external", "browser_use_full_cdp_access", "computer_use", "image_generation", "in_app_browser",
    "skill_mcp_dependency_install", "tool_suggest", "goals", "sleep_tool",
)
# Deny by default: no host file beyond the platform's minimum, no write and no network.
CODEX_PERMISSION_PROFILE = (
    'permissions.graphscribe={filesystem={":minimal"="read"}, network={enabled=false}}'
)
CODEX_SETTINGS = (
    'approval_policy="never"',
    'shell_environment_policy.inherit="none"',
    "project_doc_max_bytes=0",
    "skills.include_instructions=false",
    "skills.bundled.enabled=false",
    "memories.generate_memories=false",
    "mcp_servers={}",
    'default_permissions="graphscribe"',
    CODEX_PERMISSION_PROFILE,
)
# Item types a Codex call may report. Anything else is a tool at work.
CODEX_ALLOWED_ITEMS = frozenset({"agent_message", "reasoning", "error"})
# Read only in a CLI's own report of a failed call, never in a model's answer.
_QUOTA_PATTERN = re.compile(
    r"usage[ _-]?limit|rate[ _-]?limit|session[ _-]?limit|weekly[ _-]?limit|hit your [\w-]* ?limit|"
    r"limit reached|out of (extra )?usage|insufficient_quota|quota|\b429\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SubscriptionCliClient:
    name: str
    executable: str
    timeout_seconds: float = DEFAULT_CLI_TIMEOUT_SECONDS


@dataclass(frozen=True)
class OpenRouterDecisionsClient:
    """OpenRouter decision models (typed questions in, probabilities out) on the alpha Decisions API."""

    api_key: str = field(repr=False)
    timeout_seconds: float = 60.0


def request_decisions(
    client: OpenRouterDecisionsClient,
    *,
    model_name: str,
    state: Any,
    questions: dict[str, Any],
) -> dict[str, Any]:
    """Return the answers object for one Decisions API request; raises on an HTTP error."""
    response = httpx.post(
        OPENROUTER_DECISIONS_URL,
        json={"model": model_name, "state": state, "questions": questions, "provider": OPENROUTER_DECISIONS_PROVIDER},
        headers={"Authorization": f"Bearer {client.api_key}"},
        timeout=client.timeout_seconds,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Decisions API returned {response.status_code}: {response.text[:300]}")
    answers = response.json().get("answers")
    if not isinstance(answers, dict):
        raise RuntimeError("Decisions API response has no answers object.")
    return answers


@dataclass(frozen=True)
class CliResponse:
    output_text: str
    usage: dict[str, Any] | None = None


def extract_response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str):
        return output_text.strip()
    text = getattr(response, "text", None)
    return text.strip() if isinstance(text, str) else ""


def parse_json_object(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return None
    return payload if isinstance(payload, dict) else None


def stable_json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def make_cache_key(*, namespace: str, payload: Any) -> str:
    digest = hashlib.sha256()
    digest.update(namespace.encode("utf-8"))
    digest.update(b":")
    digest.update(stable_json_dumps(payload).encode("utf-8"))
    return digest.hexdigest()


class JsonDiskCache:
    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self.records: dict[str, Any] = {}
        self.hits = 0
        self._dirty = False
        self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"  Warning: failed to load cache '{self.path}': {exc}")
            return

        if isinstance(payload, dict) and isinstance(payload.get("records"), dict):
            self.records = payload["records"]
            return
        if isinstance(payload, dict):
            self.records = payload
            return
        print(f"  Warning: cache '{self.path}' did not contain a JSON object.")

    def get(self, key: str) -> Any | None:
        value = self.records.get(key)
        if value is not None:
            self.hits += 1
        return value

    def set(self, key: str, value: Any) -> None:
        if self.records.get(key) == value:
            return
        self.records[key] = value
        self._dirty = True

    def save(self) -> None:
        if self.path is None or not self._dirty:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps({"records": self.records}, ensure_ascii=True, sort_keys=True, indent=2),
                encoding="utf-8",
            )
            self._dirty = False
        except Exception as exc:
            print(f"  Warning: failed to save cache '{self.path}': {exc}")


def is_transient_model_error(exc: Exception) -> bool:
    message = str(exc).lower()
    transient_markers = (
        "getaddrinfo failed",
        "temporarily unavailable",
        "connection reset",
        "connection aborted",
        "connection refused",
        "deadline",
        "timed out",
        "timeout",
        "429",
        "503",
        "rate limit",
        "service unavailable",
        "unavailable",
        "socket",
    )
    return any(marker in message for marker in transient_markers)


def generate_json_payload(
    client: Any,
    *,
    client_name: str = "genai",
    model_name: str,
    prompt: str,
    system_instruction: str,
    max_output_tokens: int,
    temperature: float = 0.0,
    reasoning_effort: str | None = None,
    max_attempts: int = 1,
    retry_sleep_seconds: float = 0.0,
    retry_on_exception: Callable[[Exception], bool] | None = None,
    response_schema: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    last_error = "Invalid or empty JSON response"
    attempts = max(max_attempts, 1)
    for attempt in range(1, attempts + 1):
        started = time.monotonic()
        call = (client_name, model_name, reasoning_effort, started)
        try:
            response = _generate_structured_response(
                client,
                client_name=client_name,
                model_name=model_name,
                prompt=prompt,
                system_instruction=system_instruction,
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                response_schema=response_schema,
            )
        except Exception as exc:
            _log_call(*call, source=exc, error_type=type(exc).__name__)
            if isinstance(exc, ModelQuotaError):
                raise
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < attempts and (retry_on_exception is None or retry_on_exception(exc)):
                if retry_sleep_seconds > 0:
                    time.sleep(retry_sleep_seconds * attempt)
                continue
            return None, f"Model request failed after retries: {last_error}"

        payload = parse_json_object(extract_response_text(response))
        _log_call(*call, source=response, error_type=None if payload is not None else "InvalidJSON")
        if payload is not None:
            return payload, ""

        if attempt < attempts and retry_sleep_seconds > 0:
            time.sleep(retry_sleep_seconds * attempt)

    return None, last_error


def _token_usage(source: Any) -> dict[str, Any]:
    """Token counts of one response or failed CLI call; input includes the cached part."""
    usage = getattr(source, "usage", None)
    if isinstance(usage, dict):
        return usage
    if usage is not None:
        details = getattr(usage, "input_tokens_details", None)
        return {
            "input_tokens": getattr(usage, "input_tokens", None),
            "cached_input_tokens": getattr(details, "cached_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
        }
    gemini = getattr(source, "usage_metadata", None)
    if gemini is None:
        return {}
    output = (getattr(gemini, "candidates_token_count", None) or 0) + (
        getattr(gemini, "thoughts_token_count", None) or 0
    )
    return {
        "input_tokens": getattr(gemini, "prompt_token_count", None),
        "cached_input_tokens": getattr(gemini, "cached_content_token_count", None),
        "output_tokens": output,
    }


def _log_call(
    client_name: str,
    model_name: str,
    reasoning_effort: str | None,
    started: float,
    *,
    source: Any,
    error_type: str | None,
) -> None:
    """Append one call to LLM_CALL_LOG: who answered and what it cost, never prompt or answer text."""
    path = os.environ.get("LLM_CALL_LOG")
    if not path:
        return
    record = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "client": client_name,
        "model": model_name,
        "effort": reasoning_effort,
        "ok": error_type is None,
        "error_type": error_type,
        "seconds": round(time.monotonic() - started, 3),
        "input_tokens": None,
        "cached_input_tokens": None,
        "output_tokens": None,
        **_token_usage(source),
    }
    target = Path(path)
    with _CALL_LOG_LOCK:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")


def build_openai_compatible_client(*, api_key: str, base_url: str | None = None) -> OpenAI:
    kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def build_single_prompt_clients(*client_names: str) -> dict[str, Any]:
    clients: dict[str, Any] = {}
    for raw_client_name in client_names:
        client_name = raw_client_name.strip().lower()
        if not client_name or client_name in clients:
            continue
        if client_name == "genai":
            api_key = os.environ.get("GOOGLE_API_KEY", "")
            if not api_key:
                raise RuntimeError("Set GOOGLE_API_KEY environment variable.")
            clients[client_name] = genai.Client(api_key=api_key)
            continue
        if client_name == "openai":
            api_key = os.environ.get("OPENAI_API_KEY", "")
            if not api_key:
                raise RuntimeError("Set OPENAI_API_KEY environment variable.")
            clients[client_name] = build_openai_compatible_client(api_key=api_key)
            continue
        if client_name in {"openrouter", "openrouter_json"}:
            api_key = os.environ.get("OPENROUTER_API_KEY", "")
            if not api_key:
                raise RuntimeError("Set OPENROUTER_API_KEY environment variable.")
            clients[client_name] = build_openai_compatible_client(api_key=api_key, base_url=OPENROUTER_BASE_URL)
            continue
        if client_name == "openrouter_decisions":
            api_key = os.environ.get("OPENROUTER_API_KEY", "")
            if not api_key:
                raise RuntimeError("Set OPENROUTER_API_KEY environment variable.")
            clients[client_name] = OpenRouterDecisionsClient(api_key=api_key)
            continue
        if client_name in {"codex", "claude"}:
            executable = shutil.which(client_name)
            if not executable:
                raise RuntimeError(f"Install the {client_name} CLI and ensure it is available on PATH.")
            timeout_raw = os.environ.get("LLM_CLI_TIMEOUT_SECONDS", str(DEFAULT_CLI_TIMEOUT_SECONDS))
            try:
                timeout_seconds = float(timeout_raw)
            except ValueError as exc:
                raise RuntimeError("LLM_CLI_TIMEOUT_SECONDS must be a number.") from exc
            if timeout_seconds <= 0:
                raise RuntimeError("LLM_CLI_TIMEOUT_SECONDS must be positive.")
            clients[client_name] = SubscriptionCliClient(
                name=client_name,
                executable=executable,
                timeout_seconds=timeout_seconds,
            )
            continue
        raise ValueError(f"Unsupported single-prompt client '{raw_client_name}'.")
    return clients


def _generate_structured_response(
    client: Any,
    *,
    client_name: str,
    model_name: str,
    prompt: str,
    system_instruction: str,
    max_output_tokens: int,
    temperature: float,
    reasoning_effort: str | None = None,
    response_schema: dict[str, Any] | None = None,
) -> Any:
    normalized_client = client_name.strip().lower()
    if normalized_client == "genai":
        # Without the schema, Gemini can return a bare JSON array where the caller expects an object.
        return client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                response_mime_type="application/json",
                response_json_schema=response_schema,
            ),
        )
    if normalized_client == "openrouter_json":
        # Mirrors the Gemini path: the role's schema when it has one, otherwise plain JSON mode.
        text_format = (
            {"type": "json_schema", "name": "response", "schema": response_schema, "strict": False}
            if response_schema
            else {"type": "json_object"}
        )
        return client.responses.create(
            model=model_name,
            input=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt},
            ],
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            text={"format": text_format},
            extra_body={"provider": OPENROUTER_JSON_PROVIDER},
        )
    if normalized_client in {"openai", "openrouter"}:
        return client.responses.create(
            model=model_name,
            input=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt},
            ],
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )
    if normalized_client in {"codex", "claude"}:
        if not isinstance(client, SubscriptionCliClient) or client.name != normalized_client:
            raise TypeError(f"Expected a {normalized_client} subscription CLI client.")
        return _generate_cli_response(
            client,
            model_name=model_name,
            prompt=prompt,
            system_instruction=system_instruction,
            reasoning_effort=reasoning_effort,
            response_schema=response_schema,
        )
    raise ValueError(f"Unsupported single-prompt client '{client_name}'.")


def _generate_cli_response(
    client: SubscriptionCliClient,
    *,
    model_name: str,
    prompt: str,
    system_instruction: str,
    reasoning_effort: str | None,
    response_schema: dict[str, Any] | None = None,
) -> CliResponse:
    """Ask a subscription CLI for one JSON object, without tools, user settings or host access."""
    schema_json = json.dumps(response_schema, separators=(",", ":")) if response_schema else None
    run = _generate_codex_response if client.name == "codex" else _generate_claude_response
    with tempfile.TemporaryDirectory(prefix=f"llm-{client.name}-") as temp_dir:
        return run(
            client,
            Path(temp_dir),
            model_name=model_name,
            prompt=prompt,
            system_instruction=system_instruction.strip(),
            reasoning_effort=reasoning_effort,
            schema_json=schema_json,
        )


def _with_usage(error: Exception, usage: dict[str, Any] | None) -> Exception:
    """Keep the tokens a failed call spent, so the call log records them."""
    error.usage = usage
    return error


def _cli_failure(client_name: str, detail: str, message: str, usage: dict[str, Any] | None = None) -> Exception:
    if _QUOTA_PATTERN.search(detail):
        # The CLI's own text can name the account and its reset time, so none of it is kept.
        return _with_usage(ModelQuotaError(f"The {client_name} subscription refused the call for quota."), usage)
    detail = detail.strip()[-500:]
    return _with_usage(RuntimeError(f"{message}: {detail}" if detail else message), usage)


def _generate_codex_response(
    client: SubscriptionCliClient,
    temp_path: Path,
    *,
    model_name: str,
    prompt: str,
    system_instruction: str,
    reasoning_effort: str | None,
    schema_json: str | None,
) -> CliResponse:
    codex_home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    for name in ("AGENTS.md", "AGENTS.override.md"):
        # Codex adds these to every call, and no option turns them off.
        if (codex_home / name).exists():
            raise RuntimeError(f"Codex CLI home holds {name}; set CODEX_HOME to a directory without it.")
    schema_path = temp_path / "output-schema.json"
    output_path = temp_path / "response.json"
    schema_path.write_text(json.dumps(CODEX_CLI_JSON_SCHEMA), encoding="utf-8")
    instruction = (
        "Return only one object matching the supplied schema. Serialize the requested JSON object "
        "as a JSON string in the payload field."
    )
    if schema_json:
        instruction += f"\nThe requested JSON object must satisfy this JSON schema: {schema_json}"
    args = [
        client.executable,
        "exec",
        "--ephemeral",
        "--skip-git-repo-check",
        "--ignore-user-config",
        "--ignore-rules",
        "--strict-config",
        "--no-read-memories",
        "--no-subagents",
        "--web-search",
        "disabled",
        "--color",
        "never",
        "--json",
    ]
    for feature in CODEX_DISABLED_FEATURES:
        args.extend(["--disable", feature])
    settings = list(CODEX_SETTINGS)
    if reasoning_effort:
        settings.append(f'model_reasoning_effort="{reasoning_effort}"')
    for setting in settings:
        args.extend(["-c", setting])
    args.extend([
        "--output-schema", str(schema_path), "--output-last-message", str(output_path), "--model", model_name, "-",
    ])
    completed = _run_cli(
        args,
        prompt=f"{system_instruction}\n\n{instruction}\n\n{prompt.strip()}",
        cwd=temp_path,
        timeout_seconds=client.timeout_seconds,
    )

    events = []
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            event = None
        events.append(event if isinstance(event, dict) else {})
    usage = None
    for event in events:
        if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict):
            usage = {
                name: event["usage"].get(name)
                for name in ("input_tokens", "cached_input_tokens", "output_tokens")
            }
    failures = [event for event in events if event.get("type") in {"error", "turn.failed"}]
    if completed.returncode != 0 or any(event.get("type") == "turn.failed" for event in failures):
        reported = " ".join(
            str(event.get("message") or (event.get("error") or {}).get("message") or "") for event in failures
        )
        raise _cli_failure(
            "codex",
            reported.strip() or completed.stderr,
            f"codex CLI exited with code {completed.returncode}",
            usage,
        )
    used = sorted({
        str((event.get("item") or {}).get("type"))
        for event in events
        if str(event.get("type", "")).startswith("item.")
        and (event.get("item") or {}).get("type") not in CODEX_ALLOWED_ITEMS
    })
    if used:
        raise _with_usage(
            RuntimeError(f"Codex CLI used a tool ({', '.join(used)}), so the response is refused."), usage
        )
    if usage is None or not all(events):
        # Without a complete event stream there is no evidence that no tool ran.
        raise _with_usage(RuntimeError("Codex CLI returned an incomplete event stream."), usage)
    if not output_path.exists():
        raise _with_usage(RuntimeError("Codex CLI did not write its final response."), usage)
    try:
        envelope = json.loads(output_path.read_text(encoding="utf-8").strip())
    except json.JSONDecodeError as exc:
        raise _with_usage(RuntimeError("Codex CLI returned an invalid JSON envelope."), usage) from exc
    payload = envelope.get("payload") if isinstance(envelope, dict) else None
    if not isinstance(payload, str):
        raise _with_usage(RuntimeError("Codex CLI response did not contain a JSON payload string."), usage)
    return CliResponse(output_text=payload.strip(), usage=usage)


def _claude_usage(envelope: dict[str, Any]) -> dict[str, Any]:
    usage = envelope.get("usage") or {}
    cached = usage.get("cache_read_input_tokens") or 0
    return {
        "input_tokens": (usage.get("input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0) + cached,
        "cached_input_tokens": cached,
        "output_tokens": usage.get("output_tokens"),
        "cost_usd": envelope.get("total_cost_usd"),
        "served_models": sorted(envelope.get("modelUsage") or {}),
    }


def _generate_claude_response(
    client: SubscriptionCliClient,
    temp_path: Path,
    *,
    model_name: str,
    prompt: str,
    system_instruction: str,
    reasoning_effort: str | None,
    schema_json: str | None,
) -> CliResponse:
    shape = "that satisfies the supplied JSON schema" if schema_json else "and nothing else"
    args = [
        client.executable,
        "--print",
        "--safe-mode",
        "--setting-sources",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        '{"mcpServers":{}}',
        "--disable-slash-commands",
        "--tools",
        "",
        "--permission-mode",
        "dontAsk",
        "--no-session-persistence",
        "--output-format",
        "json",
        "--system-prompt",
        f"{system_instruction}\n\nReturn only one JSON object {shape}.",
        "--model",
        model_name,
    ]
    if schema_json:
        args.extend(["--json-schema", schema_json])
    if reasoning_effort:
        args.extend(["--effort", reasoning_effort])
    completed = _run_cli(args, prompt=prompt, cwd=temp_path, timeout_seconds=client.timeout_seconds)

    failed = f"claude CLI exited with code {completed.returncode}"
    try:
        envelope = json.loads(completed.stdout)
    except json.JSONDecodeError:
        envelope = None
    if not isinstance(envelope, dict):
        if completed.returncode != 0:
            raise _cli_failure("claude", completed.stderr.strip() or completed.stdout, failed)
        raise RuntimeError("Claude CLI returned an invalid JSON envelope.")
    usage = _claude_usage(envelope)
    if envelope.get("is_error") or completed.returncode != 0:
        reported = [envelope.get("subtype"), envelope.get("api_error_status"), completed.stderr.strip()]
        if envelope.get("is_error"):
            reported.append(envelope.get("result"))
        raise _cli_failure("claude", " ".join(str(part) for part in reported if part), failed, usage)
    if envelope.get("permission_denials"):
        raise _with_usage(RuntimeError("Claude CLI asked for a tool, so the response is refused."), usage)
    structured_output = envelope.get("structured_output")
    if isinstance(structured_output, dict):
        return CliResponse(output_text=json.dumps(structured_output, ensure_ascii=True), usage=usage)
    result = envelope.get("result")
    if isinstance(result, str):
        return CliResponse(output_text=result.strip(), usage=usage)
    raise _with_usage(RuntimeError("Claude CLI response did not contain structured output."), usage)


def _run_cli(
    args: list[str],
    *,
    prompt: str,
    cwd: Path,
    timeout_seconds: float,
) -> subprocess.CompletedProcess[str]:
    env = {name: os.environ[name] for name in CLI_ENV_ALLOWLIST if name in os.environ}
    with _CLI_SLOTS:
        try:
            return subprocess.run(
                args,
                input=prompt,
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                check=False,
                shell=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"{Path(args[0]).stem} CLI timed out after {timeout_seconds:g} seconds.") from exc
