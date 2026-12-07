"""Provider-neutral types: the one interface the agent talks to.

The agent never names a vendor. It builds a list of neutral messages, hands a
list of `ToolDef`s, and gets back a `ChatResponse`. Each adapter converts to
and from its own wire format.

NEUTRAL MESSAGES
----------------
    {"role": "system", "content": str}
    {"role": "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [{"id", "name", "arguments": dict}]}
    {"role": "tool", "tool_call_id": str, "name": str, "content": str}

An assistant message built with `ChatResponse.assistant_message()` may also
carry an opaque `"_replay"` key. It holds the provider's own copy of that turn
(Anthropic thinking blocks with their signatures, Gemini per-call thought
signatures) so the same provider can be handed its turn back verbatim, which
some providers require for multi-turn tool use. Other adapters ignore it.
Callers should treat it as opaque and keep the history append-only.
"""
from __future__ import annotations

import abc
import asyncio
import json
import random
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import httpx

# Transient conditions worth retrying: timeouts, conflicts, rate limits, and
# the provider having a bad moment (529 is Anthropic's "overloaded").
RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})

# Hosts that are metered in electricity, not dollars.
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1", "host.docker.internal"})

# Indirection so tests can make backoff instant without patching asyncio.
_sleep = asyncio.sleep


def is_local_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return host in LOCAL_HOSTS


class ProviderError(RuntimeError):
    """A non-retryable failure from the model provider (or its configuration)."""


class HTTPFailure(ProviderError):
    """A non-2xx response that retrying will not fix. Adapters classify it."""

    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}: {body[:400]}")
        self.status = status
        self.body = body


class ToolCallRejected(ProviderError):
    """The provider rejected the MODEL's own tool call as malformed.

    Seen in practice as HTTP 400 "tool call validation failed" when a model
    emits arguments that do not satisfy the tool's schema. Retrying the same
    request reproduces it, but it is a turn-level failure: the agent can be
    told what went wrong and asked again. It must not end a mission with a
    vehicle in the air.
    """


@dataclass
class ToolDef:
    """A tool offered to the model. `parameters` is a JSON Schema object."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})

    def schema(self) -> dict[str, Any]:
        """`parameters`, normalised to a JSON Schema object every provider accepts."""
        schema = dict(self.parameters or {})
        schema.setdefault("type", "object")
        if schema.get("type") == "object":
            schema.setdefault("properties", {})
        return schema


@dataclass
class ToolCall:
    """One tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}


@dataclass
class ChatResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    # The model's stated reasoning, when the provider exposes it (Anthropic
    # summarised thinking, OpenAI-compatible `reasoning` / `reasoning_content`).
    # The mission log records it next to each tool call.
    reasoning: str = ""
    # Opaque provider-side copy of this turn; see the module docstring.
    replay: dict[str, Any] | None = None
    # Provider-specific extras worth logging (stop_details on a refusal,
    # input_transformations, which fallback model answered, ...).
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def assistant_message(self) -> dict[str, Any]:
        """This turn as a neutral assistant message, ready to append to history."""
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": self.content or "",
            "tool_calls": [c.to_dict() for c in self.tool_calls],
        }
        if self.replay is not None:
            msg["_replay"] = self.replay
        return msg


def assistant_message(response: ChatResponse) -> dict[str, Any]:
    """Function form of `ChatResponse.assistant_message()`."""
    return response.assistant_message()


def call_fields(call: Any) -> tuple[str, str, dict[str, Any]]:
    """(id, name, arguments) from a neutral tool-call dict or a ToolCall."""
    if isinstance(call, ToolCall):
        return call.id, call.name, dict(call.arguments or {})
    args = call.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            args = {}
    if not isinstance(args, dict):
        args = {}
    return str(call.get("id") or ""), str(call.get("name") or ""), args


class Provider(abc.ABC):
    """An LLM endpoint the agent can chat with, with tool calling."""

    name: str = "abstract"
    model: str = ""
    base_url: str = ""
    metered: bool = False

    @abc.abstractmethod
    async def chat(self, messages: list[dict[str, Any]],
                   tools: list[ToolDef] | None = None) -> ChatResponse:
        """One model turn over the neutral history."""

    async def list_models(self) -> list[str]:
        """Model ids the endpoint advertises. Empty if it does not say."""
        return []

    async def aclose(self) -> None:
        """Release network resources. Safe to call twice."""

    async def __aenter__(self) -> "Provider":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    def describe(self) -> dict[str, Any]:
        return {"provider": self.name, "model": self.model,
                "base_url": self.base_url, "metered": self.metered}


async def send_with_retries(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    json_body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    max_retries: int = 4,
) -> httpx.Response:
    """Send one request, retrying transient failures with jittered backoff.

    Returns the 2xx response. Raises `HTTPFailure` for a non-retryable status
    (the adapter decides what it means) and `ProviderError` once retries are
    exhausted. The provider's own `retry-after` hint wins when it sends one.
    Error text never includes request headers, so a key cannot leak into a log.
    """
    last_detail = ""
    attempts = max(1, int(max_retries))
    for attempt in range(attempts):
        try:
            resp = await client.request(method, url, headers=headers, json=json_body, params=params)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_detail = f"{type(exc).__name__}: {exc}"
        else:
            if 200 <= resp.status_code < 300:
                return resp
            last_detail = f"HTTP {resp.status_code}: {resp.text[:400]}"
            if resp.status_code not in RETRY_STATUS:
                raise HTTPFailure(resp.status_code, resp.text)
            hinted = _retry_after_seconds(resp)
            if hinted is not None and attempt < attempts - 1:
                await _sleep(min(hinted, 30.0))
                continue
        if attempt < attempts - 1:
            # Jitter keeps parallel runs from synchronising into a herd.
            await _sleep(min(2.0 ** attempt, 16.0) * (0.5 + random.random()))
    raise ProviderError(f"failed after {attempts} attempt(s) -- {last_detail}")


def _retry_after_seconds(resp: httpx.Response) -> float | None:
    value = resp.headers.get("retry-after")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None
