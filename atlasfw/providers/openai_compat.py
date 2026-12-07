"""OpenAI-compatible chat-completions adapter.

One adapter covers every endpoint that speaks `POST {base}/chat/completions`
with `tools`: OpenAI, Google Gemini (its OpenAI-compatibility endpoint), xAI,
Mistral, DeepSeek, Groq, Together, OpenRouter, Fireworks, Cerebras, and local
servers (Ollama, LM Studio, vLLM). They agree on the shape and differ in small
ways this file absorbs:

  * some omit a tool-call `id` (Gemini's compat endpoint can) -> one is generated
  * some return `arguments` as an object rather than a JSON string -> accepted
  * a model may emit invalid JSON arguments -> passed through as `{}` with the
    raw text kept, so the tool layer reports an error instead of the run dying
  * reasoning arrives as `reasoning` or `reasoning_content` -> both read
  * some models reject `temperature` -> dropped once, remembered, and retried
  * per-call provider fields (e.g. Gemini thought signatures) are kept in the
    turn's `_replay` and handed back verbatim on the next request
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any

import httpx

from .base import (
    ChatResponse,
    HTTPFailure,
    Provider,
    ProviderError,
    ToolCall,
    ToolCallRejected,
    ToolDef,
    call_fields,
    is_local_url,
    send_with_retries,
)
from .budget import Budget

# Substrings of a 400 body meaning the model's own tool call was malformed.
_TOOL_REJECTION_MARKERS = ("tool call validation", "tool_use_failed", "failed to call a function")


class OpenAICompatProvider(Provider):
    """Any `/chat/completions` endpoint with function calling."""

    def __init__(
        self,
        *,
        name: str,
        model: str,
        base_url: str,
        api_key: str = "",
        metered: bool | None = None,
        budget: Budget | None = None,
        temperature: float | None = 0.0,
        timeout_s: float = 90.0,
        max_tokens: int | None = None,
        max_retries: int = 4,
        key_env: str = "",
        extra_headers: dict[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not model:
            raise ProviderError(f"{name}: no model given")
        self.name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.metered = (not is_local_url(base_url)) if metered is None else bool(metered and not is_local_url(base_url))
        self._api_key = api_key
        self._budget = budget
        self._temperature = temperature
        self._timeout_s = timeout_s
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._key_env = key_env
        self._extra_headers = dict(extra_headers or {})
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    # -- plumbing ------------------------------------------------------------
    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout_s, transport=self._transport)
        return self._client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self._extra_headers}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # -- chat ----------------------------------------------------------------
    async def chat(self, messages: list[dict[str, Any]],
                   tools: list[ToolDef] | None = None) -> ChatResponse:
        payload: dict[str, Any] = {"model": self.model, "messages": to_openai_messages(messages)}
        if tools:
            payload["tools"] = [to_openai_tool(t) for t in tools]
            payload["tool_choice"] = "auto"
        if self._temperature is not None:
            payload["temperature"] = self._temperature
        if self._max_tokens:
            payload["max_tokens"] = int(self._max_tokens)

        if self.metered:
            if self._budget is None:
                raise ProviderError(
                    f"{self.name} is metered but no Budget was supplied; pass one with an "
                    "explicit ceiling (--max-usd / --max-calls)."
                )
            self._budget.check()

        started = time.perf_counter()
        data = await self._post_chat(payload)
        latency_ms = (time.perf_counter() - started) * 1000.0
        response = parse_openai_response(data, latency_ms, fallback_model=self.model)
        if self.metered and self._budget is not None:
            self._budget.record(response.model or self.model,
                                response.prompt_tokens, response.completion_tokens)
        return response

    async def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        for _ in range(2):  # second pass only after dropping an unsupported parameter
            try:
                resp = await send_with_retries(self._http(), "POST", url, headers=self._headers(),
                                               json_body=payload, max_retries=self._max_retries)
            except HTTPFailure as exc:
                body = exc.body.lower()
                if exc.status == 400 and any(m in body for m in _TOOL_REJECTION_MARKERS):
                    raise ToolCallRejected(str(exc)) from exc
                if exc.status == 400 and "temperature" in payload and "temperature" in body:
                    # Some reasoning models accept only their default sampling.
                    # Drop it for this and every later request.
                    payload.pop("temperature", None)
                    self._temperature = None
                    continue
                if exc.status in (401, 403):
                    hint = f" -- check {self._key_env}" if self._key_env else ""
                    raise ProviderError(f"{self.name}: authentication failed (HTTP {exc.status}){hint}") from exc
                raise ProviderError(f"{self.name}: {exc}") from exc
            try:
                return resp.json()
            except ValueError as exc:
                raise ProviderError(f"{self.name}: non-JSON response: {resp.text[:400]}") from exc
        raise ProviderError(f"{self.name}: request rejected after dropping temperature")

    async def list_models(self) -> list[str]:
        try:
            resp = await send_with_retries(self._http(), "GET", f"{self.base_url}/models",
                                           headers=self._headers(), max_retries=self._max_retries)
        except HTTPFailure as exc:
            raise ProviderError(f"{self.name}: cannot list models: {exc}") from exc
        data = resp.json()
        items = data.get("data", data.get("models", [])) if isinstance(data, dict) else data
        ids: list[str] = []
        for item in items or []:
            if isinstance(item, dict):
                mid = item.get("id") or item.get("name")
                if mid:
                    ids.append(str(mid))
            elif isinstance(item, str):
                ids.append(item)
        return sorted(set(ids))


# -- conversion ----------------------------------------------------------------
def to_openai_tool(tool: ToolDef) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description or "", "parameters": tool.schema()},
    }


def to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        if role in ("system", "user"):
            out.append({"role": role, "content": str(msg.get("content") or "")})
        elif role == "assistant":
            out.append(_assistant_to_openai(msg))
        elif role == "tool":
            out.append({
                "role": "tool",
                "tool_call_id": str(msg.get("tool_call_id") or ""),
                "content": str(msg.get("content") or ""),
            })
        else:
            raise ProviderError(f"unknown message role {role!r}")
    return out


def _assistant_to_openai(msg: dict[str, Any]) -> dict[str, Any]:
    calls = msg.get("tool_calls") or []
    content = str(msg.get("content") or "")
    entry: dict[str, Any] = {"role": "assistant", "content": content if (content or not calls) else None}
    if not calls:
        return entry
    replay = msg.get("_replay") or {}
    raw_by_id: dict[str, dict[str, Any]] = {}
    if replay.get("provider") == "openai":
        for raw in replay.get("tool_calls") or []:
            if isinstance(raw, dict) and raw.get("id"):
                raw_by_id[str(raw["id"])] = raw
    wire_calls = []
    for call in calls:
        cid, name, args = call_fields(call)
        if cid in raw_by_id:
            # Verbatim, so provider-specific fields (thought signatures) survive.
            raw = dict(raw_by_id[cid])
            fn = dict(raw.get("function") or {})
            if not isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.dumps(fn.get("arguments") or {})
            raw["function"] = fn
            raw.setdefault("type", "function")
            wire_calls.append(raw)
        else:
            wire_calls.append({"id": cid, "type": "function",
                               "function": {"name": name, "arguments": json.dumps(args)}})
    entry["tool_calls"] = wire_calls
    return entry


def parse_openai_response(data: dict[str, Any], latency_ms: float, fallback_model: str = "") -> ChatResponse:
    try:
        choice = data["choices"][0]
        message = choice.get("message") or {}
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError(f"malformed response: {json.dumps(data, default=str)[:400]}") from exc

    calls: list[ToolCall] = []
    raw_calls: list[dict[str, Any]] = []
    for raw in message.get("tool_calls") or []:
        if not isinstance(raw, dict):
            continue
        raw = dict(raw)
        if not raw.get("id"):
            raw["id"] = f"call_{uuid.uuid4().hex[:24]}"
        fn = raw.get("function") or {}
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            args, raw_text = raw_args, json.dumps(raw_args)
        else:
            raw_text = raw_args or ""
            try:
                args = json.loads(raw_text) if raw_text.strip() else {}
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        calls.append(ToolCall(id=str(raw["id"]), name=str(fn.get("name") or ""),
                              arguments=args, raw_arguments=raw_text))
        raw_calls.append(raw)

    usage = data.get("usage") or {}
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    return ChatResponse(
        content=_text_of(message.get("content")),
        tool_calls=calls,
        finish_reason=str(choice.get("finish_reason") or ""),
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        latency_ms=latency_ms,
        model=str(data.get("model") or fallback_model),
        reasoning=reasoning if isinstance(reasoning, str) else json.dumps(reasoning, default=str),
        replay={"provider": "openai", "tool_calls": raw_calls} if raw_calls else None,
    )


def _text_of(content: Any) -> str:
    """Content as text; some endpoints return a list of typed parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return str(content)
