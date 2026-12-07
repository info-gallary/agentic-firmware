"""Native Anthropic Messages API adapter (raw HTTP over httpx).

Conversion from the neutral history:
  * leading system messages become the top-level `system` field; a system
    message later in the history becomes a "System notice:" text block in the
    adjacent user turn
  * assistant tool calls become `tool_use` blocks
  * consecutive tool results merge into ONE user message of `tool_result`
    blocks (splitting them discourages parallel tool calls), and any user text
    that directly follows is appended after them
  * tools are sent with `input_schema`

Current models (the 4.6+ and 5.x families) run adaptive thinking and reject
sampling parameters with a 400, so `temperature` is never sent. Thinking is
requested as `{"type": "adaptive", "display": "summarized"}` on models known
to support it, so the summary can be logged as the model's reasoning.

PRESERVED THINKING
------------------
A thinking block's signature binds it to the conversation that produced it:
the system prompt, the set of tools, and every earlier message. The firmware
attaches and detaches modules, which changes `tools` mid-conversation and
would invalidate earlier blocks (a 400 on accounts where the check is
enforced). So each replayed turn records a fingerprint of the system + tools it
was produced under; thinking is stripped from every turn up to the last one
produced under a different fingerprint (removing a leading run of blocks keeps
the later ones valid). If a 400 still names an invalid thinking signature, all
thinking up to that point is stripped, the request retried once, and that
boundary remembered so later turns do not repeat the failure. Either way each
turn's text and tool calls stay. The history must be append-only.

REFUSALS
--------
On the newest models a safety classifier may decline (HTTP 200,
`stop_reason: "refusal"`). By default the server-side fallback is requested
(`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`) on the models
that accept it; pass `refusal_fallback=False` to turn it off. A refusal that
still comes back is returned with `finish_reason="refusal"` and the
`stop_details` in `extra`, never as an exception.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from typing import Any

import httpx

from .base import (
    ChatResponse,
    HTTPFailure,
    Provider,
    ProviderError,
    ToolCall,
    ToolDef,
    call_fields,
    is_local_url,
    send_with_retries,
)
from .budget import Budget

ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_BASE_URL = "https://api.anthropic.com"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Models that take {"type": "adaptive", "display": "summarized"}.
_ADAPTIVE_PREFIXES = (
    "claude-fable-", "claude-mythos-", "claude-opus-5", "claude-sonnet-5", "claude-haiku-5",
    "claude-opus-4-8", "claude-opus-4-7", "claude-opus-4-6", "claude-sonnet-4-6",
)
# Models that accept the server-side refusal fallback with "default" routing.
_FALLBACK_MODELS = frozenset({
    "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5",
})


class AnthropicProvider(Provider):
    """Claude via `POST /v1/messages`."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        name: str = "anthropic",
        metered: bool | None = None,
        budget: Budget | None = None,
        max_tokens: int = 16000,
        timeout_s: float = 90.0,
        max_retries: int = 4,
        thinking: str | None = "auto",
        effort: str | None = None,
        refusal_fallback: bool = True,
        key_env: str = "ANTHROPIC_API_KEY",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not model:
            raise ProviderError(f"{name}: no model given")
        self.name = name
        self.model = model
        root = base_url.rstrip("/")
        if root.endswith("/v1"):
            root = root[: -len("/v1")]
        self.base_url = root
        self.metered = (not is_local_url(root)) if metered is None else bool(metered and not is_local_url(root))
        self._api_key = api_key
        self._budget = budget
        self._max_tokens = int(max_tokens)
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._thinking = thinking
        self._effort = effort
        self._fallback = bool(refusal_fallback) and model in _FALLBACK_MODELS
        self._key_env = key_env
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        # Neutral-history index before which thinking is always stripped, set
        # after a signature 400 so the same failure is not hit every turn.
        self._strip_before = 0

    # -- plumbing ------------------------------------------------------------
    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout_s, transport=self._transport)
        return self._client

    def _headers(self, betas: list[str] | None = None) -> dict[str, str]:
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        if betas:
            headers["anthropic-beta"] = ",".join(betas)
        return headers

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _thinking_param(self) -> dict[str, Any] | None:
        if self._thinking in (None, "off", "none", False):
            return None
        if self._thinking == "auto":
            if self.model.startswith(_ADAPTIVE_PREFIXES):
                return {"type": "adaptive", "display": "summarized"}
            return None  # unknown model: let the API apply its own default
        if self._thinking == "adaptive":
            return {"type": "adaptive", "display": "summarized"}
        raise ProviderError(f"unsupported thinking setting {self._thinking!r}")

    # -- chat ----------------------------------------------------------------
    async def chat(self, messages: list[dict[str, Any]],
                   tools: list[ToolDef] | None = None) -> ChatResponse:
        system, wire_tools, fingerprint = _context(messages, tools)
        wire_messages = to_anthropic_messages(messages, current_fingerprint=fingerprint,
                                              strip_before=self._strip_before)

        payload: dict[str, Any] = {"model": self.model, "max_tokens": self._max_tokens,
                                   "messages": wire_messages}
        if system:
            payload["system"] = system
        if wire_tools:
            payload["tools"] = wire_tools
        thinking = self._thinking_param()
        if thinking:
            payload["thinking"] = thinking
        if self._effort:
            payload["output_config"] = {"effort": self._effort}

        if self.metered:
            if self._budget is None:
                raise ProviderError(
                    f"{self.name} is metered but no Budget was supplied; pass one with an "
                    "explicit ceiling (--max-usd / --max-calls)."
                )
            self._budget.check()

        started = time.perf_counter()
        data = await self._post_messages(payload, len(messages))
        latency_ms = (time.perf_counter() - started) * 1000.0
        response = parse_anthropic_response(data, latency_ms, fallback_model=self.model,
                                            fingerprint=fingerprint)
        if self.metered and self._budget is not None:
            self._budget.record(response.model or self.model,
                                response.prompt_tokens, response.completion_tokens)
        return response

    async def _post_messages(self, payload: dict[str, Any], n_messages: int) -> dict[str, Any]:
        url = f"{self.base_url}/v1/messages"
        stripped = False
        for _ in range(4):  # each retry follows one specific, one-time correction
            body = dict(payload)
            betas: list[str] = []
            if self._fallback:
                body["fallbacks"] = "default"
                betas.append(FALLBACK_BETA)
            try:
                resp = await send_with_retries(self._http(), "POST", url, headers=self._headers(betas),
                                               json_body=body, max_retries=self._max_retries)
            except HTTPFailure as exc:
                text = exc.body.lower()
                if exc.status == 400 and "signature" in text and "thinking" in text and not stripped:
                    # Documented recovery: strip every thinking block, retry once.
                    payload["messages"] = strip_thinking(payload["messages"])
                    self._strip_before = max(self._strip_before, n_messages)
                    stripped = True
                    continue
                if exc.status == 400 and self._fallback and ("fallback" in text or FALLBACK_BETA in text):
                    self._fallback = False  # this account or endpoint does not take it
                    continue
                if exc.status == 400 and "thinking" in payload and "display" in text:
                    payload["thinking"] = {"type": "adaptive"}
                    continue
                if exc.status in (401, 403):
                    raise ProviderError(
                        f"{self.name}: authentication failed (HTTP {exc.status}) -- check {self._key_env}"
                    ) from exc
                raise ProviderError(f"{self.name}: {exc}") from exc
            try:
                return resp.json()
            except ValueError as exc:
                raise ProviderError(f"{self.name}: non-JSON response: {resp.text[:400]}") from exc
        raise ProviderError(f"{self.name}: request still rejected after corrections")

    async def list_models(self) -> list[str]:
        ids: list[str] = []
        params: dict[str, Any] = {"limit": 1000}
        for _ in range(20):  # pagination guard
            try:
                resp = await send_with_retries(self._http(), "GET", f"{self.base_url}/v1/models",
                                               headers=self._headers(), params=params,
                                               max_retries=self._max_retries)
            except HTTPFailure as exc:
                raise ProviderError(f"{self.name}: cannot list models: {exc}") from exc
            data = resp.json()
            ids.extend(str(m["id"]) for m in data.get("data", []) if isinstance(m, dict) and m.get("id"))
            if not data.get("has_more") or not data.get("last_id"):
                break
            params = {"limit": 1000, "after_id": data["last_id"]}
        return ids


# -- conversion ----------------------------------------------------------------
def to_anthropic_tool(tool: ToolDef) -> dict[str, Any]:
    return {"name": tool.name, "description": tool.description or "", "input_schema": tool.schema()}


def _context(messages: list[dict[str, Any]],
             tools: list[ToolDef] | None) -> tuple[str, list[dict[str, Any]], str]:
    """(system, wire tools, fingerprint of both) for one request."""
    system_parts: list[str] = []
    for msg in messages:
        if msg.get("role") != "system":
            break
        if msg.get("content"):
            system_parts.append(str(msg["content"]))
    system = "\n\n".join(system_parts)
    wire_tools = [to_anthropic_tool(t) for t in (tools or [])]
    # Tools are bound as a name-sorted set, so order does not matter here either.
    canonical = json.dumps({"system": system,
                            "tools": sorted(wire_tools, key=lambda t: t["name"])},
                           sort_keys=True, separators=(",", ":"))
    return system, wire_tools, hashlib.sha256(canonical.encode()).hexdigest()[:24]


def to_anthropic_messages(messages: list[dict[str, Any]],
                          current_fingerprint: str | None = None,
                          strip_before: int = 0) -> list[dict[str, Any]]:
    """Neutral history -> Anthropic `messages` (system prefix excluded).

    `strip_before`: thinking is stripped from assistant turns whose index in
    the neutral history is below this.
    """
    # Leading system messages went to the top-level field.
    i = 0
    while i < len(messages) and messages[i].get("role") == "system":
        i += 1
    body = messages[i:]

    # A turn produced under a different system/tool set carries thinking blocks
    # that are now invalid. Strip thinking from every turn up to and including
    # the LAST such turn: that is removing a leading run, which keeps later
    # blocks valid. Turns after it were produced with exactly this stripped
    # prefix (same fingerprint as now), so their blocks stay.
    strip_through = -1
    if current_fingerprint is not None:
        for idx, m in enumerate(body):
            replay = m.get("_replay") or {}
            if (m.get("role") == "assistant" and replay.get("provider") == "anthropic"
                    and replay.get("context") != current_fingerprint):
                strip_through = idx
    for idx in range(len(body)):
        if i + idx < strip_before and body[idx].get("role") == "assistant":
            strip_through = max(strip_through, idx)

    out: list[dict[str, Any]] = []

    def push(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for idx, msg in enumerate(body):
        role = msg.get("role")
        if role == "user":
            text = str(msg.get("content") or "")
            push("user", [{"type": "text", "text": text}] if text else [])
        elif role == "system":
            text = str(msg.get("content") or "")
            push("user", [{"type": "text", "text": f"System notice: {text}"}] if text else [])
        elif role == "tool":
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": str(msg.get("tool_call_id") or ""),
                "content": str(msg.get("content") or ""),
            }
            if msg.get("is_error"):
                block["is_error"] = True
            push("user", [block])
        elif role == "assistant":
            push("assistant", _assistant_blocks(msg, strip=idx <= strip_through))
        else:
            raise ProviderError(f"unknown message role {role!r}")
    return out


def _assistant_blocks(msg: dict[str, Any], strip: bool) -> list[dict[str, Any]]:
    replay = msg.get("_replay") or {}
    if replay.get("provider") == "anthropic" and isinstance(replay.get("blocks"), list):
        blocks = copy.deepcopy(replay["blocks"])
        if strip:
            blocks = [b for b in blocks if b.get("type") not in ("thinking", "redacted_thinking")]
        return blocks
    blocks: list[dict[str, Any]] = []
    text = str(msg.get("content") or "")
    if text:
        blocks.append({"type": "text", "text": text})
    for call in msg.get("tool_calls") or []:
        cid, name, args = call_fields(call)
        blocks.append({"type": "tool_use", "id": cid, "name": name, "input": args})
    return blocks


def strip_thinking(wire_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every thinking/redacted_thinking block removed; text and tool_use kept."""
    out = []
    for msg in wire_messages:
        content = msg.get("content")
        if msg.get("role") == "assistant" and isinstance(content, list):
            kept = [b for b in content if b.get("type") not in ("thinking", "redacted_thinking")]
            if not kept:
                continue
            out.append({**msg, "content": kept})
        else:
            out.append(msg)
    return out


def parse_anthropic_response(data: dict[str, Any], latency_ms: float, fallback_model: str = "",
                             fingerprint: str | None = None) -> ChatResponse:
    blocks = data.get("content")
    if not isinstance(blocks, list):
        raise ProviderError(f"malformed response: {json.dumps(data, default=str)[:400]}")

    texts: list[str] = []
    thoughts: list[str] = []
    calls: list[ToolCall] = []
    for block in blocks:
        btype = block.get("type")
        if btype == "text":
            texts.append(str(block.get("text") or ""))
        elif btype == "thinking":
            if block.get("thinking"):
                thoughts.append(str(block["thinking"]))
        elif btype == "tool_use":
            args = block.get("input") or {}
            if not isinstance(args, dict):
                args = {}
            calls.append(ToolCall(id=str(block.get("id") or ""), name=str(block.get("name") or ""),
                                  arguments=args, raw_arguments=json.dumps(args)))

    usage = data.get("usage") or {}
    # Cache reads/writes are priced as plain input: the estimate errs high.
    prompt = sum(int(usage.get(k) or 0) for k in
                 ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    extra: dict[str, Any] = {}
    if data.get("stop_details"):
        extra["stop_details"] = data["stop_details"]
    if data.get("input_transformations"):
        extra["input_transformations"] = data["input_transformations"]
    model = str(data.get("model") or fallback_model)
    if fallback_model and model != fallback_model:
        extra["answered_by"] = model

    return ChatResponse(
        content="".join(texts),
        tool_calls=calls,
        finish_reason=str(data.get("stop_reason") or ""),
        prompt_tokens=prompt,
        completion_tokens=int(usage.get("output_tokens") or 0),
        latency_ms=latency_ms,
        model=model,
        reasoning="\n".join(thoughts),
        replay={"provider": "anthropic", "model": model, "context": fingerprint, "blocks": blocks},
        extra=extra,
    )
