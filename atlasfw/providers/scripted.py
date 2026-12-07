"""A provider that replays a script: no network, no key, no cost.

Used by agent tests and offline demos to exercise the whole firmware loop
(detect -> bind -> agent -> tools -> safety kernel) deterministically.

    ScriptedProvider([
        respond_with_tool("px4_multicopter__arm", {}),
        respond_with_tool("px4_multicopter__takeoff", {"altitude_m": 10}),
        lambda messages, tools: respond_with_text("done"),
    ])

or a single callable that decides each turn from the history:

    ScriptedProvider(lambda messages, tools: ...)

A plain string in the script is shorthand for a text-only reply.
"""
from __future__ import annotations

import copy
import inspect
import time
import uuid
from typing import Any, Callable, Union

from .base import ChatResponse, Provider, ProviderError, ToolCall, ToolDef

ScriptStep = Union[ChatResponse, str, Callable[[list, list], Any]]


def respond_with_text(content: str) -> ChatResponse:
    return ChatResponse(content=content, finish_reason="stop", model="scripted")


def respond_with_tool(name: str, arguments: dict[str, Any] | None = None,
                      content: str = "", id: str | None = None) -> ChatResponse:
    call = ToolCall(id=id or f"call_{uuid.uuid4().hex[:12]}", name=name,
                    arguments=dict(arguments or {}))
    return ChatResponse(content=content, tool_calls=[call], finish_reason="tool_calls",
                        model="scripted")


def respond_with_tools(calls: list[tuple[str, dict[str, Any]]], content: str = "") -> ChatResponse:
    """Several tool calls in one turn (parallel tool use)."""
    return ChatResponse(
        content=content,
        tool_calls=[ToolCall(id=f"call_{uuid.uuid4().hex[:12]}", name=n, arguments=dict(a or {}))
                    for n, a in calls],
        finish_reason="tool_calls",
        model="scripted",
    )


class ScriptedProvider(Provider):
    name = "scripted"
    base_url = ""
    metered = False

    def __init__(self, script: list[ScriptStep] | Callable[[list, list], Any],
                 model: str = "scripted") -> None:
        self.model = model
        self._callable = script if callable(script) and not isinstance(script, list) else None
        self._steps = list(script) if isinstance(script, list) else []
        self.requests: list[dict[str, Any]] = []

    async def chat(self, messages: list[dict[str, Any]],
                   tools: list[ToolDef] | None = None) -> ChatResponse:
        snapshot_tools = list(tools or [])
        self.requests.append({"messages": copy.deepcopy(messages), "tools": snapshot_tools})
        started = time.perf_counter()
        if self._callable is not None:
            step: ScriptStep = self._callable
        elif self._steps:
            step = self._steps.pop(0)
        else:
            raise ProviderError(f"scripted provider exhausted after {len(self.requests) - 1} turn(s)")

        if callable(step) and not isinstance(step, ChatResponse):
            result = step(messages, snapshot_tools)
            if inspect.isawaitable(result):
                result = await result
        else:
            result = step
        if isinstance(result, str):
            result = respond_with_text(result)
        if not isinstance(result, ChatResponse):
            raise ProviderError(f"script step returned {type(result).__name__}, expected ChatResponse")
        result = copy.copy(result)
        result.latency_ms = (time.perf_counter() - started) * 1000.0
        result.model = result.model or self.model
        return result

    @property
    def remaining(self) -> int:
        return len(self._steps)

    async def list_models(self) -> list[str]:
        return [self.model]
