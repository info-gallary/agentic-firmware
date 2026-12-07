"""The module pool: attach/detach MCP modules and route the agent's tool calls.

The agent has no built-in knowledge of any device. Its whole vocabulary is
whatever the attached modules serve: the pool starts each module (a local
process over stdio, or a remote server over streamable HTTP), lists its tools,
and hands the schemas to the model. Attaching a thermal camera's module and
attaching a custom segmentation model are the same operation.

Modules never talk to each other: each is reached over its own transport, so
coordination physically has to go through the agent.

NAMING: logs use `instance.tool` (`thermal-hotspot.find_hotspots`); provider
APIs want `[a-zA-Z0-9_-]`, so the wire form is `thermal_hotspot__find_hotspots`.

ONE TASK PER MODULE: the MCP client opens anyio cancel scopes in whichever task
enters it. Entering several modules from one task nests their scopes, and
detaching in any order but exact reverse then cancels the wrong task. Each
module's transport therefore lives in a task of its own, so detach order
never matters.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any

from ..manifest import Manifest
from ..missionlog import Event, MissionLogger
from ..providers import ToolDef

WIRE_SEP = "__"
ATTACH_TIMEOUT_S = 90.0
DETACH_TIMEOUT_S = 15.0


class ModuleAttachError(RuntimeError):
    pass


@dataclass
class ToolSpec:
    module: str          # instance name
    tool: str
    description: str
    input_schema: dict[str, Any]

    @property
    def qualified(self) -> str:
        return f"{self.module}.{self.tool}"

    @property
    def wire(self) -> str:
        return f"{self.module.replace('-', '_')}{WIRE_SEP}{self.tool}"

    def to_tooldef(self) -> ToolDef:
        schema = dict(self.input_schema or {})
        schema.setdefault("type", "object")
        schema.setdefault("properties", {})
        return ToolDef(name=self.wire, description=self.description or self.qualified, parameters=schema)


@dataclass
class ToolOutcome:
    ok: bool
    payload: Any
    latency_ms: float
    error: str | None = None
    denied_by_safety: bool = False
    denial_code: str | None = None


@dataclass
class AttachedModule:
    instance: str
    manifest: Manifest
    session: Any
    tools: list[ToolSpec] = field(default_factory=list)
    task: Any = None
    stop: Any = None
    attached_at: float = 0.0
    device_id: str | None = None
    env: dict[str, str] = field(default_factory=dict)


class ModulePool:
    def __init__(self, logger: MissionLogger | None = None, python: str | None = None) -> None:
        self._modules: dict[str, AttachedModule] = {}
        self._log = logger
        # Modules run under the firmware's own interpreter so they see the same
        # installed packages; a bare "python" from a manifest would escape a venv.
        self._python = python or sys.executable

    # -- lifecycle -------------------------------------------------------
    async def attach(self, manifest: Manifest, instance: str | None = None,
                     env: dict[str, str] | None = None, device_id: str | None = None) -> AttachedModule:
        instance = instance or manifest.name
        if instance in self._modules:
            raise ModuleAttachError(f"module instance {instance!r} is already attached")

        loop = asyncio.get_running_loop()
        ready: asyncio.Future = loop.create_future()
        stop = asyncio.Event()
        started = time.perf_counter()
        task = loop.create_task(self._serve(manifest, instance, env or {}, ready, stop),
                                name=f"atlasfw-module-{instance}")
        try:
            session, tools = await asyncio.wait_for(ready, timeout=ATTACH_TIMEOUT_S)
        except BaseException as exc:
            stop.set()
            task.cancel()
            try:
                await task
            except BaseException:  # noqa: BLE001
                pass
            detail = (f"timed out after {ATTACH_TIMEOUT_S:.0f}s" if isinstance(exc, asyncio.TimeoutError)
                      else f"{type(exc).__name__}: {_root_cause(exc)}")
            raise ModuleAttachError(f"could not attach {instance!r}: {detail}") from exc

        mod = AttachedModule(instance, manifest, session, tools, task, stop, time.time(), device_id,
                             dict(env or {}))
        self._modules[instance] = mod
        if self._log:
            declared, served = set(manifest.tools), {t.tool for t in tools}
            self._log.emit(Event.MODULE_ATTACH, {
                "module": instance, "manifest": manifest.name, "kind": manifest.kind,
                "version": manifest.version, "safety_class": manifest.safety_class,
                "device": device_id, "tools": [t.qualified for t in tools],
                "attach_ms": round((time.perf_counter() - started) * 1000, 1),
                # A manifest that lies about its tools is a supply-chain problem.
                "manifest_drift": {"declared_not_served": sorted(declared - served),
                                   "served_not_declared": sorted(served - declared)},
            })
        return mod

    async def _serve(self, manifest: Manifest, instance: str, env: dict[str, str],
                     ready: asyncio.Future, stop: asyncio.Event) -> None:
        from mcp import ClientSession

        try:
            async with self._transport(manifest, env) as streams:
                read, write = streams[0], streams[1]
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    tools = [ToolSpec(instance, t.name, (t.description or "").strip(), _schema_of(t))
                             for t in listed.tools]
                    if not ready.done():
                        ready.set_result((session, tools))
                    await stop.wait()
        except BaseException as exc:  # noqa: BLE001
            if not ready.done():
                ready.set_exception(exc if isinstance(exc, Exception) else RuntimeError(repr(exc)))
            elif self._log and not isinstance(exc, asyncio.CancelledError):
                # The module died mid-run. The vehicle may be moving; log it and
                # let the agent continue with whatever it still has.
                self._log.emit(Event.NOTE, {"note": "module_transport_ended", "module": instance,
                                            "error": f"{type(exc).__name__}: {_root_cause(exc)}"})
            if isinstance(exc, asyncio.CancelledError):
                raise

    def _transport(self, manifest: Manifest, env: dict[str, str]):
        ep = manifest.entrypoint
        if ep.type == "http":
            try:
                from mcp.client.streamable_http import streamablehttp_client as client
            except ImportError:  # renamed in newer SDKs
                from mcp.client.streamable_http import streamable_http_client as client  # type: ignore
            return client(ep.url, headers=dict(ep.headers) or None)

        from mcp import StdioServerParameters
        from mcp.client.stdio import stdio_client

        child_env = dict(os.environ)
        child_env.update(ep.env)
        child_env.update(env)
        child_env.setdefault("PYTHONIOENCODING", "utf-8")
        # MCP server libraries log every request at INFO to stderr, which lands
        # in the operator's terminal. Warnings and errors still show.
        child_env.setdefault("FASTMCP_LOG_LEVEL", "WARNING")
        # Modules import atlasfw (the SDK). Make the running firmware's own
        # package importable to them even from a source checkout without
        # `pip install`, so a module never runs against a different copy.
        pkg_root = str(Path(__file__).resolve().parents[2])
        child_env["PYTHONPATH"] = os.pathsep.join(
            [pkg_root] + [p for p in child_env.get("PYTHONPATH", "").split(os.pathsep) if p])
        command = self._python if ep.command in ("python", "python3") else ep.command
        params = StdioServerParameters(command=command, args=list(ep.args),
                                       cwd=str(manifest.path) if manifest.path else None, env=child_env)
        return stdio_client(params)

    async def detach(self, instance: str) -> None:
        mod = self._modules.pop(instance, None)
        if mod is None:
            return
        mod.stop.set()
        try:
            await asyncio.wait_for(mod.task, timeout=DETACH_TIMEOUT_S)
        except asyncio.TimeoutError:
            mod.task.cancel()
            try:
                await mod.task
            except BaseException:  # noqa: BLE001
                pass
        except BaseException:  # noqa: BLE001 -- a bad shutdown must not take the run with it
            pass
        if self._log:
            self._log.emit(Event.MODULE_DETACH, {"module": instance,
                                                 "uptime_s": round(time.time() - mod.attached_at, 2)})

    async def restart(self, instance: str) -> AttachedModule:
        """Replace a module process that has died, with the same device and environment."""
        mod = self._modules[instance]
        await self.detach(instance)
        return await self.attach(mod.manifest, instance, mod.env, mod.device_id)

    async def aclose(self) -> None:
        for name in reversed(list(self._modules)):
            await self.detach(name)

    async def __aenter__(self) -> "ModulePool":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    # -- introspection ---------------------------------------------------
    @property
    def attached(self) -> list[str]:
        return sorted(self._modules)

    def module(self, instance: str) -> AttachedModule | None:
        return self._modules.get(instance)

    def all_tools(self) -> list[ToolSpec]:
        out: list[ToolSpec] = []
        for name in sorted(self._modules):
            out.extend(self._modules[name].tools)
        return out

    def tooldefs(self) -> list[ToolDef]:
        return [t.to_tooldef() for t in self.all_tools()]

    def resolve(self, wire: str) -> ToolSpec | None:
        return next((t for t in self.all_tools() if t.wire == wire), None)

    def actuators(self) -> list[AttachedModule]:
        return [m for m in self._modules.values() if m.manifest.is_actuating]

    # -- dispatch --------------------------------------------------------
    async def call(self, wire: str, arguments: dict[str, Any]) -> ToolOutcome:
        spec = self.resolve(wire)
        if spec is None:
            return ToolOutcome(False, None, 0.0, error=(
                f"no attached module provides {wire!r}. Available: "
                + ", ".join(t.wire for t in self.all_tools())))
        mod = self._modules[spec.module]
        started = time.perf_counter()
        try:
            result = await mod.session.call_tool(spec.tool, arguments)
        except Exception as exc:
            return ToolOutcome(False, None, (time.perf_counter() - started) * 1000,
                               error=f"{type(exc).__name__}: {exc}")
        latency = (time.perf_counter() - started) * 1000
        payload = _decode(result)
        denied = isinstance(payload, dict) and payload.get("denied_by") == "safety_kernel"
        ok = (isinstance(payload, dict) and bool(payload.get("ok", True))
              and not getattr(result, "isError", False))
        return ToolOutcome(ok and not denied, payload, latency,
                           error=None if ok or denied else _error_of(payload),
                           denied_by_safety=denied,
                           denial_code=payload.get("code") if denied else None)


def _schema_of(tool: Any) -> dict[str, Any]:
    schema = getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", None)
    return schema if isinstance(schema, dict) else {}


def _decode(result: Any) -> Any:
    """MCP CallToolResult -> plain data. Modules must return JSON objects."""
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict) and structured:
        return structured.get("result", structured)
    blocks = getattr(result, "content", None) or []
    texts = [b.text for b in blocks if getattr(b, "type", None) == "text"]
    if not texts:
        return {"ok": False, "error": "module returned no text content"}
    joined = "\n".join(texts)
    try:
        return json.loads(joined)
    except json.JSONDecodeError:
        return {"ok": not getattr(result, "isError", False), "text": joined[:4000]}


def _error_of(payload: Any) -> str:
    if isinstance(payload, dict):
        return str(payload.get("error") or payload.get("reason") or payload.get("text") or payload)
    return str(payload)


def _root_cause(exc: BaseException) -> str:
    """Unwrap anyio ExceptionGroups so attach errors say what actually failed."""
    while hasattr(exc, "exceptions") and getattr(exc, "exceptions"):
        exc = exc.exceptions[0]  # type: ignore[attr-defined]
    return f"{type(exc).__name__}: {exc}"
