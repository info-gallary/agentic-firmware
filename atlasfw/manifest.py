"""Module manifest: schema, loader and validator.

A module = one MCP server + one manifest.json. The manifest declares what the
module is, what hardware it needs, and how to start it. It never declares tool
input schemas -- those are discovered live from the server, so there is one
source of truth and a manifest cannot drift out of sync with its code.

Minimal valid manifest:

    {
      "name": "thermal-hotspot",
      "kind": "perception",
      "version": "0.1.0",
      "hardware_required": ["thermal-camera"],
      "tools": ["capture_thermal", "find_hotspots"],
      "sim_compatible": true,
      "real_hw_compatible": true
    }

Fields beyond that (all optional):

    binds            capability whose devices this module is instantiated per
                     device for, e.g. "thermal-camera". Two thermal cameras ->
                     two module instances, each told which device it owns.
    hardware_any_of  alternatives: at least one must be present, in addition
                     to everything in hardware_required.
    model            string, or {"name", "format", "source", "license"}.
    auto_attach      default true; false keeps it out of automatic binding.
    replaces         module names this one supersedes when it attaches, e.g. a
                     YOLO module replacing the built-in "rgb-detector" so two
                     modules do not open the same camera. Actuating modules
                     can never be replaced.
    safety_class     "actuating" | "passive" (default: actuating for actuators).
    entrypoint       {"type": "stdio", "command", "args", "env"}  -- local process
                     {"type": "http", "url", "headers"}           -- remote MCP server
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.1"

KINDS = {"actuator", "perception", "model", "guardrail", "utility"}
SAFETY_CLASSES = {"actuating", "passive"}
ENTRYPOINT_TYPES = {"stdio", "http"}

REQUIRED = (
    "name",
    "kind",
    "hardware_required",
    "tools",
    "sim_compatible",
    "real_hw_compatible",
    "version",
)


class ManifestError(ValueError):
    """A malformed manifest. Fail loud at load time, never at flight time."""


@dataclass(frozen=True)
class Entrypoint:
    """How to reach the module's MCP server."""

    type: str = "stdio"
    command: str = "python"
    args: tuple[str, ...] = ("server.py",)
    env: dict[str, str] = field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)

    @staticmethod
    def parse(raw: dict[str, Any] | None) -> "Entrypoint":
        raw = raw or {}
        etype = raw.get("type", "stdio")
        if etype not in ENTRYPOINT_TYPES:
            raise ManifestError(
                f"unsupported entrypoint type {etype!r}; expected one of {sorted(ENTRYPOINT_TYPES)}"
            )
        if etype == "http":
            url = raw.get("url")
            if not isinstance(url, str) or not url.startswith(("http://", "https://")):
                raise ManifestError("http entrypoint needs a 'url' starting with http:// or https://")
            return Entrypoint(type="http", command="", args=(), url=url,
                              headers={str(k): str(v) for k, v in (raw.get("headers") or {}).items()})
        return Entrypoint(
            type="stdio",
            command=str(raw.get("command", "python")),
            args=tuple(str(a) for a in raw.get("args", ["server.py"])),
            env={str(k): str(v) for k, v in (raw.get("env") or {}).items()},
        )

    def to_dict(self) -> dict[str, Any]:
        if self.type == "http":
            return {"type": "http", "url": self.url,
                    "headers": {k: "***" for k in self.headers}}
        return {"type": "stdio", "command": self.command, "args": list(self.args), "env": dict(self.env)}


@dataclass(frozen=True)
class Manifest:
    name: str
    kind: str
    version: str
    hardware_required: tuple[str, ...]
    tools: tuple[str, ...]
    sim_compatible: bool
    real_hw_compatible: bool
    schema_version: str = SCHEMA_VERSION
    description: str = ""
    model: Any = None
    capabilities: tuple[str, ...] = ()
    hardware_any_of: tuple[str, ...] = ()
    binds: str | None = None
    replaces: tuple[str, ...] = ()
    # Tools a person must approve each time, and tools that make things safer
    # (never held up for approval). See atlasfw/approval.py.
    approval_required: tuple[str, ...] = ()
    deescalating_tools: tuple[str, ...] = ()
    auto_attach: bool = True
    safety_class: str = "passive"
    entrypoint: Entrypoint = field(default_factory=Entrypoint)
    path: Path | None = None

    @property
    def is_actuating(self) -> bool:
        return self.safety_class == "actuating"

    def missing_hardware(self, capabilities: set[str]) -> list[str]:
        """What this module needs that the inventory does not provide."""
        missing = [c for c in self.hardware_required if c not in capabilities]
        if self.hardware_any_of and not any(c in capabilities for c in self.hardware_any_of):
            missing.append("any of: " + ", ".join(self.hardware_any_of))
        return missing

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "kind": self.kind,
            "version": self.version,
            "description": self.description,
            "hardware_required": list(self.hardware_required),
            "hardware_any_of": list(self.hardware_any_of),
            "binds": self.binds,
            "replaces": list(self.replaces),
            "approval_required": list(self.approval_required),
            "deescalating_tools": list(self.deescalating_tools),
            "model": self.model,
            "tools": list(self.tools),
            "capabilities": list(self.capabilities),
            "sim_compatible": self.sim_compatible,
            "real_hw_compatible": self.real_hw_compatible,
            "auto_attach": self.auto_attach,
            "safety_class": self.safety_class,
            "entrypoint": self.entrypoint.to_dict(),
            "path": str(self.path) if self.path else None,
        }


def _bool(raw: dict[str, Any], key: str, default: bool | None = None) -> bool:
    if key not in raw:
        if default is None:
            raise ManifestError(f"missing {key!r}")
        return default
    val = raw[key]
    if not isinstance(val, bool):
        raise ManifestError(f"{key!r} must be a boolean, got {type(val).__name__}")
    return val


def _str_list(raw: dict[str, Any], key: str, required: bool = True) -> tuple[str, ...]:
    if key not in raw:
        if required:
            raise ManifestError(f"missing {key!r}")
        return ()
    val = raw[key]
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise ManifestError(f"{key!r} must be a list of strings")
    return tuple(val)


def parse_manifest(raw: dict[str, Any], path: Path | None = None) -> Manifest:
    missing = [k for k in REQUIRED if k not in raw]
    if missing:
        raise ManifestError(f"missing required field(s): {', '.join(missing)}")

    name = raw["name"]
    if not isinstance(name, str) or not name or not all(c.isalnum() or c in "-_" for c in name):
        raise ManifestError(
            f"module name {name!r} must be non-empty and use only letters, digits, '-' and '_'"
        )

    kind = raw["kind"]
    if kind not in KINDS:
        raise ManifestError(f"'kind' must be one of {sorted(KINDS)}, got {kind!r}")

    safety_class = raw.get("safety_class", "actuating" if kind == "actuator" else "passive")
    if safety_class not in SAFETY_CLASSES:
        raise ManifestError(f"'safety_class' must be one of {sorted(SAFETY_CLASSES)}")
    if kind != "actuator" and safety_class == "actuating":
        # Only an actuator module may move hardware; anything else claiming to
        # is either mislabelled or trying to slip past the kernel requirement.
        raise ManifestError(f"{kind} modules must be safety_class 'passive'")
    if kind == "actuator" and safety_class != "actuating":
        raise ManifestError("actuator modules must be safety_class 'actuating'")

    tools = _str_list(raw, "tools")
    if not tools:
        raise ManifestError("'tools' must declare at least one tool")
    if len(set(tools)) != len(tools):
        raise ManifestError("'tools' contains duplicates")

    binds = raw.get("binds")
    if binds is not None and not isinstance(binds, str):
        raise ManifestError("'binds' must be a capability string")
    hardware_required = _str_list(raw, "hardware_required")
    if binds and binds not in hardware_required:
        # Binding per device of a capability the module does not require would
        # mean instantiating it for hardware it says it can run without.
        raise ManifestError(f"'binds' capability {binds!r} must also appear in hardware_required")

    return Manifest(
        name=name,
        kind=kind,
        version=str(raw["version"]),
        hardware_required=hardware_required,
        tools=tools,
        sim_compatible=_bool(raw, "sim_compatible"),
        real_hw_compatible=_bool(raw, "real_hw_compatible"),
        schema_version=str(raw.get("schema_version", SCHEMA_VERSION)),
        description=str(raw.get("description", "")),
        model=raw.get("model"),
        capabilities=_str_list(raw, "capabilities", required=False),
        hardware_any_of=_str_list(raw, "hardware_any_of", required=False),
        binds=binds,
        replaces=_str_list(raw, "replaces", required=False),
        approval_required=_str_list(raw, "approval_required", required=False),
        deescalating_tools=_str_list(raw, "deescalating_tools", required=False),
        auto_attach=_bool(raw, "auto_attach", default=True),
        safety_class=safety_class,
        entrypoint=Entrypoint.parse(raw.get("entrypoint")),
        path=path,
    )


def load_manifest(path: str | Path) -> Manifest:
    p = Path(path)
    if p.is_dir():
        p = p / "manifest.json"
    if not p.exists():
        raise ManifestError(f"no manifest at {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{p}: invalid JSON: {exc}") from exc
    try:
        return parse_manifest(raw, path=p.parent.resolve())
    except ManifestError as exc:
        raise ManifestError(f"{p}: {exc}") from exc


def discover_manifests(*roots: str | Path) -> tuple[list[Manifest], list[str]]:
    """Every valid module under the given directories, plus load errors.

    A broken manifest is reported, not raised: one bad third-party module must
    not stop the firmware booting with the good ones. Names must be unique
    across roots; the first root wins, so a user's module directory listed
    first can override a shipped module of the same name.
    """
    found: dict[str, Manifest] = {}
    errors: list[str] = []
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for mpath in sorted(root.glob("*/manifest.json")):
            try:
                m = load_manifest(mpath)
            except ManifestError as exc:
                errors.append(str(exc))
                continue
            if m.name in found:
                errors.append(f"{mpath}: duplicate module name {m.name!r} (kept {found[m.name].path})")
                continue
            found[m.name] = m
    return list(found.values()), errors
