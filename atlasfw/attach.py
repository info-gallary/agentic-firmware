"""`atlasfw attach`: bring a model or an existing MCP server in, without writing code.

    atlasfw attach model ./yolov8n.onnx                 # zero-code object detector on every RGB camera
    atlasfw attach model ./leafnet.onnx --task classify # scaffold; you fill in infer()
    atlasfw attach mcp weather --url https://host/mcp   # any MCP server, remote ...
    atlasfw attach mcp segment --command "python seg_server.py" --requires rgb-camera   # ... or local
    atlasfw attach import ~/.cursor/mcp.json            # every server in a Claude/Cursor/VS Code config

Each command writes a module directory (manifest.json, plus server.py where one
is generated) into the user's module folder, where `atlasfw plan` will find it.
MCP servers are started once to discover their real tools, so the manifest
never lists a tool the server does not serve.

TRUST: a third-party MCP server is attached as PASSIVE. If it drives hardware
by itself, it does so outside the safety kernel -- attach only servers you
trust, and see SAFETY.md.
"""
from __future__ import annotations

import asyncio
import json
import shlex
import shutil
from pathlib import Path
from typing import Any

from .manifest import Manifest, ManifestError, SCHEMA_VERSION, load_manifest, parse_manifest
from .resources import MODULES_DIR

DETECTOR_SERVER = MODULES_DIR / "rgb-detector" / "server.py"
MODEL_FORMATS = {".onnx": "onnx", ".pt": "torch", ".pth": "torch", ".ts": "torch", ".torchscript": "torch"}


class AttachError(RuntimeError):
    pass


def _check_name(name: str) -> None:
    if not name or not all(c.isalnum() or c in "-_" for c in name):
        raise AttachError(f"name {name!r} must use only letters, digits, '-' and '_'")


def _write(target: Path, manifest: dict[str, Any]) -> Path:
    parse_manifest(manifest, path=target)          # validate before touching disk
    if target.exists():
        raise AttachError(f"{target} already exists; refusing to overwrite")
    target.mkdir(parents=True)
    (target / "manifest.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return target


# -- models --------------------------------------------------------------------
def attach_model(model_path: str | Path, dest: str | Path, *, name: str | None = None,
                 task: str = "detect", requires: list[str] | None = None,
                 binds: str | None = None, license: str = "unknown -- check before deploying") -> Path:
    """Attach a model file.

    task="detect" with an ONNX (YOLO-style) or Ultralytics .pt detector needs no
    code: the module runs the built-in detector server with your weights and
    replaces the colour detector on the same camera. Any other task scaffolds a
    module whose infer() you complete.
    """
    src = Path(model_path).expanduser().resolve()
    if not src.exists():
        raise AttachError(f"no model at {src}")
    fmt = "hf" if src.is_dir() else MODEL_FORMATS.get(src.suffix.lower())
    if fmt is None:
        raise AttachError(f"unrecognised model format {src.suffix!r}; use .onnx, .pt/.pth/.ts, a Hugging "
                          "Face directory, or `atlasfw new-module --format custom`")
    name = name or src.stem.replace(".", "-").replace(" ", "-").lower()
    _check_name(name)
    binds = binds or "rgb-camera"
    requires = list(requires or [binds])
    if binds not in requires:
        requires.append(binds)
    target = Path(dest) / name

    if task == "detect":
        if binds != "rgb-camera":
            raise AttachError("zero-code detection runs on RGB cameras; for other sensors use --task custom")
        backend = {"onnx": "onnx", "torch": "ultralytics"}.get(fmt)
        if backend is None:
            raise AttachError("zero-code detection needs an ONNX or Ultralytics .pt model; "
                              "for Hugging Face use --task custom")
        manifest = {
            "schema_version": SCHEMA_VERSION, "name": name, "kind": "perception", "version": "0.1.0",
            "description": f"Object detection with {src.name} on each RGB camera.",
            "hardware_required": requires, "binds": binds,
            "model": {"name": src.name, "format": fmt, "source": str(src), "license": license},
            "tools": ["capture_frame", "detect_objects"],
            "capabilities": ["perception.rgb.capture", "perception.rgb.detect.objects"],
            "replaces": ["rgb-detector"],
            "sim_compatible": True, "real_hw_compatible": True, "safety_class": "passive",
            "entrypoint": {"type": "stdio", "command": "python", "args": [str(DETECTOR_SERVER)],
                           "env": {"ATLASFW_DETECTOR": backend, "ATLASFW_MODEL_PATH": str(src),
                                   "ATLASFW_MODULE_NAME": name}},
        }
        return _write(target, manifest)

    from .scaffold import new_module

    path = new_module(name, dest, kind="perception" if binds else "model", requires=requires,
                      binds=binds, model_format=fmt)
    model_dir = path / "model"
    model_dir.mkdir(exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, model_dir, dirs_exist_ok=True)
    else:
        ext = {"onnx": "onnx", "torch": "pt"}[fmt]
        shutil.copy2(src, model_dir / f"model.{ext}")
    return path


# -- MCP servers ---------------------------------------------------------------
def _entrypoint(command: str | list[str] | None, url: str | None, env: dict[str, str] | None,
                headers: dict[str, str] | None) -> dict[str, Any]:
    if bool(command) == bool(url):
        raise AttachError("give exactly one of --command or --url")
    if url:
        return {"type": "http", "url": url, "headers": dict(headers or {})}
    parts = shlex.split(command, posix=True) if isinstance(command, str) else list(command or [])
    if not parts:
        raise AttachError("empty --command")
    return {"type": "stdio", "command": parts[0], "args": parts[1:], "env": dict(env or {})}


def probe_tools(manifest: Manifest, timeout_s: float = 60.0) -> list[str]:
    """Start the server once and list the tools it actually serves."""
    from .runtime.pool import ModulePool

    async def go() -> list[str]:
        pool = ModulePool()
        try:
            mod = await asyncio.wait_for(pool.attach(manifest), timeout_s)
            return [t.tool for t in mod.tools]
        finally:
            await pool.aclose()

    try:
        tools = asyncio.run(go())
    except Exception as exc:
        raise AttachError(f"could not start {manifest.name!r} to discover its tools: {exc}. "
                          "Fix the command/URL, or pass --no-probe --tools a,b") from exc
    if not tools:
        raise AttachError(f"{manifest.name!r} started but serves no tools")
    return tools


def attach_mcp(name: str, dest: str | Path, *, command: str | list[str] | None = None,
               url: str | None = None, env: dict[str, str] | None = None,
               headers: dict[str, str] | None = None, requires: list[str] | None = None,
               kind: str = "utility", description: str = "", probe: bool = True,
               tools: list[str] | None = None) -> Path:
    _check_name(name)
    if kind not in ("utility", "model", "perception"):
        raise AttachError("attached MCP servers are passive: kind must be utility, model or perception")
    target = Path(dest) / name
    if target.exists():
        raise AttachError(f"{target} already exists; refusing to overwrite")
    raw = {
        "schema_version": SCHEMA_VERSION, "name": name, "kind": kind, "version": "external",
        "description": description or f"External MCP server '{name}'.",
        "hardware_required": list(requires or []), "tools": list(tools or ["_probe"]),
        "sim_compatible": True, "real_hw_compatible": True, "safety_class": "passive",
        "entrypoint": _entrypoint(command, url, env, headers),
    }
    if probe:
        target.parent.mkdir(parents=True, exist_ok=True)
        # The server runs with the module directory as its working directory,
        # so relative paths in --command resolve from where the user typed it.
        stdio = raw["entrypoint"]["type"] == "stdio"
        if stdio:
            raw["entrypoint"]["args"] = [_absolutise(a) for a in raw["entrypoint"]["args"]]
        raw["tools"] = probe_tools(parse_manifest(raw, path=Path.cwd()))
    elif not tools:
        raise AttachError("--no-probe needs --tools listing the server's tool names")
    return _write(target, raw)


def _absolutise(arg: str) -> str:
    p = Path(arg)
    return str(p.resolve()) if not p.is_absolute() and p.exists() else arg


def import_mcp_config(config_path: str | Path, dest: str | Path, *, probe: bool = True,
                      only: list[str] | None = None) -> tuple[list[Path], dict[str, str]]:
    """Import servers from a Claude Desktop / Cursor (`mcpServers`) or VS Code (`servers`) file."""
    data = json.loads(Path(config_path).expanduser().read_text(encoding="utf-8"))
    servers = data.get("mcpServers") or data.get("servers") or {}
    if not isinstance(servers, dict) or not servers:
        raise AttachError(f"{config_path}: no 'mcpServers' or 'servers' entries found")
    made: list[Path] = []
    failed: dict[str, str] = {}
    for raw_name, spec in servers.items():
        if only and raw_name not in only:
            continue
        name = "".join(c if c.isalnum() or c in "-_" else "-" for c in raw_name)
        try:
            if spec.get("url"):
                made.append(attach_mcp(name, dest, url=spec["url"], headers=spec.get("headers"), probe=probe,
                                       tools=spec.get("tools")))
            elif spec.get("command"):
                made.append(attach_mcp(name, dest, command=[spec["command"], *spec.get("args", [])],
                                       env=spec.get("env"), probe=probe, tools=spec.get("tools")))
            else:
                failed[raw_name] = "entry has neither 'command' nor 'url'"
        except (AttachError, ManifestError) as exc:
            failed[raw_name] = str(exc)
    return made, failed


def verify(path: str | Path) -> Manifest:
    return load_manifest(path)
