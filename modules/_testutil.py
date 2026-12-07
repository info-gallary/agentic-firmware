"""Helpers shared by the perception modules' tests (not a module: no manifest).

Each module's tests import its server.py in-process under a unique name and
drive the tool functions directly, with the binding contract supplied through
environment variables -- no other process alive. One test per module also
spawns server.py over real MCP stdio.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HOME = (47.397742, 8.545594)
M_PER_DEG_LAT = 111_320.0


def offset(north_m: float, east_m: float) -> tuple[float, float]:
    import math

    return (HOME[0] + north_m / M_PER_DEG_LAT,
            HOME[1] + east_m / (M_PER_DEG_LAT * math.cos(math.radians(HOME[0]))))


def write_world(tmp: Path, targets: list[dict]) -> Path:
    path = tmp / "world.json"
    path.write_text(json.dumps({"home": {"lat": HOME[0], "lon": HOME[1], "alt_m": 488.0},
                                "targets": targets}), encoding="utf-8")
    return path


def write_pose(tmp: Path, rel_alt_m: float = 30.0, north_m: float = 0.0, east_m: float = 0.0,
               heading_deg: float = 0.0) -> Path:
    from atlasfw.sim.world import Pose, write_pose as _write

    lat, lon = offset(north_m, east_m)
    path = tmp / "pose.json"
    _write(path, Pose(lat=lat, lon=lon, rel_alt_m=rel_alt_m, heading_deg=heading_deg))
    return path


def sim_env(tmp: Path, world: Path, pose: Path, capability: str, **details: Any) -> dict[str, str]:
    device = {
        "id": f"sim:{capability}-0", "kind": "camera", "label": f"sim {capability}",
        "capabilities": [capability], "source": "sim", "confidence": "confirmed",
        "address": {"sim": capability}, "details": details, "simulated": True,
    }
    return {
        "ATLASFW_MODE": "sim",
        "ATLASFW_DEVICE": json.dumps(device),
        "ATLASFW_RUN_DIR": str(tmp / "run"),
        "ATLASFW_RUN_ID": "test",
        "ATLASFW_SIM_WORLD": str(world),
        "ATLASFW_SIM_POSE": str(pose),
    }


def load_server(module_dir: Path, alias: str):
    spec = importlib.util.spec_from_file_location(alias, module_dir / "server.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def mcp_roundtrip(module_dir: Path, env: dict[str, str], call: tuple[str, dict] | None = None):
    """Spawn server.py over MCP stdio; return (tool names, decoded call result)."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run():
        params = StdioServerParameters(
            command=sys.executable, args=[str(module_dir / "server.py")],
            cwd=str(module_dir), env={**os.environ, **env})
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                names = sorted(t.name for t in listed.tools)
                payload = None
                if call is not None:
                    result = await session.call_tool(call[0], call[1])
                    texts = [b.text for b in result.content if getattr(b, "type", "") == "text"]
                    payload = json.loads("\n".join(texts))
                    if isinstance(payload, dict) and "result" in payload and len(payload) == 1:
                        payload = payload["result"]
                return names, payload

    return asyncio.run(asyncio.wait_for(run(), timeout=60))
