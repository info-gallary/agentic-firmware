"""Offline demo policy: a scripted agent that needs no API key.

It flies (or drives) a lawnmower survey over the scenario, calls every
perception tool that is bound at each stop, returns home and reports what the
sensors actually returned. It exercises the real pipeline -- detection,
binding, MCP modules, safety kernel, logging -- with a deterministic policy in
place of a language model, so `atlasfw demo` works on a fresh clone.

It is not an AI and does not pretend to be: the run log names the provider
"scripted".
"""
from __future__ import annotations

import json
from typing import Any, Callable

from .geo import destination
from .providers import ChatResponse, ToolCall

PERCEPTION_TOOLS = ("find_hotspots", "detect_objects", "classify_materials", "spectral_index")


def lawnmower(home_lat: float, home_lon: float, width_m: float = 120.0, height_m: float = 120.0,
              spacing_m: float = 40.0) -> list[tuple[float, float]]:
    """Back-and-forth survey legs north of home, centred on it east-west."""
    pts: list[tuple[float, float]] = []
    rows = max(1, int(height_m // spacing_m) + 1)
    cols = max(1, int(width_m // spacing_m) + 1)
    for r in range(rows):
        north = r * spacing_m
        order = range(cols) if r % 2 == 0 else reversed(range(cols))
        for c in order:
            east = -width_m / 2 + c * spacing_m
            lat, lon = destination(home_lat, home_lon, 0.0, north)
            lat, lon = destination(lat, lon, 90.0, east)
            pts.append((round(lat, 7), round(lon, 7)))
    return pts


def survey_policy(waypoints: list[tuple[float, float]] | Callable[[float, float], list[tuple[float, float]]],
                  altitude_m: float = 30.0) -> Callable:
    """A ScriptedProvider callable implementing the survey.

    `waypoints` may be a function of the vehicle's home (lat, lon); it is then
    resolved from the first telemetry reply, so the survey is centred on where
    the vehicle actually is (PX4's home, not the scenario file's).
    """
    state: dict[str, Any] = {"queue": None, "n": 0, "told": False, "waypoints": waypoints}

    def tool(names: list[str], verb: str) -> str | None:
        return next((n for n in names if n.endswith("__" + verb)), None)

    def build_queue(names: list[str]) -> list[list[tuple[str, dict]]]:
        """One entry per agent turn; each turn may hold several calls, which the
        loop executes in order (move first, then look)."""
        q: list[list[tuple[str, dict]]] = []
        waypoints = state["waypoints"]
        perception = [(n, {}) for n in names if any(n.endswith("__" + p) for p in PERCEPTION_TOOLS)]
        if tool(names, "takeoff"):        # multirotor
            q.append([(tool(names, "arm"), {}), (tool(names, "takeoff"), {"altitude_m": altitude_m})])
            for lat, lon in waypoints:
                q.append([(tool(names, "goto"), {"latitude": lat, "longitude": lon,
                                                 "altitude_m": altitude_m})] + perception)
            q.append([(tool(names, "rtl"), {})])
        elif tool(names, "drive_to"):     # rover
            q.append([(tool(names, "arm"), {})])
            for lat, lon in waypoints:
                q.append([(tool(names, "drive_to"), {"latitude": lat, "longitude": lon})] + perception)
            q.append([(tool(names, "rtl"), {})])
        elif perception:                  # no vehicle: just look
            q.append(perception)
        return [[(n, a) for n, a in turn if n] for turn in q if any(n for n, _ in turn)]

    def _home_from(messages: list[dict]) -> tuple[float, float]:
        for m in messages:
            if m.get("role") == "tool" and str(m.get("name", "")).endswith("__get_telemetry"):
                try:
                    t = json.loads(m.get("content") or "{}")
                    home = t.get("home") or {}
                    if home.get("latitude") is not None:
                        return float(home["latitude"]), float(home["longitude"])
                    pos = t.get("position") or {}
                    if pos.get("latitude") is not None:
                        return float(pos["latitude"]), float(pos["longitude"])
                except (ValueError, TypeError):
                    pass
        raise RuntimeError("survey needs a vehicle position from get_telemetry")

    def summarise(messages: list[dict]) -> tuple[str, list]:
        findings: list = []
        refused = 0
        for m in messages:
            if m.get("role") != "tool":
                continue
            try:
                payload = json.loads(m.get("content") or "{}")
            except json.JSONDecodeError:
                continue
            if payload.get("denied_by") == "safety_kernel":
                refused += 1
            for key in ("hotspots", "detections", "materials"):
                items = payload.get(key)
                if items:
                    findings.append({"tool": m.get("name"), key: items})
        hot = sum(len(f.get("hotspots", [])) for f in findings)
        det = sum(len(f.get("detections", [])) for f in findings)
        text = (f"Scripted survey of {len(state['waypoints'])} waypoints complete (simulated). "
                f"{hot} hotspot observation(s), {det} object detection(s) across all stops; "
                f"{refused} command(s) refused by the safety kernel.")
        return text, findings

    def policy(messages: list[dict], tools: list) -> ChatResponse:
        names = [t.name for t in tools]
        tel = tool(names, "get_telemetry")
        if tel and not state["told"]:
            state["told"] = True
            state["n"] += 1
            return ChatResponse(content="", tool_calls=[ToolCall(f"demo{state['n']}", tel, {})],
                                finish_reason="tool_calls", model="scripted-survey")
        if state["queue"] is None:
            if callable(state["waypoints"]):
                state["waypoints"] = state["waypoints"](*_home_from(messages))
            state["queue"] = build_queue(names)
        state["n"] += 1
        if state["queue"]:
            turn = state["queue"].pop(0)
            calls = [ToolCall(f"demo{state['n']}_{i}", name, args) for i, (name, args) in enumerate(turn)]
            return ChatResponse(content="", tool_calls=calls, finish_reason="tool_calls",
                                model="scripted-survey")
        summary, findings = summarise(messages)
        return ChatResponse(content="", finish_reason="tool_calls", model="scripted-survey",
                            tool_calls=[ToolCall(f"demo{state['n']}", "task_complete",
                                                 {"outcome": "success", "summary": summary,
                                                  "findings": findings[:20]})])

    return policy
