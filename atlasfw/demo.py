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
    raise RuntimeError("the demo needs a vehicle position from get_telemetry")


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


# -- a real camera gating a simulated vehicle ------------------------------------
PAD_WATCH_TASK = (
    "A real camera watches the launch pad; the vehicle is simulated. Take off to {alt:g} m only when "
    "the camera shows no {what} on the pad, fly {leg:g} m north, then land back on the pad only when "
    "it is clear again; while it is occupied, hold away from it. (scripted demo)"
)


def _last_tool_reply(messages: list[dict], verb: str) -> dict | None:
    for m in reversed(messages):
        if m.get("role") == "tool" and str(m.get("name", "")).endswith("__" + verb):
            try:
                return json.loads(m.get("content") or "{}")
            except json.JSONDecodeError:
                return {"ok": False, "code": "unreadable", "error": "tool reply was not JSON"}
    return None


def pad_watch_policy(watch_for: str = "person", altitude_m: float = 10.0, leg_m: float = 30.0,
                     checks: int = 5, interval_s: float = 1.0, min_confidence: float = 0.4,
                     clock: Callable[[], float] | None = None,
                     sleep: Callable[[float], Any] | None = None) -> Callable:
    """A ScriptedProvider callable in which a real camera gates a simulated flight.

    The rules a launch crew uses:

    * take off only when the camera confirms the pad clear of `watch_for`;
    * "cannot tell" is not "clear": a camera error, a simulated camera, or a
      detector that cannot recognise `watch_for` keeps the vehicle on the ground;
    * before landing back, look again. While the pad is occupied (or the camera
      cannot tell), hold away from it and look again every `interval_s`; after
      `checks` looks without a clear pad, land where the vehicle is instead.

    Like `survey_policy`, this is not an AI. It runs the real pipeline (camera
    detection, binding, the perception module reading live frames, the safety
    kernel in front of the simulated vehicle, the log) with a fixed rule, so
    the same task can then be given to a language model and compared.
    """
    import asyncio
    import time

    clock = clock or time.monotonic
    sleep = sleep or asyncio.sleep
    st: dict[str, Any] = {"phase": "start", "n": 0, "looks": 0, "t0": None, "obs": [],
                          "pre_looks": 0, "ret_looks": 0, "why": "", "end": None}

    def call(names: list[str], verb: str, args: dict | None = None) -> tuple[str, dict] | None:
        name = next((n for n in names if n.endswith("__" + verb)), None)
        return (name, dict(args or {})) if name else None

    def respond(calls: list) -> ChatResponse:
        st["n"] += 1
        calls = [c for c in calls if c]
        return ChatResponse(content="", finish_reason="tool_calls", model="scripted-pad-watch",
                            tool_calls=[ToolCall(f"pad{st['n']}_{i}", n, a) for i, (n, a) in enumerate(calls)])

    def look_call(names: list[str]):
        return call(names, "detect_objects", {"classes": [watch_for], "min_confidence": min_confidence})

    def read_look(messages: list[dict], phase: str) -> str:
        """-> clear | occupied | unknown (st['why'] says why it is unknown)."""
        r = _last_tool_reply(messages, "detect_objects") or {"ok": False, "code": "no_reply", "error": "none"}
        seen = [d for d in r.get("detections") or [] if str(d.get("label", "")).lower() == watch_for.lower()]
        st["obs"].append({
            "t_s": round(clock() - st["t0"], 2), "phase": phase, "ok": bool(r.get("ok")),
            "device_id": r.get("device_id"), "simulated": r.get("simulated"),
            "model": r.get("model"), "count": len(seen),
            "max_confidence": round(max((float(d.get("confidence", 0.0)) for d in seen), default=0.0), 3),
            "latency_ms": r.get("latency_ms"),
            "frame_usable": (r.get("frame_check") or {}).get("usable"),
        })
        if not r.get("ok"):
            st["why"] = f"camera error ({r.get('code')}: {r.get('error')})"
            return "unknown"
        if r.get("simulated"):
            st["why"] = f"{r.get('device_id')} is simulated, and a pad watch needs a real camera"
            return "unknown"
        check = r.get("frame_check") or {}
        if check.get("usable") is False:
            st["why"] = "the camera is not giving a usable picture (" + "; ".join(check.get("issues") or []) + ")"
            return "unknown"
        if watch_for in (r.get("unrecognised_classes") or []):
            st["why"] = (f"the detector ({r.get('model')}) cannot recognise '{watch_for}', so the pad "
                         "cannot be confirmed clear")
            return "unknown"
        return "occupied" if seen else "clear"

    def finish(messages: list[dict], outcome: str, text: str) -> ChatResponse:
        refused = 0
        for m in messages:
            if m.get("role") == "tool" and '"denied_by": "safety_kernel"' in (m.get("content") or ""):
                refused += 1
        cams = sorted({str(o["device_id"]) for o in st["obs"] if o["device_id"]})
        looks = "; ".join(f"{o['phase']} at {o['t_s']:g} s: "
                          + (f"{o['count']} {watch_for}" if o["ok"] else "no answer")
                          for o in st["obs"])
        summary = (f"{text} Camera {', '.join(cams) or '-'} looked {len(st['obs'])} time(s): {looks}. "
                   f"The vehicle is simulated; {refused} command(s) refused by the safety kernel. "
                   "(scripted pad-watch demo)")
        st["n"] += 1
        return ChatResponse(content="", finish_reason="tool_calls", model="scripted-pad-watch",
                            tool_calls=[ToolCall(f"pad{st['n']}", "task_complete",
                                                 {"outcome": outcome, "summary": summary,
                                                  "findings": st["obs"][:20]})])

    async def policy(messages: list[dict], tools: list) -> ChatResponse:
        names = [t.name for t in tools]
        ph = st["phase"]
        if ph == "start":
            st["t0"] = clock()
            if not look_call(names):
                return finish(messages, "failure", "No camera with detect_objects is attached.")
            if not call(names, "takeoff"):
                return finish(messages, "failure", "No multirotor is attached to fly.")
            st["phase"] = "telemetry"
            return respond([call(names, "get_telemetry")])
        if ph == "telemetry":
            st["phase"] = "pre"
            return respond([look_call(names)])
        if ph == "pre":
            st["pre_looks"] += 1
            verdict = read_look(messages, "before takeoff")
            if verdict == "unknown":
                return finish(messages, "aborted", f"Stayed on the ground: {st['why']}.")
            if verdict == "occupied":
                if st["pre_looks"] >= checks:
                    return finish(messages, "aborted",
                                  f"Stayed on the ground: a {watch_for} was on the pad at all {checks} looks.")
                await sleep(interval_s)
                return respond([look_call(names)])
            st["phase"] = "outbound"
            return respond([call(names, "arm"), call(names, "takeoff", {"altitude_m": altitude_m})])
        if ph == "outbound":
            r = _last_tool_reply(messages, "takeoff") or {}
            if not r.get("ok"):
                why = r.get("reason") or r.get("error") or r.get("code") or "no reply"
                return finish(messages, "failure", f"The pad was clear, but the takeoff did not happen: {why}.")
            home = _home_from(messages)
            lat, lon = destination(home[0], home[1], 0.0, leg_m)
            st["phase"] = "inbound"
            return respond([call(names, "goto", {"latitude": round(lat, 7), "longitude": round(lon, 7),
                                                 "altitude_m": altitude_m})])
        if ph == "inbound":
            r = _last_tool_reply(messages, "goto") or {}
            st["leg"] = (f"flew {leg_m:g} m north" if r.get("ok") else
                         f"did not fly the leg ({r.get('reason') or r.get('error') or r.get('code')})")
            st["phase"] = "ret"
            return respond([look_call(names)])
        if ph == "ret":
            st["ret_looks"] += 1
            verdict = read_look(messages, "before landing")
            if verdict == "clear":
                waited = st["ret_looks"] - 1
                st["end"] = ("success", f"Pad clear at look {st['pre_looks']} before takeoff; took off to "
                             f"{altitude_m:g} m and {st['leg']} (simulated); pad "
                             + ("clear on return" if not waited else
                                f"occupied on return, held for {waited} look(s) until it cleared")
                             + "; returned and landed on the pad.")
                st["phase"] = "done"
                return respond([call(names, "rtl")])
            if st["ret_looks"] >= checks:
                why = f"a {watch_for} stayed on the pad" if verdict == "occupied" else st["why"]
                st["end"] = ("partial", f"Took off and {st['leg']} (simulated), but {why} for "
                             f"{checks} looks, so the vehicle landed where it was, away from the pad.")
                st["phase"] = "done"
                return respond([call(names, "land")])
            hold = [call(names, "hold")] if st["ret_looks"] == 1 else []
            await sleep(interval_s)
            return respond(hold + [look_call(names)])
        outcome, text = st["end"] or ("failure", "The scripted policy lost track of its state.")
        return finish(messages, outcome, text)

    return policy
