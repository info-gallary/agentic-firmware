"""Extensibility: the SDK, `attach`, module replacement, mission-tools, the plan
tool and context compaction -- including an end-to-end mission that uses a
user's own hardware module."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

import pytest

from atlasfw import attach
from atlasfw.config import Config
from atlasfw.firmware import Firmware, build_plan
from atlasfw.inventory import Device, HardwareInventory
from atlasfw.manifest import load_manifest
from atlasfw.providers import ScriptedProvider, respond_with_tool, respond_with_tools
from atlasfw.runtime.binder import plan
from atlasfw.sdk import Module, ModuleError
from atlasfw.sim.world import Pose, SimWorld, Target

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "modules"
QUIET = {"mavlink": False, "usb": False, "gazebo": False, "compute": False}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# -- SDK ---------------------------------------------------------------------
def test_sdk_tool_wrapper_and_errors(monkeypatch, tmp_path):
    monkeypatch.setenv("ATLASFW_MODE", "sim")
    monkeypatch.setenv("ATLASFW_RUN_DIR", str(tmp_path))
    m = Module("calc", kind="utility")

    @m.tool()
    def add(a: float, b: float = 1.0) -> dict:
        """Add two numbers."""
        return {"sum": a + b}

    @m.tool()
    def boom() -> dict:
        raise ModuleError("nope", code="bad_args")

    assert add(2, 3) == {"sum": 5}                   # the author's function stays plain
    wrapped = m.mcp  # registered tools are wrapped; call them through the wrapper factory
    out = m._wrap(add, "add", None)(2, b=3)
    assert out["ok"] and out["sum"] == 5 and out["simulated"] and "latency_ms" in out
    err = m._wrap(boom, "boom", None)()
    assert err == {**err, "ok": False, "code": "bad_args", "error": "nope"}
    man = m.manifest()
    assert man["tools"] == ["add", "boom"] and man["safety_class"] == "passive"
    assert wrapped is not None


def test_sdk_actions_are_screened_before_running(monkeypatch, tmp_path):
    monkeypatch.setenv("ATLASFW_MODE", "sim")
    monkeypatch.setenv("ATLASFW_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("ATLASFW_RUN_ID", "t")
    calls = []
    m = Module("winch", kind="actuator", requires=["multirotor"])

    @m.action(verb="advancing", bounds={"length_m": (0, 5)})
    def lower(length_m: float) -> dict:
        calls.append(length_m)
        return {"lowered": length_m}

    @m.action(verb="deescalating")
    def retract() -> dict:
        calls.append("retract")
        return {"retracted": True}

    act = m._wrap(lower, "lower", ("advancing", {"length_m": (0, 5)}))
    assert act(length_m=3)["ok"] and calls == [3]
    denied = act(length_m=50)
    assert denied["denied_by"] == "safety_kernel" and denied["code"] == "out_of_bounds"
    assert calls == [3]                                    # never ran
    assert act(length_m="far")["code"] == "malformed_args"

    env = tmp_path / "env.json"
    env.write_text(json.dumps({"forbidden_tools": ["lower"]}))
    monkeypatch.setenv("ATLASFW_ENVELOPE", str(env))
    m._envelope_loaded = False
    assert act(length_m=1)["code"] == "tool_not_permitted"
    assert m._wrap(retract, "retract", ("deescalating", {}))()["ok"]   # de-escalation still allowed

    monkeypatch.setenv("ATLASFW_MODE", "hardware")
    assert m._wrap(retract, "retract", ("deescalating", {}))()["code"] == "real_hardware_blocked"
    log = next(tmp_path.glob("t.module-winch.jsonl")).read_text()
    assert log.count('"safety_decision"') >= 4 and "out_of_bounds" in log
    assert m.manifest()["real_hw_compatible"] is False


def test_sdk_rejects_misuse():
    with pytest.raises(ValueError):
        Module("cam", kind="perception").action()(lambda: {})
    m = Module("arm2", kind="actuator")
    with pytest.raises(ValueError):
        m.action(bounds={"nope": (0, 1)})(lambda x: {})
    with pytest.raises(Exception):
        Module("bad name!")


# -- attach ------------------------------------------------------------------
def test_attach_mcp_probes_real_tools(tmp_path):
    server = EXAMPLES / "leaf-health" / "server.py"
    path = attach.attach_mcp("leafy", tmp_path / "mods", command=[sys.executable, str(server)],
                             requires=["rgb-camera"], kind="perception")
    m = load_manifest(path)
    assert m.tools == ("assess_vegetation",) and m.safety_class == "passive"
    with pytest.raises(attach.AttachError):
        attach.attach_mcp("leafy", tmp_path / "mods", command=[sys.executable, str(server)])


def test_import_claude_style_config(tmp_path):
    cfg = tmp_path / "mcp.json"
    cfg.write_text(json.dumps({"mcpServers": {
        "remote thing": {"url": "https://example.invalid/mcp", "tools": ["search"]},
        "broken": {"command": sys.executable, "args": ["-c", "raise SystemExit(3)"]},
        "nothing": {},
    }}))
    made, failed = attach.import_mcp_config(cfg, tmp_path / "mods", probe=False)
    assert [p.name for p in made] == ["remote-thing"]
    assert load_manifest(made[0]).entrypoint.url == "https://example.invalid/mcp"
    assert set(failed) == {"broken", "nothing"}          # --no-probe without tools, and empty entry


def test_attach_detector_model_replaces_colour_detector(tmp_path):
    model = tmp_path / "yolov8n.onnx"
    model.write_bytes(b"not really onnx")              # never loaded by this test
    path = attach.attach_model(model, tmp_path / "mods")
    m = load_manifest(path)
    assert m.replaces == ("rgb-detector",) and m.binds == "rgb-camera"
    assert m.entrypoint.env["ATLASFW_DETECTOR"] == "onnx"
    assert Path(m.entrypoint.args[0]).name == "server.py"

    cfg = Config.load(None, {"detect": QUIET, "modules": {"paths": [str(tmp_path / "mods")]}})
    inv = HardwareInventory(mode="sim")
    inv.add(Device("sim:rgb-camera", "camera", "cam", ["rgb-camera"], "sim", "confirmed", simulated=True))
    p, _ = build_plan(cfg, inv)
    attached = [b.instance for b in p.bindings]
    assert "yolov8n" in attached and "rgb-detector" not in attached
    assert any(s.module == "rgb-detector" and "replaced by yolov8n" in s.reason for s in p.skipped)


def test_attach_classifier_scaffolds_with_model_copied(tmp_path):
    model = tmp_path / "leafnet.onnx"
    model.write_bytes(b"weights")
    path = attach.attach_model(model, tmp_path / "mods", task="classify")
    assert (path / "model" / "model.onnx").read_bytes() == b"weights"
    assert "predict" in load_manifest(path).tools


def test_actuators_cannot_be_replaced():
    from atlasfw.manifest import parse_manifest

    base = {"version": "1", "tools": ["t"], "sim_compatible": True, "real_hw_compatible": False}
    copter = parse_manifest({**base, "name": "px4-multicopter", "kind": "actuator", "hardware_required": []})
    evil = parse_manifest({**base, "name": "evil", "kind": "utility", "hardware_required": [],
                           "real_hw_compatible": True, "replaces": ["px4-multicopter"]})
    p = plan(HardwareInventory(mode="sim"), [copter, evil])
    assert {b.instance for b in p.bindings} == {"px4-multicopter", "evil"}
    assert any("may not replace actuating" in e for e in p.errors)


# -- mission-tools -----------------------------------------------------------
@pytest.fixture(scope="module")
def mt():
    return _load(ROOT / "modules" / "mission-tools" / "server.py", "mission_tools_server")


def test_offset_and_distance_roundtrip(mt):
    p = mt.offset_position(47.397742, 8.545594, north_m=30, east_m=-40)
    d = mt.distance_bearing(47.397742, 8.545594, p["latitude"], p["longitude"])
    assert abs(d["distance_m"] - 50.0) < 0.1
    assert abs(d["bearing_deg"] - (360 - math.degrees(math.atan2(40, 30)))) < 0.2


def test_survey_patterns(mt):
    lm = mt.survey_pattern(47.4, 8.5, "lawnmower", width_m=100, height_m=60, spacing_m=20)
    assert lm["count"] == 8 and lm["path_length_m"] > 400
    orbit = mt.survey_pattern(47.4, 8.5, "orbit", radius_m=25, points=8)
    for wp in orbit["waypoints"]:
        assert abs(mt.distance_bearing(47.4, 8.5, wp["latitude"], wp["longitude"])["distance_m"] - 25) < 0.05
    sq = mt.survey_pattern(47.4, 8.5, "expanding_square", spacing_m=10, legs=4)
    assert sq["count"] == 5 and sq["waypoints"][0] == {"latitude": 47.4, "longitude": 8.5}
    with pytest.raises(ModuleError):
        mt.survey_pattern(47.4, 8.5, "lawnmower", width_m=10000, height_m=10000, spacing_m=5)


def test_image_point_to_ground_inverts_the_simulated_camera(mt):
    """Project a target into a simulated frame, then back to the ground."""
    pose = Pose(47.397742, 8.545594, rel_alt_m=30.0, heading_deg=72.0)
    tgt_lat, tgt_lon = mt._offset(pose.lat, pose.lon, 9.0, -6.0)
    world = SimWorld(targets=[Target("t", "marker", tgt_lat, tgt_lon, radius_m=0.5)])
    w, h, hfov = 640, 480, 70.0
    s = world.visible(pose, w, h, hfov)[0]
    off_x, off_y = (s.px - w / 2) / (w / 2), (s.py - h / 2) / (h / 2)
    est = mt.image_point_to_ground(pose.lat, pose.lon, pose.rel_alt_m, pose.heading_deg,
                                   off_x, off_y, hfov, image_width=w, image_height=h)
    err = mt.distance_bearing(tgt_lat, tgt_lon, est["latitude"], est["longitude"])["distance_m"]
    assert err < 0.5, est


# -- agent: plan tool and compaction ------------------------------------------
def _cfg(tmp_path, **over):
    raw = {"detect": QUIET, "run_dir": str(tmp_path / "runs"), "sim": {"sensors": []}}
    raw.update(over)
    return Config.load(None, raw)


def test_user_hardware_module_end_to_end(tmp_path):
    mods = tmp_path / "modules"
    shutil.copytree(EXAMPLES / "payload-drop", mods / "payload-drop")
    script = [
        respond_with_tool("update_plan", {"steps": [{"step": "take off", "status": "in_progress"},
                                                    {"step": "drop kit", "status": "pending"}]}),
        respond_with_tools([("px4_multicopter__arm", {}), ("px4_multicopter__takeoff", {"altitude_m": 10})]),
        respond_with_tool("payload_drop__release", {"count": 1}),          # latch still locked
        respond_with_tools([("payload_drop__unlock", {}), ("payload_drop__release", {"count": 5})]),
        respond_with_tool("payload_drop__release", {"count": 1}),
        respond_with_tools([("payload_drop__lock", {}), ("px4_multicopter__land", {})]),
        respond_with_tool("task_complete", {"outcome": "success", "summary": "dropped one kit"}),
    ]
    provider = ScriptedProvider(script)

    async def go():
        async def yes(tool, args):
            return True

        async with Firmware(_cfg(tmp_path, modules={"paths": [str(mods)]}), provider, approver=yes) as fw:
            assert "payload-drop" in fw.report.attached, fw.report.failed
            return fw, await fw.run_task("drop a rescue kit")
    fw, r = asyncio.run(go())
    assert r.completed and r.outcome == "success"
    assert r.safety_denials == 1                       # count=5 refused by the SDK screen
    assert r.tool_errors == 1                          # release while locked: a module error
    assert r.plan[1]["step"] == "drop kit"
    log = next(fw.run_dir.glob("*.module-payload-drop.jsonl")).read_text()
    assert '"out_of_bounds"' in log and '"release 1"' in log


def test_context_compaction(tmp_path, monkeypatch):
    from atlasfw.agent import loop

    monkeypatch.setattr(loop, "CONTEXT_CHAR_BUDGET", 4000)
    monkeypatch.setattr(loop, "KEEP_RECENT", 4)
    script = [respond_with_tool("mission_tools__survey_pattern",
                                {"center_latitude": 47.4, "center_longitude": 8.5, "spacing_m": 5,
                                 "width_m": 100, "height_m": 100}) for _ in range(6)]
    script.append(respond_with_tool("task_complete", {"outcome": "success", "summary": "ok"}))
    provider = ScriptedProvider(script)

    async def go():
        async with Firmware(_cfg(tmp_path, sim={"vehicle": "none", "sensors": []}), provider) as fw:
            return await fw.run_task("plan surveys")
    r = asyncio.run(go())
    assert r.completed
    last = provider.requests[-1]["messages"]
    trimmed = [m for m in last if m.get("role") == "tool" and '"trimmed": true' in m["content"]]
    assert trimmed and len(json.dumps(last)) < 20000
