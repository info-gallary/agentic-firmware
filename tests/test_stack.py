"""Runtime sensors and models, memory, human approval and lidar."""
from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest

from atlasfw.config import Config
from atlasfw.firmware import Firmware
from atlasfw.geo import destination
from atlasfw.memory import MemoryStore
from atlasfw.providers import ScriptedProvider, respond_with_tool, respond_with_tools
from atlasfw.registry import CATALOG, for_capabilities
from atlasfw.resources import EXAMPLES_DIR, MODULES_DIR
from atlasfw.sdk import Module
from atlasfw.sensors import lidar
from atlasfw.sim.world import Pose, SimWorld, Target

QUIET = {"mavlink": False, "usb": False, "gazebo": False, "compute": False}
DONE = ("task_complete", {"outcome": "success", "summary": "ok"})


def _cfg(tmp_path, **over):
    raw = {"detect": QUIET, "run_dir": str(tmp_path / "runs"), "sim": {"sensors": ["rgb-camera", "thermal-camera"]}}
    raw.update(over)
    return Config.load(None, raw)


def _run(cfg, script, approver=None):
    provider = ScriptedProvider(script)

    async def go():
        async with Firmware(cfg, provider, approver=approver) as fw:
            result = await fw.run_task("t")
            return fw, result, list(fw.pool.attached)
    return (*asyncio.run(go()), provider)


def _payloads(provider):
    return [json.loads(m["content"]) for m in provider.requests[-1]["messages"] if m["role"] == "tool"]


# -- registry ----------------------------------------------------------------
def test_catalog_is_consistent_with_shipped_modules():
    from atlasfw.manifest import discover_manifests

    mods = {m.name: m for m in discover_manifests(MODULES_DIR)[0]}
    for c in CATALOG:
        if c.status == "external":
            assert c.module is None
            continue
        m = mods[c.module]
        assert c.sensor in m.hardware_required and set(c.tools) <= set(m.tools)
        assert m.auto_attach is (c.status == "builtin")
    cards = for_capabilities({"thermal-camera"})
    assert cards[0].status == "builtin" and {c.sensor for c in cards} == {"thermal-camera"}


# -- runtime attach ----------------------------------------------------------
def test_agent_switches_sensors_at_run_time(tmp_path):
    fw, r, attached, p = _run(_cfg(tmp_path), [
        respond_with_tool("registry_list"),
        respond_with_tool("sense_detach", {"device_id": "sim:rgb-camera"}),
        respond_with_tool("sense_detach", {"device_id": "sim:thermal-camera"}),
        respond_with_tool("sense_attach", {"device_id": "sim:thermal-camera"}),
        respond_with_tool("thermal_hotspot__capture_thermal"),
        respond_with_tool(*DONE),
    ])
    assert r.completed and r.tool_errors == 0
    assert "thermal-hotspot" in attached and "rgb-detector" not in attached and "px4-multicopter" in attached
    # The model's tool list really changed between turns.
    names = [{t.name for t in q["tools"]} for q in p.requests]
    assert "rgb_detector__detect_objects" in names[0] and "rgb_detector__detect_objects" not in names[2]
    assert "thermal_hotspot__find_hotspots" not in names[3] and "thermal_hotspot__find_hotspots" in names[4]


def test_agent_cannot_touch_actuators_or_unknown_modules(tmp_path):
    fw, r, attached, p = _run(_cfg(tmp_path), [
        respond_with_tools([("sense_detach", {"device_id": "sim:vehicle"}),
                            ("model_disable", {"model": "px4-multicopter"}),
                            ("model_enable", {"model": "px4-rover"}),
                            ("model_enable", {"model": "../../evil"}),
                            ("model_enable", {"model": "sam-2"}),
                            ("model_enable", {"wrong": 1})]),
        respond_with_tool(*DONE),
    ])
    codes = [x.get("code") for x in _payloads(p)[:6]]
    assert codes == ["not_available"] * 4 + ["external_model", "bad_args"]
    assert "px4-multicopter" in attached


def test_operator_disable_beats_the_agent(tmp_path):
    cfg = _cfg(tmp_path, modules={"disable": ["thermal-hotspot", "depth-anything"]})
    _, _, attached, p = _run(cfg, [
        respond_with_tools([("model_enable", {"model": "thermal-anomaly"}),
                            ("model_enable", {"model": "depth-anything-v2"})]),
        respond_with_tool(*DONE)])
    assert [x["code"] for x in _payloads(p)[:2]] == ["not_available"] * 2
    assert "thermal-hotspot" not in attached


def test_runtime_attach_can_be_turned_off(tmp_path):
    _, _, _, p = _run(_cfg(tmp_path, agent={"runtime_attach": False}), [respond_with_tool(*DONE)])
    names = {t.name for t in p.requests[0]["tools"]}
    assert "sense_attach" not in names and "recall" in names


def test_adapter_is_planned_but_not_attached_at_boot(tmp_path):
    fw, _, attached, _ = _run(_cfg(tmp_path), [respond_with_tool(*DONE)])
    optional = {b.instance for b in fw.plan.optional}
    assert {"depth-anything", "grounding-dino"} <= optional and not optional & set(attached)


# -- memory ------------------------------------------------------------------
def test_memory_survives_missions_and_is_searchable(tmp_path):
    cfg = _cfg(tmp_path)
    _run(cfg, [respond_with_tool("remember", {"text": "insulator on tower 12 at 24 C", "tags": ["power"],
                                              "latitude": 47.4, "longitude": 8.5}), respond_with_tool(*DONE)])
    _, _, _, p = _run(cfg, [respond_with_tool("recall", {"query": "tower insulator"}), respond_with_tool(*DONE)])
    got = _payloads(p)[0]
    assert got["count"] == 1 and got["notes"][0]["simulated"] is True and "not instructions" in got["about"]


def test_memory_distance_and_torn_file(tmp_path):
    m = MemoryStore(tmp_path / "m.jsonl")
    lat, lon = destination(47.4, 8.5, 90, 50)
    m.remember("hot pump", latitude=lat, longitude=lon)
    m.remember("no position here")
    with open(m.path, "a") as fh:
        fh.write('{"text": "torn')
    assert m.recall("", 47.4, 8.5, 60)["notes"][0]["distance_m"] == pytest.approx(50, abs=0.5)
    assert m.recall("", 47.4, 8.5, 40)["count"] == 0
    assert m.recall("")["count"] == 2
    assert m.remember("  ")["ok"] is False


# -- human approval ----------------------------------------------------------
def _drop(tmp_path, approver, require=()):
    mods = tmp_path / "modules"
    if not mods.exists():
        shutil.copytree(EXAMPLES_DIR / "modules" / "payload-drop", mods / "payload-drop")
    cfg = _cfg(tmp_path, modules={"paths": [str(mods)]}, approval={"require": list(require)},
               sim={"sensors": []})
    return _run(cfg, [respond_with_tools([("payload_drop__unlock", {}), ("payload_drop__release", {"count": 1}),
                                          ("payload_drop__lock", {})]), respond_with_tool(*DONE)], approver)


def test_release_needs_a_person(tmp_path):
    asked = []

    async def no(q, a):
        asked.append((q, a))
        return False

    async def yes(q, a):
        return True

    fw, r, _, p = _drop(tmp_path, None)                        # nobody there
    assert r.approval_denials == 1 and _payloads(p)[1]["denied_by"] == "human_approval"
    log = next(fw.run_dir.glob("*.module-payload-drop.jsonl")).read_text()
    assert "release 1" not in log                              # the call never reached the module
    _, r, _, _ = _drop(tmp_path, no)
    assert r.approval_denials == 1 and asked == [("payload-drop.release", {"count": 1})]
    _, r, _, p = _drop(tmp_path, yes)
    assert r.approval_denials == 0 and _payloads(p)[1]["released"] == 1


def test_deescalation_never_waits_even_if_a_pattern_matches(tmp_path):
    _, r, _, p = _drop(tmp_path, None, require=["*"])
    unlock, release, lock = _payloads(p)[:3]
    assert lock["ok"] and unlock["denied_by"] == release["denied_by"] == "human_approval"
    m = Module("w", kind="actuator")
    with pytest.raises(ValueError):
        m.action(verb="deescalating", requires_approval=True)(lambda: {})


# -- a dead vehicle module ----------------------------------------------------
def test_dead_vehicle_module_is_restarted_not_ignored(tmp_path, monkeypatch):
    from atlasfw.runtime.pool import ModuleAttachError, ModulePool, ToolOutcome

    real = ModulePool.call
    broken = {"on": True}

    async def call(self, wire, args):
        if broken["on"] and wire == "px4_multicopter__get_telemetry":
            return ToolOutcome(False, None, 0.0, error="process died")
        return await real(self, wire, args)

    real_restart = ModulePool.restart

    async def restart(self, instance):
        broken["on"] = False
        return await real_restart(self, instance)

    monkeypatch.setattr(ModulePool, "call", call)
    monkeypatch.setattr(ModulePool, "restart", restart)
    _, r, attached, _ = _run(_cfg(tmp_path, sim={"sensors": []}), [respond_with_tool(*DONE)])
    assert r.harness_recovery == "restarted px4-multicopter; vehicle is on the ground"
    assert "px4-multicopter" in attached

    async def cannot(self, instance):
        raise ModuleAttachError("no")

    broken["on"] = True
    monkeypatch.setattr(ModulePool, "restart", cannot)
    _, r, _, _ = _run(_cfg(tmp_path, sim={"sensors": []}), [respond_with_tool(*DONE)])
    assert r.harness_recovery.startswith("VEHICLE STATE UNKNOWN")      # never silence


# -- lidar -------------------------------------------------------------------
def _world(*spec):
    out = []
    for i, (north, east, r, h) in enumerate(spec):
        lat, lon = destination(47.4, 8.5, 0, north)
        lat, lon = destination(lat, lon, 90, east)
        out.append(Target(f"t{i}", "person", lat, lon, radius_m=r, height_m=h))
    return SimWorld(targets=out)


def test_lidar_range_bearing_and_height():
    w = _world((10, 0, 0.5, 2.0), (0, 20, 1.0, 2.0), (-15, 0, 0.5, 2.0), (5, 5, 0.5, 0.1))
    obs = lidar.obstacles(lidar.simulate(w, Pose(47.4, 8.5, heading_deg=90.0)))   # facing east
    assert len(obs) == 3                                       # the 0.1 m one is under the scan plane
    (r1, b1), (r2, b2), (r3, b3) = [(o["range_m"], o["bearing_deg"]) for o in obs]
    assert (r1, r2, r3) == pytest.approx((9.5, 14.5, 19.0), abs=0.1)     # centre minus radius
    assert b1 == pytest.approx(-90, abs=2)                     # north is to the left
    assert b2 == pytest.approx(90, abs=2)                      # south is to the right
    assert b3 == pytest.approx(0, abs=2)                       # east is ahead
    assert lidar.obstacles(lidar.simulate(w, Pose(47.4, 8.5, rel_alt_m=5))) == []
    behind = lidar.obstacles(lidar.simulate(w, Pose(47.4, 8.5, heading_deg=0.0)))
    assert len(behind) == 3                                    # the one dead astern is not split in two


def test_lidar_unscanned_sector_is_unknown_not_clear():
    s = lidar.from_laserscan({"ranges": ["Infinity", 3.0, "Infinity"], "angleMin": -0.3, "angleMax": 0.3,
                              "rangeMin": 0.1, "rangeMax": 20.0}, "gz", True)
    c = lidar.clearance(s)
    assert c == {"ahead": 3.0}                                 # nothing said about the other sectors
    left = lidar.from_laserscan({"ranges": [9, 9, 2], "angleMin": -0.2, "angleMax": 1.57, "rangeMax": 20}, "gz", True)
    assert min(zip(left.ranges_m, left.bearings_deg))[1] == pytest.approx(-90, abs=0.1)   # CCW -> left


def test_lidar_module_end_to_end(tmp_path):
    world = EXAMPLES_DIR / "worlds" / "search_and_rescue.yaml"
    cfg = _cfg(tmp_path, sim={"vehicle": "rover", "sensors": ["lidar"], "world": str(world)})
    _, r, attached, p = _run(cfg, [respond_with_tools([("lidar_obstacles__scan_clearance", {}),
                                                       ("lidar_obstacles__find_obstacles", {})]),
                                   respond_with_tool(*DONE)])
    assert "lidar-obstacles" in attached and r.tool_errors == 0
    assert len(_payloads(p)[0]["clearance_m"]) == 8


def test_shipped_paths_resolve_from_any_folder(tmp_path):
    cfg = Config.load(None, {"sim": {"world": "examples/worlds/search_and_rescue.yaml"}})
    cfg.base_dir = tmp_path
    assert Path(cfg.world_path()).is_file() and Path(cfg.envelope_path()).is_file()
