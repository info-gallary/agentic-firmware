"""Vehicle service + safety kernel (in-process), the MAVSDK endpoint guard, and
the binder's rules."""
from __future__ import annotations

import asyncio
import json

import pytest

from atlasfw.inventory import Device, HardwareInventory
from atlasfw.manifest import ManifestError, parse_manifest
from atlasfw.runtime.binder import plan
from atlasfw.sim.world import read_pose
from atlasfw.vehicle.base import BackendError
from atlasfw.vehicle.mavsdk_backend import MavsdkBackend
from atlasfw.vehicle.service import VehicleService

HOME = (47.397742, 8.545594)
ENVELOPE = {"name": "t", "max_altitude_m": 40, "min_altitude_m": 3, "geofence_radius_m": 200,
            "max_speed_mps": 8, "min_battery_advance_pct": 30, "critical_battery_pct": 20,
            "max_mission_duration_s": 900}


@pytest.fixture
def sim_env(tmp_path, monkeypatch):
    env_file = tmp_path / "envelope.json"
    env_file.write_text(json.dumps(ENVELOPE))
    monkeypatch.setenv("ATLASFW_MODE", "sim")
    monkeypatch.setenv("ATLASFW_ENVELOPE", str(env_file))
    monkeypatch.setenv("ATLASFW_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("ATLASFW_SIM_POSE", str(tmp_path / "pose.json"))
    monkeypatch.setenv("ATLASFW_DEVICE", json.dumps({"id": "sim:vehicle", "source": "sim"}))
    monkeypatch.delenv("ATLASFW_SIM_WORLD", raising=False)
    return tmp_path


def test_multicopter_mission_and_kernel(sim_env):
    async def go():
        svc = VehicleService("px4-multicopter", "multirotor")
        tel = await svc.telemetry_payload()
        assert tel["ok"] and tel["backend"] == "kinematic" and tel["in_air"] is False
        # Takeoff before arming: refused by the kernel, never reaches the backend.
        r = await svc.actuate("takeoff", {"altitude_m": 20}, lambda b: b.takeoff(20))
        assert r["denied_by"] == "safety_kernel" and r["code"] == "precondition_not_met"
        assert (await svc.actuate("arm", {}, lambda b: b.arm()))["ok"]
        # Above the ceiling: refused, however the request is phrased upstream.
        r = await svc.actuate("takeoff", {"altitude_m": 150}, lambda b: b.takeoff(150))
        assert r["code"] == "alt_max_exceeded"
        assert (await svc.actuate("takeoff", {"altitude_m": 25}, lambda b: b.takeoff(25)))["ok"]
        far = {"latitude": 47.4100, "longitude": 8.5456, "altitude_m": 25}
        r = await svc.actuate("goto", far, lambda b: b.goto(47.41, 8.5456, 25))
        assert r["code"] == "geofence_radius"
        near = {"latitude": 47.3985, "longitude": 8.5460, "altitude_m": 25}
        r = await svc.actuate("goto", near, lambda b: b.goto(47.3985, 8.5460, 25))
        assert r["ok"] and r["distance_travelled_m"] > 50
        pose = read_pose(str(sim_env / "pose.json"))
        assert abs(pose.lat - 47.3985) < 1e-6 and pose.rel_alt_m == 25
        # Low battery: advancing refused, de-escalation always allowed.
        svc._backend.set_battery(15)
        r = await svc.actuate("goto", near, lambda b: b.goto(47.3985, 8.5460, 25))
        assert r["code"] == "battery_critical"
        assert (await svc.actuate("rtl", {}, lambda b: b.rtl()))["ok"]
        tel = await svc.telemetry_payload()
        assert tel["in_air"] is False and tel["advisories"][0]["code"] == "battery_critical"
        log = list((sim_env / "run").glob("*.module-px4-multicopter.jsonl"))[0].read_text()
        assert log.count('"safety_decision"') >= 8 and "alt_max_exceeded" in log
    asyncio.run(go())


def test_rover_mission(sim_env):
    async def go():
        svc = VehicleService("px4-rover", "ground-rover")
        r = await svc.actuate("drive_to", {"latitude": 47.3980, "longitude": 8.5460},
                              lambda b: b.drive_to(47.3980, 8.5460))
        assert r["code"] == "precondition_not_met"                 # not armed
        await svc.actuate("arm", {}, lambda b: b.arm())
        r = await svc.actuate("drive_to", {"latitude": 47.3980, "longitude": 8.5460, "speed_mps": 20},
                              lambda b: b.drive_to(47.3980, 8.5460, 20))
        assert r["code"] == "speed_exceeded"
        r = await svc.actuate("drive_to", {"latitude": 47.3980, "longitude": 8.5460},
                              lambda b: b.drive_to(47.3980, 8.5460))
        assert r["ok"]
        tel = await svc.telemetry_payload()
        assert "in_air" not in tel and tel["vehicle_class"] == "ground-rover"
        assert (await svc.actuate("stop", {}, lambda b: b.hold()))["ok"]
        r = await svc.actuate("rtl", {}, lambda b: b.rtl())
        assert r["ok"] and r["distance_m"] > 10
    asyncio.run(go())


def test_service_refuses_hardware_mode_and_missing_envelope(sim_env, monkeypatch):
    async def go():
        monkeypatch.setenv("ATLASFW_MODE", "hardware")
        r = await VehicleService("px4-multicopter", "multirotor").actuate("arm", {}, lambda b: b.arm())
        assert r["code"] == "real_hardware_blocked"
        monkeypatch.setenv("ATLASFW_MODE", "sim")
        monkeypatch.delenv("ATLASFW_ENVELOPE")
        r = await VehicleService("px4-multicopter", "multirotor").actuate("arm", {}, lambda b: b.arm())
        assert r["code"] == "no_envelope"
    asyncio.run(go())


@pytest.mark.parametrize("url", ["serial:///dev/ttyACM0:57600", "udpin://192.168.1.50:14540",
                                 "tcp://10.0.0.2:5760", "udp://drone.local:14550"])
def test_mavsdk_backend_refuses_real_hardware_endpoints(url):
    with pytest.raises(BackendError) as exc:
        MavsdkBackend(endpoint=url)
    assert exc.value.code == "real_hardware_blocked"


@pytest.mark.parametrize("url", ["udpin://0.0.0.0:14540", "udp://:14540", "tcp://127.0.0.1:5760"])
def test_mavsdk_backend_accepts_loopback(url):
    MavsdkBackend(endpoint=url)


# -- binder ------------------------------------------------------------------
def _m(**kw):
    base = {"name": "x", "kind": "perception", "version": "1", "hardware_required": [],
            "tools": ["t"], "sim_compatible": True, "real_hw_compatible": True}
    base.update(kw)
    return parse_manifest(base)


def _inv(mode="sim", *devices):
    inv = HardwareInventory(mode=mode)
    for d in devices:
        inv.add(d)
    return inv


VEH = Device("sim:vehicle", "vehicle", "kinematic multirotor", ["kinematic-sim", "multirotor"], "sim", "confirmed", simulated=True)
CAM1 = Device("v4l2:/dev/video0", "camera", "Lepton", ["thermal-camera"], "v4l2", "confirmed")
CAM2 = Device("v4l2:/dev/video2", "camera", "Boson", ["thermal-camera"], "v4l2", "inferred")
COPTER = _m(name="px4-multicopter", kind="actuator", hardware_required=["multirotor"],
            hardware_any_of=["px4-flight-controller", "kinematic-sim"], binds="multirotor",
            real_hw_compatible=False)
THERMAL = _m(name="thermal-hotspot", hardware_required=["thermal-camera"], binds="thermal-camera")


def test_binder_per_device_instances_and_env():
    p = plan(_inv("sim", VEH, CAM1, CAM2), [THERMAL, COPTER], base_env={"ATLASFW_MODE": "sim"},
             envelope_path="/env.json")
    names = [b.instance for b in p.bindings]
    assert names == ["px4-multicopter", "thermal-hotspot", "thermal-hotspot-2"]
    copter, t1, t2 = p.bindings
    assert copter.env["ATLASFW_ENVELOPE"] == "/env.json" and "ATLASFW_ENVELOPE" not in t1.env
    assert json.loads(t1.env["ATLASFW_DEVICE"])["id"] == "v4l2:/dev/video0"      # confirmed first
    assert json.loads(t2.env["ATLASFW_DEVICE"])["id"] == "v4l2:/dev/video2"


def test_binder_hardware_mode_never_attaches_actuators():
    hw_vehicle = Device("mavlink:1:1", "vehicle", "PX4 quadrotor", ["px4-flight-controller", "multirotor"],
                        "mavlink", "confirmed")
    sneaky = _m(name="sneaky", kind="actuator", hardware_required=["multirotor"], real_hw_compatible=True)
    p = plan(_inv("hardware", hw_vehicle, CAM1), [COPTER, sneaky, THERMAL])
    assert [b.instance for b in p.bindings] == ["thermal-hotspot"]
    reasons = {s.module: s.reason for s in p.skipped}
    assert "not enabled in this release" in reasons["px4-multicopter"]
    assert "not enabled in this release" in reasons["sneaky"]


def test_binder_reasons():
    hsi = _m(name="hyperspectral", hardware_required=["hyperspectral-camera"])
    off = _m(name="off", auto_attach=False)
    simless = _m(name="simless", sim_compatible=False)
    p = plan(_inv("sim", VEH), [hsi, off, simless, THERMAL], disable=["thermal-hotspot"])
    reasons = {s.module: s.reason for s in p.skipped}
    assert reasons["hyperspectral"] == "missing hardware: hyperspectral-camera"
    assert "auto_attach is false" in reasons["off"]
    assert reasons["simless"] == "not sim_compatible"
    assert reasons["thermal-hotspot"] == "disabled in config"
    assert [b.instance for b in plan(_inv("sim", VEH), [off], enable=["off"]).bindings] == ["off"]


def test_binder_refuses_possibly_real_mavlink_vehicle_in_sim():
    v = Device("mavlink:1:1", "vehicle", "PX4 quadrotor", ["px4-flight-controller", "multirotor"], "mavlink", "confirmed")
    inv = _inv("sim", v)
    inv.warnings.append("no Gazebo world")
    p = plan(inv, [COPTER])
    assert p.bindings == [] and "may be real" in p.skipped[0].reason


def test_manifest_validation():
    with pytest.raises(ManifestError):
        _m(kind="perception", safety_class="actuating")          # only actuators may actuate
    with pytest.raises(ManifestError):
        _m(kind="actuator", safety_class="passive")
    with pytest.raises(ManifestError):
        _m(binds="rgb-camera")                                   # binds must be required
    with pytest.raises(ManifestError):
        _m(entrypoint={"type": "http", "url": "ftp://x"})
    m = _m(entrypoint={"type": "http", "url": "https://gpu-box:8000/mcp", "headers": {"Authorization": "secret"}})
    assert m.entrypoint.to_dict()["headers"] == {"Authorization": "***"}   # never printed


def test_kernel_fails_closed_without_position_reference():
    from atlasfw.safety import SafetyEnvelope, SafetyKernel, VehicleState

    k = SafetyKernel(SafetyEnvelope.from_dict(ENVELOPE))
    blind = VehicleState(armed=True, in_air=True)              # telemetry not arrived yet
    v = k.evaluate("goto", {"latitude": 47.5, "longitude": 8.6, "altitude_m": 20}, blind)
    assert not v.allowed and v.code.value == "precondition_not_met"
    assert k.evaluate("rtl", {}, blind).allowed                 # de-escalation still allowed
