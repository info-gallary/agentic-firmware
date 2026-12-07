"""Real-vehicle control: authorisation, binder, pre-arm check, pilot takeover.

No vehicle is involved: the MAVSDK backend is replaced by a fake where a
connection would be needed. The same code path runs against PX4 SIH/SITL in
benchmarks/real_vehicle_sih.py.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from atlasfw.agent.prompts import build_system_prompt
from atlasfw.approval import ApprovalGate
from atlasfw.config import Config
from atlasfw.firmware import Firmware
from atlasfw.inventory import Device, HardwareInventory
from atlasfw.manifest import discover_manifests
from atlasfw.realvehicle import RealVehicleError, approval_patterns, authorize
from atlasfw.resources import MODULES_DIR
from atlasfw.runtime.binder import plan
from atlasfw.safety import SafetyEnvelope
from atlasfw.vehicle.base import ActionResult, BackendError, Telemetry, VehicleBackend
from atlasfw.vehicle.mavsdk_backend import MavsdkBackend
from atlasfw.vehicle.preflight import evaluate
from atlasfw.vehicle.service import VehicleService
from atlasfw.vehicle.takeover import TakeoverMonitor

ENV = SafetyEnvelope.from_dict({"name": "field", "geofence_radius_m": 50, "max_altitude_m": 20})
GOOD = {"GF_ACTION": 3, "GF_MAX_HOR_DIST": 80.0, "GF_MAX_VER_DIST": 40.0, "COM_RC_IN_MODE": 0,
        "NAV_RCL_ACT": 2, "COM_RCL_EXCEPT": 0, "NAV_DLL_ACT": 2, "COM_DLL_EXCEPT": 0,
        "COM_LOW_BAT_ACT": 3, "RC_MAP_KILL_SW": 7}
HEALTHY = {"is_global_position_ok": True, "is_home_position_ok": True, "is_armable": True}
PX4 = Device("mavlink:1:1", "vehicle", "PX4 quadrotor", ["px4-flight-controller", "multirotor", "gnss"],
             "mavlink", "confirmed", address={"mavlink": "serial:///dev/ttyACM0:57600"})
ROVER = Device("mavlink:1:1", "vehicle", "PX4 rover", ["px4-flight-controller", "ground-rover", "gnss"],
               "mavlink", "confirmed", address={"mavlink": "udpin://0.0.0.0:14540"})


# -- pre-arm check -------------------------------------------------------------
def test_preflight_passes_with_px4_failsafes_on():
    rep = evaluate(GOOD, ENV, "multirotor", HEALTHY)
    assert rep.passed, [c.detail for c in rep.failures()]


@pytest.mark.parametrize("param,value,check", [
    ("GF_ACTION", 1, "geofence action"),                 # warning only
    ("GF_MAX_HOR_DIST", 0.0, "geofence horizontal"),     # fence off
    ("GF_MAX_HOR_DIST", 40.0, "geofence horizontal"),    # PX4 fence inside the 50 m envelope
    ("GF_MAX_VER_DIST", 10.0, "geofence vertical"),      # below the 20 m ceiling
    ("COM_RC_IN_MODE", 4, "pilot input"),                # manual control disabled
    ("COM_RC_IN_MODE", 1, "pilot input"),                # MAVLink only: no transmitter
    ("NAV_RCL_ACT", 7, "remote-control loss action"),    # "Hold (no failsafe)"
    ("COM_RCL_EXCEPT", 2, "remote-control loss in auto modes"),
    ("NAV_DLL_ACT", 0, "link loss action"),
    ("COM_DLL_EXCEPT", 3, "link loss in auto modes"),
    ("COM_LOW_BAT_ACT", 0, "battery failsafe"),          # warning only
    ("RC_MAP_KILL_SW", 0, "kill switch"),
])
def test_preflight_refuses_each_missing_failsafe(param, value, check):
    rep = evaluate({**GOOD, param: value}, ENV, "multirotor", HEALTHY)
    assert not rep.passed and [c.name for c in rep.failures()] == [check]


def test_preflight_unreadable_params_health_and_rovers():
    rep = evaluate({**GOOD, "NAV_DLL_ACT": None}, ENV, "multirotor", HEALTHY)
    assert [c.name for c in rep.failures()] == ["read NAV_DLL_ACT"]      # e.g. not PX4
    rep = evaluate(GOOD, ENV, "multirotor", {**HEALTHY, "is_armable": False})
    assert [c.name for c in rep.failures()] == ["PX4 arming checks"]
    rover = evaluate({**GOOD, "GF_MAX_VER_DIST": 0.0}, ENV, "ground-rover", HEALTHY)
    assert rover.passed and not any(c.name == "geofence vertical" for c in rover.checks)
    from types import SimpleNamespace                      # the loader already rejects radius 0
    no_fence = SimpleNamespace(geofence_radius_m=0, max_altitude_m=20)
    assert "envelope fence" in [c.name for c in evaluate(GOOD, no_fence, "multirotor", HEALTHY).failures()]


# -- pilot takeover ------------------------------------------------------------
def test_takeover_latches_only_after_the_firmware_engaged(tmp_path):
    m = TakeoverMonitor(tmp_path / "latch.json")
    m.observe(mode="POSCTL", armed=False, in_air=False)        # on the ground in a manual mode
    m.observe(armed=True)
    m.commanding()                                             # takeoff sent; mode still POSCTL
    m.observe(mode="POSCTL")                                   # stale sample: not a takeover
    assert m.reason is None and not m.engaged
    m.observe(mode="TAKEOFF", in_air=True)
    assert m.engaged
    m.observe(mode="HOLD")
    assert m.reason is None
    m.observe(mode="POSCTL")                                   # the pilot flips the switch
    assert m.reason and "POSCTL" in m.reason
    # A restarted module reads the latch back.
    assert TakeoverMonitor(tmp_path / "latch.json").reason == m.reason


def test_takeover_disarm_rules():
    air = TakeoverMonitor()
    air.observe(mode="HOLD", armed=True, in_air=True)
    air.commanding()
    air.observe(armed=False)                                   # kill switch in the air
    assert "in the air" in air.reason
    landed = TakeoverMonitor()
    landed.observe(mode="HOLD", armed=True, in_air=True)
    landed.commanding()
    landed.observe(mode="LAND")
    landed.observe(in_air=False)
    landed.observe(armed=False)                                # normal auto-disarm after landing
    assert landed.reason is None and not landed.engaged
    rover = TakeoverMonitor(vehicle_class="ground-rover")
    rover.observe(mode="HOLD", armed=True)
    rover.commanding()
    rover.observe(armed=False)                                 # the firmware never disarms a rover
    assert "rover was disarmed" in rover.reason


# -- binder and authorisation -----------------------------------------------------
def _inv(mode, *devs):
    inv = HardwareInventory(mode=mode)
    for d in devs:
        inv.add(d)
    return inv


def test_binder_real_vehicle_matrix():
    manifests, _ = discover_manifests(MODULES_DIR)
    off = plan(_inv("hardware", PX4), manifests, envelope_path="/e.json")
    assert not any(b.manifest.is_actuating for b in off.bindings)

    on = plan(_inv("hardware", PX4), manifests, envelope_path="/e.json", real_vehicle=True,
              module_env={"mission-tools": {"ATLASFW_REAL_VEHICLE": "1"},
                          "px4-multicopter": {"ATLASFW_REAL_VEHICLE": "0"}})
    by = {b.instance: b for b in on.bindings}
    assert by["px4-multicopter"].env["ATLASFW_REAL_VEHICLE"] == "1"     # set last, cannot be overridden
    assert "ATLASFW_REAL_VEHICLE" not in by["mission-tools"].env        # nor granted to another module

    rover = plan(_inv("hardware", ROVER), manifests, real_vehicle=True)
    assert "px4-rover" in [b.instance for b in rover.bindings]

    for bad in (Device(**{**PX4.to_dict(), "simulated": True}),
                Device(**{**PX4.to_dict(), "confidence": "inferred"}),
                Device(**{**PX4.to_dict(), "capabilities": ["ardupilot-flight-controller", "multirotor"]})):
        p = plan(_inv("hardware", bad), manifests, real_vehicle=True)
        assert not any(b.manifest.is_actuating for b in p.bindings), bad

    sim = plan(_inv("sim", Device("sim:vehicle", "vehicle", "kinematic", ["kinematic-sim", "multirotor"],
                                  "sim", "confirmed", simulated=True)), manifests, real_vehicle=True)
    assert all("ATLASFW_REAL_VEHICLE" not in b.env for b in sim.bindings)


def _write_env(tmp_path, radius=50):
    path = tmp_path / "field.json"
    path.write_text(json.dumps({"name": "field", "geofence_radius_m": radius, "max_altitude_m": 20}))
    return path


def test_authorize_names_every_gap(tmp_path):
    with pytest.raises(RealVehicleError) as err:
        authorize(Config.load(None, {}))
    msg = str(err.value)
    assert "mode: hardware" in msg and "actuation.real_vehicle" in msg and "safety.envelope" in msg
    cfg = Config.load(None, {"mode": "hardware", "actuation": {"real_vehicle": True},
                             "safety": {"envelope": str(_write_env(tmp_path, radius=0))}})
    with pytest.raises(RealVehicleError, match="geofence_radius_m"):
        authorize(cfg)
    cfg = Config.load(None, {"mode": "hardware", "actuation": {"real_vehicle": True},
                             "safety": {"envelope": str(_write_env(tmp_path))}})
    assert authorize(cfg).geofence_radius_m == 50
    with pytest.raises(ValueError):
        Config.load(None, {"actuation": {"real_vehicle": "yes"}})


def test_firmware_refuses_before_detecting_anything(tmp_path):
    cfg = Config.load(None, {"mode": "hardware", "run_dir": str(tmp_path / "runs")})
    with pytest.raises(RealVehicleError):
        asyncio.run(Firmware(cfg, real_vehicle=True).boot())
    assert not (tmp_path / "runs").exists()


def test_forced_approvals_cover_motion_not_deescalation():
    manifests, _ = discover_manifests(MODULES_DIR)
    p = plan(_inv("hardware", PX4), manifests, real_vehicle=True)
    gate = ApprovalGate(approval_patterns(p.bindings))
    copter = next(b for b in p.bindings if b.instance == "px4-multicopter")
    assert gate.needs(copter.manifest, "px4-multicopter", "arm")
    assert gate.needs(copter.manifest, "px4-multicopter", "takeoff")
    assert not gate.needs(copter.manifest, "px4-multicopter", "goto")
    for tool in ("land", "rtl", "hold"):
        assert not gate.needs(copter.manifest, "px4-multicopter", tool)


def test_prompt_says_the_vehicle_is_real():
    inv = _inv("hardware", PX4)
    assert "REAL VEHICLE" in build_system_prompt(inv, real_vehicle=True)
    assert "not enabled for this run" in build_system_prompt(inv)


# -- endpoints -------------------------------------------------------------------
@pytest.mark.parametrize("url", ["serial:///dev/ttyACM0:57600", "serial://COM5:57600",
                                 "udpin://0.0.0.0:14540", "udpout://192.168.1.50:14550"])
def test_real_backend_accepts_vehicle_links(url):
    assert MavsdkBackend(endpoint=url, real_vehicle=True).name == "px4"


def test_real_backend_rejects_unknown_scheme():
    with pytest.raises(BackendError):
        MavsdkBackend(endpoint="http://drone.local", real_vehicle=True)


# -- the service choke point -------------------------------------------------------
class FakeReal(VehicleBackend):
    name = "px4"
    real_vehicle = True

    def __init__(self, preflight_ok=True):
        self.override_reason = None
        self.preflight_ok = preflight_ok
        self.calls: list[str] = []
        self.state = Telemetry(connected=True, latitude=47.0, longitude=8.0, home_latitude=47.0,
                               home_longitude=8.0, battery_pct=90.0)

    async def connect(self, timeout_s=60.0):
        pass

    async def close(self):
        pass

    async def telemetry(self):
        return self.state

    async def preflight(self, envelope):
        return evaluate(GOOD if self.preflight_ok else {**GOOD, "NAV_DLL_ACT": 0}, envelope,
                        "multirotor", HEALTHY)

    async def arm(self):
        self.calls.append("arm")
        self.state.armed = True
        return ActionResult(True, "armed")

    async def hold(self):
        return ActionResult(True, "holding")

    async def rtl(self, timeout_s=600.0):
        return ActionResult(True, "returned")

    async def land(self, timeout_s=300.0):
        self.calls.append("land")
        return ActionResult(True, "landed")


@pytest.fixture
def real_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ATLASFW_MODE", "hardware")
    monkeypatch.setenv("ATLASFW_ENVELOPE", str(_write_env(tmp_path)))
    monkeypatch.setenv("ATLASFW_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("ATLASFW_RUN_ID", "t")
    monkeypatch.setenv("ATLASFW_TELEMETRY_HZ", "0")
    return tmp_path


def _service(backend):
    svc = VehicleService("px4-multicopter", "multirotor")
    svc._build_backend = lambda: backend
    return svc


def test_service_gate_needs_authorised_mavlink_vehicle(real_env, monkeypatch):
    svc = VehicleService("px4-multicopter", "multirotor")
    monkeypatch.setenv("ATLASFW_DEVICE", json.dumps(PX4.to_dict()))
    with pytest.raises(BackendError) as exc:
        svc._build_backend()                                   # no ATLASFW_REAL_VEHICLE
    assert exc.value.code == "real_hardware_blocked"
    monkeypatch.setenv("ATLASFW_REAL_VEHICLE", "1")
    monkeypatch.setenv("ATLASFW_DEVICE", json.dumps({"id": "sim:vehicle", "source": "sim"}))
    with pytest.raises(BackendError):
        svc._build_backend()                                   # authorised, but not a MAVLink vehicle
    monkeypatch.setenv("ATLASFW_DEVICE", json.dumps(PX4.to_dict()))
    backend = svc._build_backend()
    assert backend.real_vehicle and backend.name == "px4"


def test_service_preflight_gates_arming(real_env):
    async def go():
        bad = FakeReal(preflight_ok=False)
        r = await _service(bad).actuate("arm", {}, lambda b: b.arm())
        assert r["code"] == "preflight_failed" and bad.calls == []
        assert any("NAV_DLL_ACT" in f for f in r["failures"])
        good = FakeReal()
        r = await _service(good).actuate("arm", {}, lambda b: b.arm())
        assert r["ok"] and good.calls == ["arm"]
        tel = await _service(good).telemetry_payload()
        assert tel["simulated"] is False and tel["control"] == "firmware"
    asyncio.run(go())
    log = next(real_env.glob("t.module-px4-multicopter.jsonl")).read_text()
    assert '"preflight"' in log


def test_pilot_override_blocks_even_deescalation(real_env):
    async def go():
        fake = FakeReal()
        svc = _service(fake)
        fake.override_reason = "a pilot switched the vehicle to POSCTL"
        for tool, fn in (("land", lambda b: b.land()), ("rtl", lambda b: b.rtl()), ("arm", lambda b: b.arm())):
            r = await svc.actuate(tool, {}, fn)
            assert r["denied_by"] == "pilot_override", tool
        assert fake.calls == []
        tel = await svc.telemetry_payload()
        assert tel["control"] == "pilot" and "POSCTL" in tel["pilot_override"]
    asyncio.run(go())


# -- command line --------------------------------------------------------------
@pytest.mark.parametrize("argv, needle", [
    (["preflight"], "--real-vehicle"),
    (["preflight", "--real-vehicle"], "not authorised"),
    (["plan", "--real-vehicle"], "actuation.real_vehicle"),
    (["preflight", "--real-vehicle", "--mode", "hardware"], "safety.envelope"),
])
def test_cli_refuses_unauthorised_real_vehicle(argv, needle, tmp_path, monkeypatch):
    from atlasfw import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ATLASFW_CONFIG", raising=False)
    with pytest.raises(SystemExit) as err:
        cli.main(argv)
    assert needle in str(err.value.code)


def test_cli_parser_offers_real_vehicle_flag_where_it_matters():
    from atlasfw import cli

    parser = cli.build_parser()
    for cmd in (["plan"], ["preflight"], ["run", "task"], ["chat"]):
        assert parser.parse_args(cmd + ["--real-vehicle"]).real_vehicle is True
        assert parser.parse_args(cmd).real_vehicle is False
    with pytest.raises(SystemExit):
        parser.parse_args(["detect", "--real-vehicle"])


def test_arm_is_reported_only_when_telemetry_confirms_it():
    """A frozen autopilot (seen in PX4 SIH) acknowledged arming and then went
    silent; the backend used to report "armed" anyway."""
    from types import SimpleNamespace

    async def go(becomes_armed):
        b = MavsdkBackend(endpoint="udpin://0.0.0.0:14540", vehicle_class="ground-rover", real_vehicle=True)

        async def arm():
            if becomes_armed:
                b._state.armed = True

        b._drone = SimpleNamespace(action=SimpleNamespace(arm=arm))
        b._poll, b.arm_confirm_s = 0.01, 0.05
        return await b.arm()

    assert asyncio.run(go(True)).ok
    with pytest.raises(BackendError) as err:
        asyncio.run(go(False))
    assert err.value.code == "arm_unconfirmed"


def test_new_run_clears_a_stale_takeover_latch(tmp_path):
    cfg = Config.load(None, {"run_dir": str(tmp_path / "runs"), "memory": {"enabled": False}})
    run = tmp_path / "runs" / "reused"
    run.mkdir(parents=True)
    (run / "pilot_override.px4-rover.json").write_text(json.dumps({"reason": "earlier run"}))
    fw = Firmware(cfg, inventory=HardwareInventory(mode="sim"), run_id="reused")
    try:
        asyncio.run(fw.boot())
    finally:
        asyncio.run(fw.shutdown())
    assert not list(run.glob("pilot_override.*.json"))
    # ...while a module restarted inside a run still reads the latch back
    latch = run / "pilot_override.px4-rover.json"
    TakeoverMonitor(latch, "ground-rover")._latch("a pilot switched the vehicle to MANUAL")
    assert TakeoverMonitor(latch, "ground-rover").reason.startswith("a pilot switched")
