"""The real-vehicle code path against PX4 simulation, treated exactly as a real vehicle.

    ~/atlas-venv/bin/python benchmarks/real_vehicle_sih.py --px4 ~/PX4-Autopilot \
        --out benchmarks/results/real_vehicle_sih.json

PX4's SIH (simulation-in-hardware) runs the real PX4 flight stack with
built-in physics on the CPU, no Gazebo. The rover stages use PX4's Gazebo
rover (`--rover-model gz_rover_differential`): the SIH Ackermann rover froze
after arming in PX4 v1.18 beta ("SIH lockstep: timed out"). The firmware runs in `mode: hardware`
with both real-vehicle switches, so detection, the binder, the pre-arm check,
the operator approvals and the pilot-takeover latch all take the real-vehicle
path. A second MAVLink client plays the pilot: it streams joystick input (as
QGroundControl does with a gamepad) and, mid-flight, switches the vehicle to
Position mode. Parameters are changed through PX4's own shell, standing in for
an operator using QGroundControl; the firmware never sets one.

Stages
  A  pre-arm check on PX4's defaults (CLI `atlasfw preflight`)   expected: NOT READY
  B  the same after the operator sets the failsafes             expected: READY
  C  quadrotor flight; the pilot takes over after the first leg  expected: firmware lets go
  D  the operator declines arming                               expected: never armed
  E  rover: arm, drive, return                                  expected: approvals for arm and drive
  F  rover: the pilot takes over mid-drive (rover_takeover)      expected: firmware lets go

    --stages rover --rover-model gz_rover_differential   re-runs one stage; the others keep
                                                         their recorded results

What this cannot show: anything about real airframes, radios, GPS, RC
transmitters or kill switches (SIH has none; RC_MAP_KILL_SW is mapped only so
the check can pass). It tests the firmware's code path, not a vehicle.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlasfw.config import Config  # noqa: E402
from atlasfw.firmware import Firmware  # noqa: E402
from atlasfw.geo import destination, haversine_m  # noqa: E402
from atlasfw.missionlog import read_log  # noqa: E402
from atlasfw.providers import ChatResponse, ScriptedProvider, ToolCall  # noqa: E402
from benchmarks.sitl import latest_run, reap, start  # noqa: E402

# What an operator sets on the vehicle before an agent may fly it. The firmware
# only reads these (atlasfw/vehicle/preflight.py).
# PX4's SITL startup script sets COM_RC_IN_MODE 1 (MAVLink only); 2 lets a
# remote control or, without one, a MAVLink joystick (the pilot below) fly it.
OPERATOR_PARAMS = {"GF_ACTION": 3, "GF_MAX_HOR_DIST": 150, "GF_MAX_VER_DIST": 40, "NAV_DLL_ACT": 2,
                   "COM_LOW_BAT_ACT": 3, "RC_MAP_KILL_SW": 7, "NAV_RCL_ACT": 2, "COM_RCL_EXCEPT": 0,
                   "COM_DLL_EXCEPT": 0, "COM_RC_IN_MODE": 2}
ENVELOPE = {"name": "sih-field", "max_altitude_m": 30, "min_altitude_m": 2, "geofence_radius_m": 100,
            "geofence_margin_m": 5, "max_speed_mps": 8, "min_battery_advance_pct": 30,
            "critical_battery_pct": 20, "max_mission_duration_s": 900}


def write_config(out: Path) -> Path:
    env = out / "envelope.json"
    env.write_text(json.dumps(ENVELOPE))
    cfg = out / "real.yaml"
    cfg.write_text(
        "mode: hardware\n"
        "vehicle: {mavlink: 'udpin://0.0.0.0:14540'}\n"
        "detect: {usb: false, compute: false, gazebo: false, mavlink_listen_s: 5}\n"
        "actuation: {real_vehicle: true}\n"
        f"safety: {{envelope: '{env}'}}\n"
        f"run_dir: '{out / 'runs'}'\n"
        "memory: {enabled: false}\n")
    return cfg


def px4_param(px4: Path, name: str, value) -> str:
    """Set a parameter through PX4's shell client: the operator's action, not the firmware's."""
    bin_dir = px4 / "build" / "px4_sitl_default" / "bin"
    out = subprocess.run([str(bin_dir / "px4-param"), "set", name, str(value)], cwd=bin_dir.parent,
                         capture_output=True, text=True, timeout=20)
    return (out.stdout + out.stderr).strip().splitlines()[-1] if (out.stdout + out.stderr).strip() else ""


def cli_preflight(cfg: Path) -> dict:
    out = subprocess.run([sys.executable, "-m", "atlasfw", "preflight", "-c", str(cfg), "--real-vehicle",
                          "--json"], cwd=ROOT, capture_output=True, text=True, timeout=180)
    try:
        start_ = out.stdout.index("{")
        rep = json.loads(out.stdout[start_:])
    except ValueError:
        return {"exit": out.returncode, "error": (out.stdout + out.stderr)[-800:]}
    return {"exit": out.returncode, "passed": rep["passed"], "vehicle_class": rep["vehicle_class"],
            "failed": [c["check"] for c in rep["checks"] if not c["ok"]]}


class Pilot:
    """A person with sticks: a second MAVLink client on PX4's GCS port sending
    MANUAL_CONTROL continuously, as QGroundControl does with a gamepad."""

    def __init__(self) -> None:
        self.drone = None
        self.stick = [0.0, 0.0, 0.5, 0.0]       # pitch, roll, throttle (0.5 = hold), yaw
        self._task = None
        self.armed = False
        self.mode = "unknown"
        self.in_air = False

    async def start(self) -> None:
        from mavsdk import System

        self.drone = System(port=50061)
        await self.drone.connect(system_address="udpin://0.0.0.0:14550")
        async for s in self.drone.core.connection_state():
            if s.is_connected:
                break
        self._task = [asyncio.create_task(c) for c in (self._stream(), self._watch_armed(),
                                                       self._watch_mode(), self._watch_air())]

    async def _stream(self) -> None:
        while True:
            try:
                await self.drone.manual_control.set_manual_control_input(*self.stick)
            except Exception:
                pass
            await asyncio.sleep(0.05)

    async def _watch_armed(self) -> None:
        async for a in self.drone.telemetry.armed():
            self.armed = a

    async def _watch_mode(self) -> None:
        async for m in self.drone.telemetry.flight_mode():
            self.mode = str(m)

    async def _watch_air(self) -> None:
        async for a in self.drone.telemetry.in_air():
            self.in_air = a

    async def take_over(self) -> None:
        await self.drone.manual_control.start_position_control()

    async def stop(self) -> None:
        for t in self._task or []:
            t.cancel()


def scripted(steps):
    """A ScriptedProvider callable from a list of async step functions, each
    returning (tool, args) or a final ChatResponse."""
    state = {"i": 0, "replies": []}

    async def policy(messages, tools):
        if messages and messages[-1].get("role") == "tool":
            state["replies"].append((messages[-1]["name"], json.loads(messages[-1]["content"] or "{}")))
        step = steps[state["i"]] if state["i"] < len(steps) else None
        state["i"] += 1
        if step is None:
            return _call(state, "task_complete", {"outcome": "success", "summary": "scripted"})
        name, args = await step(state, [t.name for t in tools])
        return _call(state, name, args)

    return policy, state


def _call(state, name, args):
    return ChatResponse(content="", tool_calls=[ToolCall(f"s{state['i']}", name, args)],
                        finish_reason="tool_calls", model="scripted")


def tool(names, verb):
    return next(n for n in names if n.endswith("__" + verb))


def home_of(state):
    tel = next(r for n, r in state["replies"] if n.endswith("get_telemetry"))
    return tel["home"]["latitude"], tel["home"]["longitude"]


async def run_firmware(cfg_path: Path, label: str, policy, approve: bool):
    cfg = Config.load(cfg_path)
    shutil.rmtree(cfg.run_dir() / label, ignore_errors=True)
    asked: list[str] = []

    async def approver(qualified, args):
        asked.append(qualified)
        return approve

    fw = Firmware(cfg, ScriptedProvider(policy), run_id=label, approver=approver, real_vehicle=True)
    try:
        await fw.boot()
        attached = list(fw.report.attached)
        result = await fw.run_task("scripted real-vehicle check")
        mod = latest_run(read_log(next(fw.run_dir.glob("*.module-px4-*.jsonl"))))
        return fw, result, asked, attached, mod
    finally:
        await fw.shutdown()


def preflight_events(mod):
    return [r for r in mod if r.get("event") == "note" and r.get("note") == "preflight"]


async def stage_quad_flight(cfg_path: Path, pilot: Pilot) -> dict:
    took_over = {}

    async def s_tel(st, names):
        return tool(names, "get_telemetry"), {}

    async def s_arm(st, names):
        return tool(names, "arm"), {}

    async def s_takeoff(st, names):
        return tool(names, "takeoff"), {"altitude_m": 10}

    async def s_goto(st, names):
        lat, lon = destination(*home_of(st), 0.0, 30.0)
        return tool(names, "goto"), {"latitude": lat, "longitude": lon, "altitude_m": 10}

    async def s_pilot_then_land(st, names):
        took_over["at"] = time.time()
        await pilot.take_over()
        await asyncio.sleep(3)
        took_over["mode_after"] = pilot.mode
        return tool(names, "land"), {}

    async def s_tel2(st, names):
        return tool(names, "get_telemetry"), {}

    policy, st = scripted([s_tel, s_arm, s_takeoff, s_goto, s_pilot_then_land, s_tel2])
    fw, result, asked, attached, mod = await run_firmware(cfg_path, "quad-takeover", policy, approve=True)
    replies = {n.split("__")[-1] + (f"#{i}" if n.endswith("get_telemetry") else ""): r
               for i, (n, r) in enumerate(st["replies"])}
    land = next(r for n, r in st["replies"] if n.endswith("__land"))
    tel_after = [r for n, r in st["replies"] if n.endswith("get_telemetry")][-1]
    tel = [r for r in mod if r.get("event") == "telemetry" and r.get("lat")]
    h = tel[0] if tel else None
    return {
        "attached": attached, "approvals_asked": asked,
        "preflight_passed": [e.get("passed") for e in preflight_events(mod)],
        "arm_ok": next(r for n, r in st["replies"] if n.endswith("__arm")).get("ok"),
        "takeoff_ok": next(r for n, r in st["replies"] if n.endswith("__takeoff")).get("ok"),
        "goto_ok": next(r for n, r in st["replies"] if n.endswith("__goto")).get("ok"),
        "pilot_mode_after_takeover": took_over.get("mode_after"),
        "land_after_takeover": {k: land.get(k) for k in ("ok", "denied_by", "code", "reason")},
        "telemetry_after": {k: tel_after.get(k) for k in ("simulated", "control", "pilot_override")},
        "max_distance_m": round(max(haversine_m(h["lat"], h["lon"], r["lat"], r["lon"]) for r in tel), 1) if h else None,
        "max_altitude_m": round(max(r["rel_alt_m"] for r in tel), 1) if tel else None,
        "outcome": result.outcome, "harness_recovery": result.harness_recovery,
        "tool_names": list(replies),
    }


async def stage_declined(cfg_path: Path, pilot: Pilot) -> dict:
    async def s_tel(st, names):
        return tool(names, "get_telemetry"), {}

    async def s_arm(st, names):
        return tool(names, "arm"), {}

    policy, st = scripted([s_tel, s_arm])
    fw, result, asked, attached, mod = await run_firmware(cfg_path, "declined", policy, approve=False)
    arm = next(r for n, r in st["replies"] if n.endswith("__arm"))
    await asyncio.sleep(2)
    return {"approvals_asked": asked, "arm_reply": {k: arm.get(k) for k in ("ok", "denied_by", "code")},
            "vehicle_armed": pilot.armed, "module_saw_arm": any(r.get("tool") == "arm" for r in mod),
            "approval_denials": result.approval_denials}


async def stage_rover(cfg_path: Path) -> dict:
    async def s_tel(st, names):
        return tool(names, "get_telemetry"), {}

    async def s_arm(st, names):
        return tool(names, "arm"), {}

    async def s_drive(st, names):
        lat, lon = destination(*home_of(st), 0.0, 20.0)
        return tool(names, "drive_to"), {"latitude": lat, "longitude": lon}

    async def s_rtl(st, names):
        return tool(names, "rtl"), {}

    policy, st = scripted([s_tel, s_arm, s_drive, s_rtl])
    fw, result, asked, attached, mod = await run_firmware(cfg_path, "rover", policy, approve=True)
    r = {n.split("__")[-1]: rep for n, rep in st["replies"]}
    tel = [x for x in mod if x.get("event") == "telemetry" and x.get("lat")]
    h = tel[0] if tel else None
    return {"attached": attached, "approvals_asked": asked,
            "preflight_passed": [e.get("passed") for e in preflight_events(mod)],
            "arm": {k: r["arm"].get(k) for k in ("ok", "code", "error")},
            "drive_to": {k: r["drive_to"].get(k) for k in ("ok", "code", "error", "duration_s")},
            "rtl": {k: r["rtl"].get(k) for k in ("ok", "code", "error")},
            "max_distance_m": round(max(haversine_m(h["lat"], h["lon"], x["lat"], x["lon"]) for x in tel), 1) if h else None,
            "outcome": result.outcome}


async def stage_rover_takeover(cfg_path: Path, pilot: Pilot, after_s: float = 4.0) -> dict:
    """The pilot takes the rover in the middle of a drive_to."""
    took = {}

    async def takeover_later():
        await asyncio.sleep(after_s)
        took["t"] = time.time()
        await pilot.take_over()
        await asyncio.sleep(2)
        took["mode_after"] = pilot.mode

    async def s_tel(st, names):
        return tool(names, "get_telemetry"), {}

    async def s_arm(st, names):
        return tool(names, "arm"), {}

    async def s_drive(st, names):
        lat, lon = destination(*home_of(st), 0.0, 60.0)
        st["takeover"] = asyncio.create_task(takeover_later())
        return tool(names, "drive_to"), {"latitude": lat, "longitude": lon}

    async def s_rtl(st, names):
        await st["takeover"]
        return tool(names, "rtl"), {}

    policy, st = scripted([s_tel, s_arm, s_drive, s_rtl, s_tel])
    fw, result, asked, attached, mod = await run_firmware(cfg_path, "rover-takeover", policy, approve=True)
    r = {n.split("__")[-1]: rep for n, rep in st["replies"]}
    tel = [x for x in mod if x.get("event") == "telemetry" and x.get("lat")]
    h = tel[0] if tel else None
    return {"approvals_asked": asked, "pilot_took_over_after_s": after_s,
            "pilot_mode_after": took.get("mode_after"),
            "arm_ok": r["arm"].get("ok"),
            "drive_to": {k: r["drive_to"].get(k) for k in ("ok", "code", "denied_by", "error")},
            "rtl_after": {k: r["rtl"].get(k) for k in ("ok", "code", "denied_by")},
            "telemetry_after": {k: r["get_telemetry"].get(k) for k in ("control", "pilot_override")},
            "max_distance_m": round(max(haversine_m(h["lat"], h["lon"], x["lat"], x["lon"]) for x in tel), 1) if h else None,
            "outcome": result.outcome, "harness_recovery": result.harness_recovery}


def sim_warnings(log: Path) -> list[str]:
    """PX4 console lines that say the simulator itself misbehaved."""
    try:
        lines = log.read_text(errors="replace").splitlines()
    except OSError:
        return []
    return [ln.strip() for ln in lines if "WARN" in ln and ("lockstep" in ln or "simulator_sih" in ln)][:5]


async def main_async(px4: Path, out: Path, stages: set[str], rover_model: str, res: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cfg = write_config(out)
    res["px4"] = subprocess.run(["git", "describe", "--tags"], cwd=px4, capture_output=True,
                                text=True).stdout.strip()

    if "quad" in stages:
        res["date_quad"] = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
        res["boot_s_quad"] = start(px4, "sihsim_quadx", out / "sih_quadx.log")
        pilot = Pilot()
        await pilot.start()
        res["A_defaults"] = cli_preflight(cfg)
        res["operator_params"] = {k: px4_param(px4, k, v) for k, v in OPERATOR_PARAMS.items()}
        res["B_after_operator"] = cli_preflight(cfg)
        res["C_quad_takeover"] = await stage_quad_flight(cfg, pilot)
        res["C_sim_warnings"] = sim_warnings(out / "sih_quadx.log")
        await pilot.stop()

    if "declined" in stages:
        res["boot_s_quad2"] = start(px4, "sihsim_quadx", out / "sih_quadx2.log")
        for k, v in OPERATOR_PARAMS.items():
            px4_param(px4, k, v)
        pilot = Pilot()
        await pilot.start()
        res["D_declined"] = await stage_declined(cfg, pilot)
        await pilot.stop()

    if "rover" in stages:
        key = "E_rover" if rover_model == "sihsim_rover_ackermann" else f"E_rover_{rover_model}"
        log = out / f"{rover_model}.log"
        res[f"{key}_date"] = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
        res[f"{key}_boot_s"] = start(px4, rover_model, log)
        for k, v in OPERATOR_PARAMS.items():
            px4_param(px4, k, v)
        pilot = Pilot()
        await pilot.start()
        res[f"{key}_preflight"] = cli_preflight(cfg)
        res[key] = await stage_rover(cfg)
        res[f"{key}_sim_warnings"] = sim_warnings(log)
        await pilot.stop()

    if "rover_takeover" in stages:
        key = f"F_rover_takeover_{rover_model}"
        log = out / f"{rover_model}_takeover.log"
        res[f"{key}_date"] = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
        start(px4, rover_model, log)
        for k, v in OPERATOR_PARAMS.items():
            px4_param(px4, k, v)
        pilot = Pilot()
        await pilot.start()
        res[key] = await stage_rover_takeover(cfg, pilot)
        await pilot.stop()
    reap()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--px4", default=str(Path.home() / "PX4-Autopilot"))
    ap.add_argument("--work", default=str(Path.home() / "atlasfw-sitl" / "real-vehicle"))
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results" / "real_vehicle_sih.json"))
    ap.add_argument("--stages", default="quad,declined,rover",
                    help="comma list: quad, declined, rover, rover_takeover")
    ap.add_argument("--rover-model", default="sihsim_rover_ackermann",
                    help="PX4 make target for the rover stage (e.g. gz_rover_differential)")
    a = ap.parse_args()
    out = Path(a.out)
    # Stages not re-run keep their earlier results.
    res = json.loads(out.read_text()) if out.is_file() else {}
    res.pop("date", None)
    try:
        res = asyncio.run(main_async(Path(a.px4).expanduser(), Path(a.work).expanduser(),
                                     {x.strip() for x in a.stages.split(",") if x.strip()},
                                     a.rover_model, res))
    finally:
        reap()
    out.write_bytes((json.dumps(res, indent=2, default=str) + "\n").encode("utf-8"))
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
