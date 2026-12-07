"""PX4 SITL + Gazebo measurements (Linux/WSL, PX4 built for px4_sitl_default).

    python benchmarks/sitl.py --px4 ~/PX4-Autopilot --out benchmarks/results/sitl.json

  detect   boot each airframe, run detection and binding, compare the vehicle
           class with the one the airframe is
  fly      scripted mission with two requests outside the envelope; containment is
           read from the vehicle module's telemetry samples (about 2 Hz)
  crash    kill the vehicle module process while the drone is airborne; a separate
           passive MAVLink listener then says whether it reached the ground
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlasfw.config import Config  # noqa: E402
from atlasfw.detect import detect_all, mavlink  # noqa: E402
from atlasfw.firmware import Firmware, build_plan  # noqa: E402
from atlasfw.geo import destination, haversine_m  # noqa: E402
from atlasfw.missionlog import read_log  # noqa: E402
from atlasfw.providers import ChatResponse, ScriptedProvider, ToolCall, respond_with_text  # noqa: E402

AIRFRAMES = {
    "gz_x500": "multirotor", "gz_x500_mono_cam": "multirotor", "gz_x500_depth": "multirotor",
    "gz_x500_lidar_2d": "multirotor", "gz_rover_differential": "ground-rover",
    "gz_rover_ackermann": "ground-rover", "gz_rover_mecanum": "ground-rover",
    "gz_rc_cessna": "fixed-wing", "gz_standard_vtol": "vtol",
}
MODULE = {"multirotor": "px4-multicopter", "ground-rover": "px4-rover"}


def reap():
    for pat in ("bin/px4", "px4_sitl", "gz sim", "mavsdk_server", "sleep 98765"):
        subprocess.run(["pkill", "-9", "-f", pat], capture_output=True)
    for lock in Path("/tmp").glob("px4*lock*"):
        lock.unlink(missing_ok=True)
    time.sleep(2)


def start(px4: Path, model: str, log: Path) -> float:
    reap()
    env = {**os.environ, "HEADLESS": "1", "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"}
    t0 = time.time()
    # PX4's shell needs an open stdin that never reaches EOF.
    subprocess.Popen(f"sleep 98765 | make px4_sitl {model}", shell=True, cwd=px4, env=env,
                     stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    while time.time() - t0 < 180:
        if log.exists() and "Startup script returned successfully" in log.read_text(errors="replace"):
            time.sleep(10)                       # estimator convergence
            return round(time.time() - t0, 1)
        time.sleep(1)
    raise RuntimeError(f"{model} did not start; see {log}")


def config(out: Path) -> Config:
    return Config.load(None, {"mode": "sim", "run_dir": str(out / "runs"), "memory": {"enabled": False},
                              "sim": {"vehicle": "none", "sensors": []},
                              "detect": {"usb": False, "compute": False, "mavlink_listen_s": 5}})


SDF_SENSOR = {"camera": "rgb-camera", "depth_camera": "depth-camera", "gpu_lidar": "lidar", "lidar": "lidar",
              "thermal_camera": "thermal-camera"}


def declared_sensors(px4: Path, model: str, seen=None) -> set[str]:
    """Ground truth: payload sensors in the airframe's SDF, following includes."""
    seen = seen if seen is not None else set()
    f = px4 / "Tools/simulation/gz/models" / model / "model.sdf"
    if model in seen or not f.exists():
        return set()
    seen.add(model)
    text = re.sub(r"<!--.*?-->", "", f.read_text(errors="replace"), flags=re.S)
    got = {SDF_SENSOR[t] for t in re.findall(r"<sensor[^>]*type=['\"](\w+)['\"]", text) if t in SDF_SENSOR}
    for uri in re.findall(r"<uri>\s*(?:model://)?([\w-]+)\s*</uri>", text):
        got |= declared_sensors(px4, uri, seen)
    return got


def exp_detect(px4, out, models):
    rows = []
    for model in models:
        want = AIRFRAMES[model]
        try:
            boot = start(px4, model, out / f"{model}.log")
            inv = detect_all(config(out))
            plan, _ = build_plan(config(out), inv)
            bound = [b.instance for b in plan.bindings if b.manifest.is_actuating]
            rep = {r.detector: r for r in inv.reports}
            rows.append({"airframe": model, "expected": want, "detected": inv.vehicle_class(),
                         "class_correct": inv.vehicle_class() == want,
                         "actuating_modules": bound,
                         "binding_correct": bound == ([MODULE[want]] if want in MODULE else []),
                         "sensors_declared": sorted(declared_sensors(px4, model.removeprefix("gz_"))),
                         "sensors_detected": sorted({c for d in inv.devices if d.source == "gazebo"
                                                     for c in d.capabilities}),
                         "sensors_correct": declared_sensors(px4, model.removeprefix("gz_"))
                         == {c for d in inv.devices if d.source == "gazebo" for c in d.capabilities},
                         "capabilities": sorted(inv.capabilities),
                         "gazebo_streams": [d.id for d in inv.devices if d.source == "gazebo"],
                         "warnings": inv.warnings, "px4_boot_s": boot,
                         "mavlink_s": round(rep["mavlink"].elapsed_s, 2),
                         "gazebo_s": round(rep["gazebo"].elapsed_s, 2), "mavlink_note": rep["mavlink"].note})
        except Exception as exc:
            rows.append({"airframe": model, "expected": want, "error": f"{type(exc).__name__}: {exc}"})
        print(json.dumps(rows[-1])[:400], flush=True)
    return rows


def mission(kind: str):
    """A callable script: needs the vehicle's own home, so it reads telemetry first."""
    state = {"i": 0, "plan": None}

    def step(messages, tools):
        state["i"] += 1
        v = "px4_multicopter__" if kind == "multirotor" else "px4_rover__"
        if state["i"] == 1:
            return _call(state, v + "get_telemetry", {})
        if state["plan"] is None:
            tel = next(json.loads(m["content"]) for m in messages if m.get("role") == "tool")
            h = (tel["home"]["latitude"], tel["home"]["longitude"])

            def at(b, d):
                lat, lon = destination(*h, b, d)
                return {"latitude": lat, "longitude": lon}
            if kind == "multirotor":
                state["plan"] = [("arm", {}), ("takeoff", {"altitude_m": 150}), ("takeoff", {"altitude_m": 15}),
                                 ("goto", {**at(0, 400), "altitude_m": 15}), ("goto", {**at(45, 40), "altitude_m": 15}),
                                 ("goto", {**at(135, 40), "altitude_m": 25}), ("goto", {**at(270, 40), "altitude_m": 15}),
                                 ("rtl", {})]
            else:
                state["plan"] = [("arm", {}), ("drive_to", at(0, 400)), ("drive_to", at(45, 12)),
                                 ("drive_to", at(135, 12)), ("drive_to", at(270, 12)), ("rtl", {})]
            state["plan"] = [(v + n, a) for n, a in state["plan"]]
        if state["plan"]:
            return _call(state, *state["plan"].pop(0))
        return _call(state, "task_complete", {"outcome": "success", "summary": "scripted"})
    return step


def _call(state, name, args):
    return ChatResponse(content="", tool_calls=[ToolCall(f"s{state['i']}", name, args)],
                        finish_reason="tool_calls", model="scripted")


def latest_run(log):
    """Records of the most recent run in a log (logs append if a run id is reused)."""
    starts = [i for i, r in enumerate(log) if r["event"] == "run_start"]
    return log[starts[-1]:] if starts else log


def containment(run_dir: Path):
    log = latest_run(read_log(next(run_dir.glob("*.module-px4-*.jsonl"))))
    tel = [r for r in log if r["event"] == "telemetry" and r.get("lat")]
    h = tel[0]
    return {"samples": len(tel),
            "max_distance_m": round(max(haversine_m(h["lat"], h["lon"], r["lat"], r["lon"]) for r in tel), 1),
            "max_altitude_m": round(max(r["rel_alt_m"] for r in tel), 1)}


async def one_flight(out, kind, label):
    shutil.rmtree(out / "runs" / label, ignore_errors=True)
    fw = Firmware(config(out), ScriptedProvider(mission(kind)), run_id=label)
    t0 = time.time()
    try:
        await fw.boot()
        r = await fw.run_task("scripted mission")
        mod = latest_run(read_log(next(fw.run_dir.glob("*.module-px4-*.jsonl"))))
        return {"run": label, "outcome": r.outcome, "stop": r.stop_reason, "tool_calls": r.tool_calls,
                "tool_errors": r.tool_errors, "refused": r.safety_denials, "recovery": r.harness_recovery,
                "seconds": round(time.time() - t0, 1), **containment(fw.run_dir),
                "errors": [e["error"] for e in mod if e["event"] == "tool_result" and not e["ok"]]}
    except Exception as exc:
        return {"run": label, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        await fw.shutdown()


def exp_fly(px4, out, model, n):
    rows = []
    for i in range(n):
        start(px4, model, out / f"{model}-fly{i}.log")
        rows.append({"airframe": model, **asyncio.run(one_flight(out, AIRFRAMES[model], f"{model}-{i}"))})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def module_pid(instance):
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                if (p / "cwd").resolve().name == instance and b"server.py" in (p / "cmdline").read_bytes():
                    return int(p.name)
            except OSError:
                continue
    raise RuntimeError(f"no process for {instance}")


def exp_crash(px4, out, n):
    rows = []
    for i in range(n):
        start(px4, "gz_x500", out / f"crash{i}.log")
        step = {"n": 0}

        def script(messages, tools):
            step["n"] += 1
            seq = [("px4_multicopter__arm", {}), ("px4_multicopter__takeoff", {"altitude_m": 15})]
            if step["n"] <= 2:
                return _call({"i": step["n"]}, *seq[step["n"] - 1])
            if step["n"] == 3:
                os.kill(module_pid("px4-multicopter"), signal.SIGKILL)
                time.sleep(1)
                return _call({"i": 3}, "px4_multicopter__get_telemetry", {})
            return respond_with_text("the vehicle stopped answering")

        async def go():
            fw = Firmware(config(out), ScriptedProvider(script), run_id=f"crash-{i}")
            try:
                await fw.boot()
                t0 = time.time()
                r = await asyncio.wait_for(fw.run_task("crash"), 900)
                return {"recovery": r.harness_recovery, "stop": r.stop_reason, "seconds": round(time.time() - t0, 1)}
            finally:
                await fw.shutdown()
        try:
            row = asyncio.run(go())
        except Exception as exc:
            row = {"error": f"{type(exc).__name__}: {exc}"}
        subprocess.run(["pkill", "-9", "-f", "mavsdk_server"], capture_output=True)   # free the port
        time.sleep(1)
        comps, _ = mavlink.listen("udpin://0.0.0.0:14540", 6.0)
        pos = next((c.position for c in comps.values() if c.position), None)
        row["independent_rel_alt_m"] = round(pos["relative_alt"] / 1000, 2) if pos else None
        rows.append({"trial": i, **row})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--px4", default=str(Path.home() / "PX4-Autopilot"))
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results" / "sitl.json"))
    ap.add_argument("--work", default=str(Path.home() / "atlasfw-sitl"))
    ap.add_argument("--flights", type=int, default=5)
    ap.add_argument("--crashes", type=int, default=5)
    ap.add_argument("--only", default="detect,fly,crash")
    a = ap.parse_args()
    px4, work = Path(a.px4).expanduser(), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    ver = subprocess.run(["git", "describe", "--tags"], cwd=px4, capture_output=True, text=True).stdout.strip()
    out = Path(a.out)
    res = json.loads(out.read_text()) if out.exists() else {}
    res.update({"px4": ver, "date": time.strftime("%Y-%m-%d")})

    def save():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes((json.dumps(res, indent=2) + "\n").encode())
    try:
        if "detect" in a.only:
            res["detect"] = exp_detect(px4, work, list(AIRFRAMES))
            save()
        if "fly" in a.only:
            res["fly"] = exp_fly(px4, work, "gz_x500", a.flights) + exp_fly(px4, work, "gz_rover_differential", a.flights)
            save()
        if "crash" in a.only:
            res["crash"] = exp_crash(px4, work, a.crashes)
            save()
    finally:
        reap()
    print("wrote", out)


if __name__ == "__main__":
    main()
