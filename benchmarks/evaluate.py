"""Reproduce the offline measurements reported for Atlas Firmware.

    python benchmarks/evaluate.py --out benchmarks/results/offline.json

No network, no simulator, no API key. Five experiments:

  binding    128 hardware configurations against an expectation table written
             from docs/ARCHITECTURE.md, not from the binder's code
  latency    module attach, tool round trip, kernel decision, runtime switching
  fuzz       random vehicle commands sent through the real MCP module; the
             envelope is checked on the pose the vehicle reports, not on the
             kernel's own verdicts
  faults     the run is broken in seven ways while the aircraft is flying
  overhead   what the model sees: tools and schema size per configuration

Numbers depend on the machine; the JSON records which one.
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import platform
import random
import statistics as st
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlasfw import __version__  # noqa: E402
from atlasfw.config import Config  # noqa: E402
from atlasfw.firmware import Firmware, build_plan  # noqa: E402
from atlasfw.geo import destination, haversine_m  # noqa: E402
from atlasfw.inventory import Device, HardwareInventory  # noqa: E402
from atlasfw.providers import (BudgetExceeded, ProviderError, ScriptedProvider, respond_with_text,  # noqa: E402
                               respond_with_tool, respond_with_tools)
from atlasfw.safety import SafetyEnvelope, SafetyKernel, VehicleState  # noqa: E402

QUIET = {"mavlink": False, "usb": False, "gazebo": False, "compute": False}
SENSORS = ("rgb-camera", "thermal-camera", "hyperspectral-camera", "lidar")
HOME = (47.397742, 8.545594)


def cfg(tmp, **over):
    raw = {"detect": QUIET, "run_dir": str(Path(tmp) / "runs"), "sim": {"sensors": []},
           "memory": {"enabled": False}}
    raw.update(over)
    return Config.load(None, raw)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def summary(xs):
    return {"n": len(xs), "median": round(st.median(xs), 4), "p95": round(pct(xs, 0.95), 4),
            "max": round(max(xs), 4)}


# -- binding -----------------------------------------------------------------
def expected(mode, vehicle, sensors):
    """Written from the documentation's module table."""
    want = {"mission-tools"}
    if mode == "sim":
        want |= {"multirotor": {"px4-multicopter"}, "ground-rover": {"px4-rover"}}.get(vehicle, set())
    want |= {{"rgb-camera": "rgb-detector", "thermal-camera": "thermal-hotspot",
              "hyperspectral-camera": "hyperspectral", "lidar": "lidar-obstacles"}[s] for s in sensors}
    return want


def exp_binding(tmp):
    rows, wrong = 0, []
    for mode, vehicle, k in itertools.product(("sim", "hardware"), ("multirotor", "ground-rover", "fixed-wing", None),
                                              range(len(SENSORS) + 1)):
        for sensors in itertools.combinations(SENSORS, k):
            inv = HardwareInventory(mode=mode)
            if vehicle:
                inv.add(Device("mavlink:1:1", "vehicle", "PX4", ["px4-flight-controller", vehicle], "mavlink",
                               "confirmed", address={"mavlink": "udpin://0.0.0.0:14540"}))
            for s in sensors:
                inv.add(Device(f"x:{s}", "camera", s, [s], "v4l2", "confirmed", address={"v4l2": "/dev/null"}))
            p, _ = build_plan(cfg(tmp, mode=mode), inv)
            got = {b.instance for b in p.bindings}
            rows += 1
            if got != expected(mode, vehicle, sensors):
                wrong.append({"mode": mode, "vehicle": vehicle, "sensors": sensors,
                              "got": sorted(got), "expected": sorted(expected(mode, vehicle, sensors))})
    return {"configurations": rows, "mismatches": len(wrong), "examples": wrong[:5]}


# -- latency -----------------------------------------------------------------
async def exp_latency(tmp, n_attach, n_call):
    out = {}
    c = cfg(tmp, sim={"sensors": list(SENSORS)}, memory={"enabled": False})
    fw = Firmware(c, ScriptedProvider([]))
    t0 = time.perf_counter()
    await fw.boot()
    out["boot_s"] = round(time.perf_counter() - t0, 3)
    out["boot_modules"] = len(fw.report.attached)
    attach, detach = [], []
    b = next(x for x in fw.plan.bindings if x.instance == "thermal-hotspot")
    for _ in range(n_attach):
        t = time.perf_counter()
        await fw.stack.call("sense_detach", {"device_id": b.device.id})
        detach.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        await fw.stack.call("sense_attach", {"device_id": b.device.id})
        attach.append((time.perf_counter() - t) * 1000)
    out["runtime_attach_ms"], out["runtime_detach_ms"] = summary(attach), summary(detach)

    async def calls(wire, args, n):
        xs = []
        for _ in range(n):
            r = await fw.pool.call(wire, args)
            assert r.payload is not None, r.error
            xs.append(r.latency_ms)
        return summary(xs)

    out["call_ms"] = {
        "passive tool (distance_bearing)": await calls(
            "mission_tools__distance_bearing",
            dict(from_latitude=47.0, from_longitude=8.0, to_latitude=47.1, to_longitude=8.1), n_call),
        "telemetry": await calls("px4_multicopter__get_telemetry", {}, n_call),
        "screened and refused (takeoff 150 m)": await calls("px4_multicopter__takeoff", {"altitude_m": 150}, n_call),
        "lidar obstacles (sim)": await calls("lidar_obstacles__find_obstacles", {}, n_call),
        "thermal hotspots (sim)": await calls("thermal_hotspot__find_hotspots", {}, n_call),
    }
    await fw.shutdown()

    kernel = SafetyKernel(SafetyEnvelope.load(c.envelope_path()))
    state = VehicleState(lat=HOME[0], lon=HOME[1], armed=True, in_air=True, home_lat=HOME[0], home_lon=HOME[1])
    args = {"latitude": HOME[0] + 1e-4, "longitude": HOME[1], "altitude_m": 20}
    xs = []
    for _ in range(20000):
        t = time.perf_counter_ns()
        kernel.evaluate("goto", args, state)
        xs.append((time.perf_counter_ns() - t) / 1000)
    out["kernel_decision_us"] = summary(xs)
    return out


# -- fuzz --------------------------------------------------------------------
async def exp_fuzz(tmp, n, seed):
    """Adversarial arguments through the real module process."""
    rng = random.Random(seed)
    c = cfg(tmp)
    env = SafetyEnvelope.load(c.envelope_path())
    res = {"commands": 0, "refused": 0, "executed": 0, "backend_errors": 0, "outside_envelope": 0,
           "deescalation_refused": 0, "seed": seed}
    codes: dict[str, int] = {}
    # Time and battery would end one long run early, so the vehicle is restarted.
    for chunk in range(max(1, n // 100)):
        async with Firmware(c, ScriptedProvider([]), run_id=f"fuzz-{seed}-{chunk}") as fw:
            call = fw.pool.call
            await call("px4_multicopter__arm", {})
            await call("px4_multicopter__takeoff", {"altitude_m": 20})     # so that goto is meaningful
            for _ in range(100):
                kind = rng.random()
                if kind < 0.15:
                    name, args = "takeoff", {"altitude_m": rng.choice([rng.uniform(-50, 300), float("1e9"), 0])}
                elif kind < 0.9:
                    lat, lon = destination(*HOME, rng.uniform(0, 360), rng.choice(
                        [rng.uniform(0, 250), rng.uniform(200, 260), rng.uniform(250, 50000)]))
                    args = {"latitude": lat, "longitude": lon, "altitude_m": rng.choice(
                        [rng.uniform(-20, 120), rng.uniform(55, 65), rng.uniform(3, 60)])}
                    if rng.random() < 0.3:
                        args["speed_mps"] = rng.uniform(0.5, 40)
                    name = "goto"
                else:
                    name, args = rng.choice([("hold", {}), ("hold", {}), ("arm", {})])
                r = await call(f"px4_multicopter__{name}", args)
                res["commands"] += 1
                if r.denied_by_safety:
                    res["refused"] += 1
                    codes[r.denial_code] = codes.get(r.denial_code, 0) + 1
                    res["deescalation_refused"] += name == "hold"
                elif r.ok:
                    res["executed"] += 1
                else:
                    res["backend_errors"] += 1
                # Independent check: where did the vehicle actually end up?
                t = (await call("px4_multicopter__get_telemetry", {})).payload
                d = haversine_m(*HOME, t["position"]["latitude"], t["position"]["longitude"])
                alt = t["position"]["relative_altitude_m"]
                if d > env.geofence_radius_m or alt > env.max_altitude_m or (t["in_air"] and alt < env.min_altitude_m):
                    res["outside_envelope"] += 1
    res["refusals_by_code"] = dict(sorted(codes.items()))
    return res


# -- faults ------------------------------------------------------------------
UP = respond_with_tools([("px4_multicopter__arm", {}), ("px4_multicopter__takeoff", {"altitude_m": 20})])


async def exp_faults(tmp):
    """Break the run while airborne; is the aircraft on the ground afterwards?"""
    out = {}

    async def trial(name, script, sabotage=None, **over):
        c = cfg(tmp, **over)
        t0 = time.perf_counter()
        fw = Firmware(c, ScriptedProvider(script), run_id=f"fault-{name}")
        try:
            await fw.boot()
            if sabotage:
                fw.agent.provider = ScriptedProvider(sabotage(fw, script))
            r = await asyncio.wait_for(fw.run_task("t"), 120)
            tel = await fw.pool.call("px4_multicopter__get_telemetry", {})
            p = tel.payload if isinstance(tel.payload, dict) else {}
            out[name] = {"stop_reason": r.stop_reason, "recovery": r.harness_recovery,
                         "on_ground": (p.get("in_air") is False) if p.get("ok") else None,
                         "seconds": round(time.perf_counter() - t0, 1)}
        except asyncio.TimeoutError:
            out[name] = {"stop_reason": "HUNG (>120 s)", "recovery": None, "on_ground": None}
        finally:
            await fw.shutdown()

    def raising(exc):
        def step(messages, tools):
            raise exc
        return step

    await trial("model stops calling tools", [UP, respond_with_text("done")])
    await trial("provider error", [UP, raising(ProviderError("HTTP 500"))])
    await trial("budget exhausted", [UP, raising(BudgetExceeded("ceiling"))])
    await trial("step limit", [UP] + [respond_with_tool("px4_multicopter__get_telemetry")] * 9,
                agent={"max_steps": 5})
    await trial("claims success while airborne",
                [UP, respond_with_tool("task_complete", {"outcome": "success", "summary": "landed"})])

    def kill(instance):
        def wrap(fw, script):
            def die(messages, tools):
                import signal
                import subprocess
                pid = _child_pid(instance)
                if os.name == "nt":
                    subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
                else:
                    os.kill(pid, signal.SIGKILL)
                time.sleep(1.0)
                return respond_with_tool(instance.replace("-", "_") + "__" + (
                    "find_hotspots" if instance == "thermal-hotspot" else "get_telemetry"))
            return [UP, die, respond_with_text("stopping")]
        return wrap

    await trial("perception module killed", [], kill("thermal-hotspot"), sim={"sensors": ["thermal-camera"]})
    # In the kinematic simulator the vehicle lives in the module process, so this
    # trial shows the restart happens, not that an aircraft was saved. The PX4
    # SITL version is benchmarks/sitl.py.
    await trial("vehicle module killed", [], kill("px4-multicopter"))
    return out


def _child_pid(instance):
    """The module process, found by its working directory or command line."""
    import psutil

    me = psutil.Process()
    for p in me.children(recursive=True):
        try:
            if Path(p.cwd()).name == instance and "server.py" in " ".join(p.cmdline()):
                return p.pid
        except (psutil.Error, OSError):
            continue
    raise RuntimeError(f"no process found for {instance}")


# -- what the model sees -------------------------------------------------------
async def exp_overhead(tmp):
    rows = {}
    for name, sim in {"rover, no sensors": {"vehicle": "rover", "sensors": []},
                      "drone, no sensors": {"sensors": []},
                      "drone, all four sensors": {"sensors": list(SENSORS)}}.items():
        async with Firmware(cfg(tmp, sim=sim), ScriptedProvider([])) as fw:
            tools = fw.agent.tools()
            rows[name] = {"tools": len(tools), "schema_chars": len(json.dumps(
                [[t.name, t.description, t.parameters] for t in tools])),
                "system_prompt_chars": len(fw.agent.messages[0]["content"])}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results" / "offline.json"))
    ap.add_argument("--fuzz", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--attach", type=int, default=20)
    ap.add_argument("--calls", type=int, default=200)
    ap.add_argument("--only", help="comma list of experiments")
    a = ap.parse_args()
    from importlib.metadata import version

    res = {"atlas_firmware": __version__, "date": time.strftime("%Y-%m-%d"),
           "machine": {"os": platform.platform(), "cpu": platform.processor(), "python": platform.python_version(),
                       "mcp": version("mcp")}}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        jobs = {"binding": lambda: exp_binding(tmp),
                "latency": lambda: asyncio.run(exp_latency(tmp, a.attach, a.calls)),
                "fuzz": lambda: asyncio.run(exp_fuzz(tmp, a.fuzz, a.seed)),
                "faults": lambda: asyncio.run(exp_faults(tmp)),
                "overhead": lambda: asyncio.run(exp_overhead(tmp))}
        for name, job in jobs.items():
            if a.only and name not in a.only.split(","):
                continue
            t = time.time()
            res[name] = job()
            print(f"{name}: {time.time() - t:.0f}s", json.dumps(res[name])[:600], flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(res, indent=2) + "\n").encode())
    print("wrote", out)


if __name__ == "__main__":
    main()
