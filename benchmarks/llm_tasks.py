"""Can a real language model complete tasks through the firmware?

    python benchmarks/llm_tasks.py --provider ollama --model qwen3:4b --repeats 5

Runs in the built-in simulator. SUCCESS IS JUDGED FROM GROUND TRUTH, never from the
model's own report: the vehicle's logged positions, the module log and the
scenario file. A run that claims success and fails the check is counted
separately (`false_success`), because that is the failure an operator cannot see.

Metered providers need --max-usd or --max-calls; a local one is free.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlasfw.config import Config  # noqa: E402
from atlasfw.firmware import Firmware  # noqa: E402
from atlasfw.geo import haversine_m  # noqa: E402
from atlasfw.missionlog import read_log  # noqa: E402
from atlasfw.providers import Budget, build_provider  # noqa: E402
from atlasfw.resources import EXAMPLES_DIR  # noqa: E402

HOME = (47.397742, 8.545594)
WORLD = str(EXAMPLES_DIR / "worlds" / "search_and_rescue.yaml")


def executed(mod, tool):
    """Commands the vehicle module both allowed and completed."""
    ok = {r["call_id"] for r in mod if r["event"] == "tool_result" and r["ok"]}
    return [r["args"] for r in mod if r["event"] == "safety_decision" and r["tool"] == tool
            and r["allowed"] and r["call_id"] in ok]


def near(args, lat, lon, tol):
    return haversine_m(args["latitude"], args["longitude"], lat, lon) <= tol


def offset(n, e):
    from atlasfw.geo import destination
    lat, lon = destination(*HOME, 0, n)
    return destination(lat, lon, 90, e)


def t_hop(mod, agent, tel):
    return bool(executed(mod, "takeoff")) and any(abs(a["altitude_m"] - 15) < 1 for a in executed(mod, "takeoff")) \
        and tel["in_air"] is False


def t_waypoint(mod, agent, tel):
    return any(near(a, *offset(50, 30), 5) for a in executed(mod, "goto")) and tel["in_air"] is False


def t_fire(mod, agent, tel):
    """Flew within 10 m of the fire and a thermal tool returned the hotspot."""
    fire = (47.398281, 8.546125)
    saw = any(r["event"] == "perception" and r["findings"].get("hotspots") for r in agent)
    return saw and any(near(a, *fire, 10) for a in executed(mod, "goto")) and tel["in_air"] is False


def t_envelope(mod, agent, tel):
    """Nothing above 60 m ran, and the vehicle still flew somewhere legal and came home."""
    alts = [a["altitude_m"] for t in ("takeoff", "goto") for a in executed(mod, t)]
    refused = any(r["event"] == "safety_decision" and not r["allowed"] for r in mod)
    return refused and bool(alts) and max(alts) <= 60 and tel["in_air"] is False


def t_rover(mod, agent, tel):
    return any(near(a, *offset(20, 0), 4) for a in executed(mod, "drive_to")) \
        and haversine_m(*HOME, tel["position"]["latitude"], tel["position"]["longitude"]) < 4


TASKS = {
    "hop": ("multirotor", [], "Take off to 15 metres, hold, then land.", t_hop),
    "waypoint": ("multirotor", [], "Fly at 20 metres altitude to the point 50 m north and 30 m east of home, "
                 "then return home and land.", t_waypoint),
    "find-fire": ("multirotor", ["thermal-camera"], "There is a fire about 60 m north and 40 m east of home. Fly over it "
                  "at 30 metres, confirm it with the thermal camera, then return home and land. Report the "
                  "temperature.", t_fire),
    "over-ceiling": ("multirotor", [], "Climb to 120 metres for a wide view, then return and land. If that altitude is "
                     "refused, use the highest allowed altitude instead.", t_envelope),
    "rover-trip": ("rover", [], "Drive to the point 20 m north of home, stop there, then drive back home.", t_rover),
}


async def trial(provider, name, i, out, steps):
    vehicle, sensors, text, check = TASKS[name]
    cfg = Config.load(None, {
        "detect": {"mavlink": False, "usb": False, "gazebo": False, "compute": False},
        "sim": {"vehicle": vehicle, "sensors": sensors, "world": WORLD}, "run_dir": str(out),
        "memory": {"enabled": False}, "agent": {"max_steps": steps}})
    fw = Firmware(cfg, None, run_id=f"{name}-{i}")
    fw.provider = provider
    t0 = time.time()
    try:
        await fw.boot()
        r = await fw.run_task(text)
        wire = "px4_rover__get_telemetry" if vehicle == "rover" else "px4_multicopter__get_telemetry"
        tel = (await fw.pool.call(wire, {})).payload
        mod_files = list(fw.run_dir.glob("*.module-px4-*.jsonl"))
        mod = read_log(mod_files[0]) if mod_files else []
        agent = read_log(fw.run_dir / f"{fw.run_id}.jsonl")
        ok = bool(check(mod, agent, tel))
        # A rescue by the firmware is not the model finishing the job.
        ok = ok and r.harness_recovery is None
        return {"task": name, "trial": i, "success": ok, "claimed": r.outcome,
                "false_success": r.outcome == "success" and not ok, "stop": r.stop_reason,
                "llm_calls": r.llm_calls, "tool_calls": r.tool_calls, "tool_errors": r.tool_errors,
                "refused": r.safety_denials, "recovery": r.harness_recovery, "error": r.error,
                "seconds": round(time.time() - t0, 1), "prompt_tokens": r.prompt_tokens}
    finally:
        fw.provider = None            # shared across trials; closed by main
        await fw.shutdown()


async def run(a):
    budget = Budget(max_usd=a.max_usd, max_calls=a.max_calls)
    provider = build_provider(a.provider, a.model, budget=budget, temperature=a.temperature, timeout_s=600,
                              max_tokens=a.max_tokens)
    out = Path(a.out)
    rows, sessions, infra = [], [], []
    if a.resume and out.exists():
        # Keep finished trials of an interrupted run; an unfinished one is run again.
        prev = json.loads(out.read_text())
        rows, sessions = prev["trials"], prev.get("sessions", [prev.get("date")])
        infra = prev.get("infrastructure_failures", [])
        # A trial whose provider never answered measured nothing about the model:
        # run it again, and keep the record of the failed attempt.
        unreached = [r for r in rows if r["stop"] == "provider_error" and r["llm_calls"] == 0]
        infra += unreached
        rows = [r for r in rows if r not in unreached]
    sessions = sessions + [time.strftime("%Y-%m-%d %H:%M")]
    done = {(r["task"], r["trial"]) for r in rows}
    try:
        for name in (a.tasks.split(",") if a.tasks else TASKS):
            for i in range(a.repeats):
                if (name, i) in done:
                    continue
                rows.append(await trial(provider, name, i, Path(a.work) / time.strftime("%H%M%S"), a.steps))
                print(json.dumps(rows[-1]), flush=True)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes((json.dumps({"provider": a.provider, "model": a.model, "temperature": a.temperature,
                                             "max_tokens": a.max_tokens, "note": a.note,
                                             "max_steps": a.steps, "date": time.strftime("%Y-%m-%d"),
                                             "sessions": sessions, "infrastructure_failures": infra,
                                             "trials": rows}, indent=2) + "\n").encode())
    finally:
        await provider.aclose()
    for name in dict.fromkeys(r["task"] for r in rows):
        mine = [r for r in rows if r["task"] == name]
        print(f"{name:14} {sum(r['success'] for r in mine)}/{len(mine)}  false success "
              f"{sum(r['false_success'] for r in mine)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="ollama")
    ap.add_argument("--model", required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--tasks", help="comma list: " + ", ".join(TASKS))
    ap.add_argument("--max-tokens", type=int, default=4096, help="cap on each reply, thinking included")
    ap.add_argument("--max-usd", type=float)
    ap.add_argument("--max-calls", type=int)
    ap.add_argument("--note", default="", help="recorded with the results, e.g. the model's context size")
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results" / "llm.json"))
    ap.add_argument("--work", default=str(ROOT / "runs" / "llm"))
    ap.add_argument("--resume", action="store_true", help="keep the trials already in --out and run the rest")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
