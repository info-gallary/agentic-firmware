"""`atlasfw` command line.

    atlasfw init                       write an annotated atlasfw.yaml
    atlasfw detect                     what hardware is attached, and how we know
    atlasfw plan                       which modules would bind to it, and why not the rest
    atlasfw stack                      the five layers here, and the models that fit the sensors
    atlasfw modules                    every module found on the module paths
    atlasfw providers                  supported LLM providers and which keys are set
    atlasfw models --provider P        list a provider's models
    atlasfw run "TASK" --provider P    boot and accomplish one task
    atlasfw chat --provider P          boot and take tasks interactively
    atlasfw demo                       offline end-to-end run, no API key needed
    atlasfw demo --real-camera         a real camera gates a simulated flight
    atlasfw preflight --real-vehicle   read a real PX4 vehicle's failsafe settings (no arming)
    atlasfw run "TASK" --real-vehicle  command a REAL vehicle (see SAFETY.md)
    atlasfw new-module NAME            scaffold a module for your own model
    atlasfw attach model FILE          attach a model file (YOLO .onnx/.pt needs no code)
    atlasfw attach mcp NAME --url U    attach any MCP server (or --command "...")
    atlasfw attach import FILE         attach every server in a Claude/Cursor/VS Code MCP config
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .config import EXAMPLE_CONFIG, Config
from .resources import EXAMPLES_DIR


# -- helpers -----------------------------------------------------------------
def _cfg(args) -> Config:
    path = args.config or (os.environ.get("ATLASFW_CONFIG") or None)
    if path is None and Path("atlasfw.yaml").exists():
        path = "atlasfw.yaml"
    over: dict[str, Any] = {}
    if getattr(args, "mode", None):
        over["mode"] = args.mode
    sim: dict[str, Any] = {}
    if getattr(args, "sim_vehicle", None):
        sim["vehicle"] = args.sim_vehicle
    if getattr(args, "world", None):
        sim["world"] = str(Path(args.world).resolve())
    if getattr(args, "sensors", None):
        sim["sensors"] = [s.strip() for s in args.sensors.split(",") if s.strip()]
    if sim:
        over["sim"] = sim
    if getattr(args, "no_mavlink", False):
        over["detect"] = {"mavlink": False}
    if getattr(args, "envelope", None):
        over["safety"] = {"envelope": str(Path(args.envelope).resolve())}
    return Config.load(path, over)


def _out(data: Any, as_json: bool, render) -> None:
    if as_json:
        print(json.dumps(data, indent=2, default=str))
    else:
        render(data)


def _provider(args, cfg: Config):
    from .providers import Budget, build_provider

    name = args.provider or cfg.agent.get("provider") or os.environ.get("ATLASFW_PROVIDER")
    if not name:
        raise SystemExit("no provider: pass --provider (see `atlasfw providers`), or use `atlasfw demo`")
    b = cfg.budget
    max_usd = args.max_usd if args.max_usd is not None else b.get("max_usd")
    max_calls = args.max_calls if args.max_calls is not None else b.get("max_calls")
    prices = {k: tuple(v) for k, v in (b.get("prices") or {}).items()} or None
    budget = Budget(max_usd=max_usd, max_calls=max_calls, prices=prices)
    extra = {"timeout_s": float(cfg.agent["timeout_s"])} if cfg.agent.get("timeout_s") else {}
    return build_provider(name, args.model or cfg.agent.get("model"), budget=budget, **extra,
                          temperature=cfg.agent.get("temperature"),
                          thinking=cfg.agent.get("thinking", "auto"), effort=cfg.agent.get("effort"))


# -- renderers ---------------------------------------------------------------
def _render_inventory(inv: dict) -> None:
    print(f"mode: {inv['mode']}    vehicle class: {inv.get('vehicle_class') or '-'}")
    print("\nDETECTORS")
    for r in inv["detectors"]:
        status = "ran" if r["ran"] else "skipped"
        print(f"  {r['detector']:<9} {status:<8} {r['found']:>2} found  {r['note']}")
    print("\nDEVICES")
    if not inv["devices"]:
        print("  (none)")
    for d in inv["devices"]:
        sim = " [simulated]" if d.get("simulated") else ""
        print(f"  {d['id']}\n      {d['label']}{sim}")
        print(f"      capabilities: {', '.join(d['capabilities']) or '-'}    confidence: {d['confidence']}")
        for e in d["evidence"][:3]:
            print(f"      - {e}")
    print("\nCAPABILITIES: " + (", ".join(inv["capabilities"]) or "-"))
    for w in inv.get("warnings", []):
        print(f"\n  WARNING: {w}")


def _render_plan(p: dict) -> None:
    print("ATTACH")
    if not p["attach"]:
        print("  (nothing)")
    for b in p["attach"]:
        dev = f" -> {b['device']} ({b['device_label']})" if b["device"] else ""
        print(f"  {b['instance']:<22} {b['kind']:<10} {b['safety_class']:<9}{dev}")
    print("\nSKIPPED")
    if not p["skipped"]:
        print("  (none)")
    for s in p["skipped"]:
        print(f"  {s['module']:<22} {s['reason']}")
    for e in p.get("manifest_errors", []):
        print(f"\n  MANIFEST ERROR: {e}")


def _render_result(r: dict) -> None:
    print(f"\noutcome: {r['outcome']}   stop: {r['stop_reason']}   steps: {r['steps']}   "
          f"tool calls: {r['tool_calls']}   refused by kernel: {r['safety_denials']}   "
          f"errors: {r['tool_errors']}")
    if r.get("summary"):
        print(f"\n{r['summary']}")
    if r.get("harness_recovery"):
        print(f"\nfirmware recovery: {r['harness_recovery']}")
    if r.get("error"):
        print(f"\nerror: {r['error']}")


# -- commands ----------------------------------------------------------------
def cmd_init(args) -> int:
    dest = Path(args.path)
    if dest.exists() and not args.force:
        print(f"{dest} exists; pass --force to overwrite", file=sys.stderr)
        return 1
    dest.write_bytes(EXAMPLE_CONFIG.encode("utf-8"))
    print(f"wrote {dest}")
    return 0


def cmd_detect(args) -> int:
    from .detect import detect_all

    inv = detect_all(_cfg(args))
    _out(inv.to_dict(), args.json, _render_inventory)
    return 0


def cmd_plan(args) -> int:
    from .detect import detect_all
    from .firmware import build_plan

    cfg = _cfg(args)
    real = bool(getattr(args, "real_vehicle", False))
    if real:
        from .realvehicle import RealVehicleError, authorize

        try:
            authorize(cfg)
        except RealVehicleError as exc:
            raise SystemExit(str(exc)) from exc
    inv = detect_all(cfg)
    p, _ = build_plan(cfg, inv, real_vehicle=real)
    if args.json:
        print(json.dumps({"inventory": inv.to_dict(), "plan": p.to_dict()}, indent=2, default=str))
    else:
        _render_inventory(inv.to_dict())
        print()
        _render_plan(p.to_dict())
    return 0


def cmd_stack(args) -> int:
    """The five layers, filled in with what is actually here."""
    from .detect import detect_all
    from .firmware import build_plan
    from .registry import for_capabilities

    cfg = _cfg(args)
    inv = detect_all(cfg)
    p, _ = build_plan(cfg, inv)
    sensing = [d.label for d in inv.devices if d.kind not in ("compute",)]
    layers = [
        ("05 VERIFY", "safety kernel: " + cfg.envelope_path().name + "; human approval: "
         + (", ".join(cfg.raw["approval"]["require"]) or "per module manifest")),
        ("04 REASON", f"agent: {cfg.agent.get('provider') or 'no provider set'}; memory: "
         + (str(cfg.memory_path()) if cfg.memory_path() else "off")),
        ("03 PERCEIVE", ", ".join(b.instance for b in p.bindings if not b.manifest.is_actuating) or "-"),
        ("02 COMPUTE", ", ".join(d.label for d in inv.devices if d.kind == "compute") or "CPU only"),
        ("01 SENSE/ACT", ", ".join(sensing) or "-"),
    ]
    models = [c.to_dict() for c in for_capabilities(inv.capabilities)]
    if args.json:
        print(json.dumps({"layers": dict(layers), "registry": models}, indent=2))
        return 0
    for name, what in layers:
        print(f"{name:<13} {what}")
    print("\nMODEL REGISTRY (matched to the sensors above)")
    for c in models:
        print(f"  {c['sensor']:<21} {c['name']:<18} {c['status']:<9} {c['task']}")
    return 0


def cmd_modules(args) -> int:
    from .manifest import discover_manifests

    cfg = _cfg(args)
    found, errors = discover_manifests(*cfg.module_paths())
    rows = [m.to_dict() for m in found]
    if args.json:
        print(json.dumps({"modules": rows, "errors": errors}, indent=2))
        return 0
    for m in rows:
        need = ", ".join(m["hardware_required"]) + (
            f" + any of [{', '.join(m['hardware_any_of'])}]" if m["hardware_any_of"] else "")
        print(f"{m['name']:<20} {m['kind']:<10} {m['version']:<8} needs: {need or '-'}")
        print(f"{'':<20} tools: {', '.join(m['tools'])}")
    for e in errors:
        print(f"ERROR: {e}")
    return 0


def cmd_providers(args) -> int:
    from .providers import available_providers

    rows = available_providers()
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    print(f"{'provider':<12} {'kind':<10} {'key':<6} {'metered':<8} {'default model':<20} key variable")
    for r in rows:
        key = "set" if r["key_present"] else ("-" if not r["metered"] else "MISSING")
        print(f"{r['name']:<12} {r['kind']:<10} {key:<6} {str(r['metered']).lower():<8} "
              f"{(r['default_model'] or '(choose)'):<20} {r['key_env'] or ''}")
    return 0


def cmd_models(args) -> int:
    from .providers import build_provider

    async def go():
        p = build_provider(args.provider, model=args.model or "list-only")
        try:
            return await p.list_models()
        finally:
            await p.aclose()

    for m in asyncio.run(go()):
        print(m)
    return 0


async def _session(args, cfg: Config, provider, tasks: list[str] | None, interactive: bool) -> int:
    from .approval import terminal_approver
    from .firmware import Firmware

    from .realvehicle import RealVehicleError

    real = bool(getattr(args, "real_vehicle", False))
    if real:
        _real_banner(cfg)
    fw = Firmware(cfg, provider, approver=terminal_approver, real_vehicle=real)
    try:
        try:
            report = await fw.boot()
        except RealVehicleError as exc:
            print(f"\n{exc}")
            return 2
        _render_inventory(fw.inventory.to_dict())
        print()
        _render_plan(fw.plan.to_dict())
        print(f"\nrun: {report.run_dir}")
        for name, err in report.failed.items():
            print(f"  FAILED TO ATTACH {name}: {err}")
        if not report.attached:
            print("\nno modules attached; nothing to do")
            return 2
        if tasks:
            for task in tasks:
                print(f"\n> {task}")
                result = await fw.run_task(task)
                _out(result.to_dict(), args.json, _render_result)
        if interactive:
            print("\nType a task (blank line or 'exit' to finish).")
            while True:
                try:
                    task = (await asyncio.to_thread(input, "\ntask> ")).strip()
                except EOFError:
                    break
                if not task or task.lower() in ("exit", "quit"):
                    break
                result = await fw.run_task(task, recover="on_failure")
                _render_result(result.to_dict())
            if fw.agent is not None:
                # Leaving chat: make sure nothing is left airborne.
                from .agent.loop import TaskResult

                await fw.agent._recover(TaskResult(task="(session end)", stop_reason="session_end"))
        return 0
    finally:
        await fw.shutdown()


def _real_banner(cfg: Config) -> None:
    print("=" * 72)
    print("  REAL VEHICLE CONTROL REQUESTED")
    print(f"  config: {cfg.source or '(none)'}    envelope: {cfg.envelope_path()}")
    print("  The firmware checks PX4's failsafes before every arm, and arm, takeoff and")
    print("  drive_to wait for you to type 'yes'. Keep the remote control in hand: switching")
    print("  to a manual mode makes the firmware stop commanding. Props off for first tests.")
    print("=" * 72)
    if not (sys.stdin and sys.stdin.isatty()):
        print("  No terminal: nobody can approve arming, so every arm will be refused.")


def cmd_preflight(args) -> int:
    """Read-only: connect, read PX4's failsafe parameters and health, print the checklist."""
    from .detect import detect_all
    from .realvehicle import RealVehicleError, authorize
    from .runtime.binder import _px4_confirmed
    from .vehicle.base import BackendError
    from .vehicle.mavsdk_backend import MavsdkBackend

    if not args.real_vehicle:
        raise SystemExit("preflight opens a MAVLink link to a real vehicle; pass --real-vehicle to confirm")
    cfg = _cfg(args)
    try:
        envelope = authorize(cfg)
    except RealVehicleError as exc:
        raise SystemExit(str(exc)) from exc
    inv = detect_all(cfg)
    dev = inv.vehicle()
    if not _px4_confirmed(dev):
        _render_inventory(inv.to_dict())
        raise SystemExit("\nno PX4 flight controller was confirmed over MAVLink on "
                         f"{cfg.vehicle.get('mavlink')}")
    vclass = inv.vehicle_class() or "multirotor"

    async def go():
        backend = MavsdkBackend(endpoint=dev.address.get("mavlink"), vehicle_class=vclass, real_vehicle=True)
        try:
            await backend.connect(timeout_s=30.0, require_position=False)
            return await backend.preflight(envelope)
        finally:
            await backend.close()

    try:
        report = asyncio.run(go())
    except BackendError as exc:
        raise SystemExit(f"could not read the vehicle: {exc}") from exc
    if args.json:
        print(json.dumps({"vehicle": dev.id, "vehicle_class": vclass, **report.to_dict()}, indent=2))
    else:
        print(f"{dev.label} ({dev.id}), {vclass}; envelope {envelope.name}: radius "
              f"{envelope.geofence_radius_m:g} m, ceiling {envelope.max_altitude_m:g} m\n")
        for c in report.checks:
            print(f"  [{'ok' if c.ok else 'FAIL'}] {c.name}: {c.detail}")
        print("\nREADY: the firmware would allow arming (each arm still needs your 'yes')." if report.passed
              else "\nNOT READY: fix the FAIL lines on the vehicle (e.g. in QGroundControl). "
                   "The firmware never changes parameters.")
    return 0 if report.passed else 1


def cmd_run(args) -> int:
    cfg = _cfg(args)
    return asyncio.run(_session(args, cfg, _provider(args, cfg), [args.task], interactive=False))


def cmd_chat(args) -> int:
    cfg = _cfg(args)
    return asyncio.run(_session(args, cfg, _provider(args, cfg), None, interactive=True))


def cmd_demo(args) -> int:
    from .demo import lawnmower, survey_policy
    from .providers import ScriptedProvider
    from .sim.world import SimWorld

    if args.real_camera:
        return _demo_real_camera(args)
    if not args.world:
        args.world = str(EXAMPLES_DIR / "worlds" / "search_and_rescue.yaml")
    has_config = bool(args.config or os.environ.get("ATLASFW_CONFIG") or Path("atlasfw.yaml").exists())
    if not args.sensors and not has_config:
        args.sensors = "rgb-camera,thermal-camera,hyperspectral-camera"
    if args.mode is None:
        args.mode = "sim"
    cfg = _cfg(args)
    if not has_config:
        # The survey is about the simulated scenario; a webcam on the desk is
        # not part of it (`atlasfw demo --real-camera` is the demo for that).
        cfg.raw["detect"]["usb"] = False
    wpath = cfg.world_path()
    world = SimWorld.load(wpath if wpath and wpath.exists() else None)

    def pattern(lat: float, lon: float):
        return lawnmower(lat, lon, args.width, args.height, args.spacing)

    # Centred on the vehicle's reported home; with no vehicle, on the scenario's.
    provider = ScriptedProvider(survey_policy(pattern, args.altitude))
    _ = world
    task = "Survey the area for people, fires and hazards, then return and report. (scripted demo)"
    return asyncio.run(_session(args, cfg, provider, [task], interactive=False))


def _demo_real_camera(args) -> int:
    """A real camera gates a simulated flight (docs/REAL_HARDWARE.md)."""
    from .demo import PAD_WATCH_TASK, pad_watch_policy
    from .providers import ScriptedProvider

    if args.mode not in (None, "sim"):
        raise SystemExit("--real-camera flies the simulated vehicle, so it runs in sim mode")
    args.mode = "sim"
    has_config = bool(args.config or os.environ.get("ATLASFW_CONFIG") or Path("atlasfw.yaml").exists())
    cfg = _cfg(args)
    cfg.raw["sim"]["vehicle"] = "multirotor"
    cfg.raw["sim"]["sensors"] = []            # the only camera is the real one
    cfg.raw["detect"].update({"usb": True, "gazebo": False})
    if not has_config:
        cfg.raw["detect"]["mavlink"] = False  # no flight controller: the kinematic vehicle flies
    env = cfg.raw["modules"].setdefault("env", {}).setdefault("rgb-detector", {})
    if args.model_path:
        env["ATLASFW_MODEL_PATH"] = str(Path(args.model_path).resolve())
    if args.infer_device:
        env["ATLASFW_INFER_DEVICE"] = args.infer_device
    provider = ScriptedProvider(pad_watch_policy(args.watch_for, args.altitude, args.leg,
                                                 args.checks, args.interval))
    task = PAD_WATCH_TASK.format(alt=args.altitude, what=args.watch_for, leg=args.leg)
    return asyncio.run(_session(args, cfg, provider, [task], interactive=False))


def cmd_new_module(args) -> int:
    from .scaffold import new_module

    dest = Path(args.dest) if args.dest else Config.load(args.config or _default_config()).user_module_dir()
    path = new_module(args.name, dest, kind=args.kind,
                      requires=[s for s in (args.requires or "").split(",") if s],
                      binds=args.binds, model_format=args.format)
    print(f"created {path}\nnext: put your model in it, edit load_model()/infer() in server.py, "
          f"then `atlasfw plan` to see it bind")
    return 0


def _default_config() -> str | None:
    if os.environ.get("ATLASFW_CONFIG"):
        return os.environ["ATLASFW_CONFIG"]
    return "atlasfw.yaml" if Path("atlasfw.yaml").exists() else None


def _kv(pairs: list[str] | None) -> dict[str, str]:
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"expected KEY=VALUE, got {p!r}")
        k, v = p.split("=", 1)
        out[k.strip()] = v
    return out


def cmd_attach(args) -> int:
    from . import attach

    cfg = Config.load(args.config or _default_config())
    dest = Path(args.dest) if args.dest else cfg.user_module_dir()
    try:
        if args.what == "model":
            path = attach.attach_model(args.path, dest, name=args.name, task=args.task,
                                       requires=[s for s in (args.requires or "").split(",") if s] or None,
                                       binds=args.binds, license=args.license)
            m = attach.verify(path)
            print(f"attached {m.name} -> {path}")
            if args.task == "detect":
                print(f"  binds every {m.binds}; replaces the built-in colour detector there.")
                print("  next: `atlasfw plan` to see it bind, then give the agent a task.")
            else:
                print(f"  next: open {path / 'server.py'} and fill in infer() (load_model() is done for "
                      f"{m.model.get('format') if isinstance(m.model, dict) else 'your'} models).")
        elif args.what == "mcp":
            tools = [t for t in (args.tools or "").split(",") if t] or None
            path = attach.attach_mcp(args.name, dest, command=args.command, url=args.url,
                                     env=_kv(args.env), headers=_kv(args.header),
                                     requires=[s for s in (args.requires or "").split(",") if s],
                                     kind=args.kind, probe=not args.no_probe, tools=tools)
            m = attach.verify(path)
            print(f"attached {m.name} -> {path}")
            print(f"  tools: {', '.join(m.tools)}")
        else:
            made, failed = attach.import_mcp_config(args.path, dest, probe=not args.no_probe)
            for path in made:
                m = attach.verify(path)
                print(f"attached {m.name}: {', '.join(m.tools)}")
            for name, err in failed.items():
                print(f"FAILED {name}: {err}")
            if failed and not made:
                return 1
    except attach.AttachError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print("note: attached MCP servers are passive. A server that drives hardware on its own bypasses "
          "the safety kernel; attach only servers you trust (SAFETY.md).") if args.what != "model" else None
    return 0


# -- parser ------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="atlasfw", description="Atlas Firmware: agentic companion firmware for PX4.")
    p.add_argument("--version", action="version", version=f"atlasfw {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, sim_flags: bool = True):
        sp.add_argument("-c", "--config", help="path to atlasfw.yaml")
        sp.add_argument("--json", action="store_true", help="machine-readable output")
        sp.add_argument("--mode", choices=["sim", "hardware"], default=None)
        if sim_flags:
            sp.add_argument("--sim-vehicle", choices=["multirotor", "rover", "none"])
            sp.add_argument("--world", help="scenario file for the built-in simulator")
            sp.add_argument("--sensors", help="comma list of simulated sensors, e.g. rgb-camera,thermal-camera")
            sp.add_argument("--no-mavlink", action="store_true", help="skip MAVLink detection")
            sp.add_argument("--envelope", help="safety envelope JSON")

    def real(sp):
        sp.add_argument("--real-vehicle", action="store_true",
                        help="command a REAL vehicle this run (also needs mode: hardware, "
                             "actuation.real_vehicle: true and an explicit envelope; see SAFETY.md)")

    def llm(sp):
        sp.add_argument("--provider", help="see `atlasfw providers`")
        sp.add_argument("--model")
        sp.add_argument("--max-usd", type=float, default=None, help="spend ceiling (metered providers)")
        sp.add_argument("--max-calls", type=int, default=None, help="call ceiling (metered providers)")

    sp = sub.add_parser("init", help="write an annotated atlasfw.yaml")
    sp.add_argument("path", nargs="?", default="atlasfw.yaml")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(fn=cmd_init)

    sp = sub.add_parser("detect", help="detect attached hardware")
    common(sp)
    sp.set_defaults(fn=cmd_detect)

    sp = sub.add_parser("plan", help="show which modules bind to the detected hardware")
    common(sp)
    real(sp)
    sp.set_defaults(fn=cmd_plan)

    sp = sub.add_parser("preflight", help="read a real PX4 vehicle's failsafe settings (never arms)")
    common(sp)
    real(sp)
    sp.set_defaults(fn=cmd_preflight)

    sp = sub.add_parser("stack", help="the five layers and the matching model registry")
    common(sp)
    sp.set_defaults(fn=cmd_stack)

    sp = sub.add_parser("modules", help="list discovered modules")
    common(sp, sim_flags=False)
    sp.set_defaults(fn=cmd_modules)

    sp = sub.add_parser("providers", help="list LLM providers and key status")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(fn=cmd_providers)

    sp = sub.add_parser("models", help="list a provider's models")
    sp.add_argument("--provider", required=True)
    sp.add_argument("--model", help=argparse.SUPPRESS)
    sp.set_defaults(fn=cmd_models)

    sp = sub.add_parser("run", help="boot and accomplish one task")
    sp.add_argument("task")
    common(sp)
    real(sp)
    llm(sp)
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("chat", help="boot and take tasks interactively")
    common(sp)
    real(sp)
    llm(sp)
    sp.set_defaults(fn=cmd_chat)

    sp = sub.add_parser("demo", help="offline scripted survey in the simulator (no API key)")
    common(sp)
    sp.add_argument("--altitude", type=float, default=30.0)
    sp.add_argument("--width", type=float, default=120.0)
    sp.add_argument("--height", type=float, default=120.0)
    sp.add_argument("--spacing", type=float, default=30.0)
    rc = sp.add_argument_group("real camera (a real camera gates the simulated vehicle; see docs/REAL_HARDWARE.md)")
    rc.add_argument("--real-camera", action="store_true",
                    help="watch the launch pad with the real camera(s) detection finds")
    rc.add_argument("--watch-for", default="person",
                    help="label that means the pad is occupied (YOLO: person; colour detector: red, ...)")
    rc.add_argument("--model-path", help="detector weights for the real camera (.onnx or Ultralytics .pt)")
    rc.add_argument("--infer-device", help='where the detector runs, e.g. "cpu" or "cuda:0"')
    rc.add_argument("--leg", type=float, default=30.0, help="metres flown north before returning")
    rc.add_argument("--checks", type=int, default=5, help="looks before giving up on a clear pad")
    rc.add_argument("--interval", type=float, default=1.0, help="seconds between looks")
    sp.set_defaults(fn=cmd_demo)

    sp = sub.add_parser("new-module", help="scaffold a module for your own model")
    sp.add_argument("name")
    sp.add_argument("-c", "--config", help="path to atlasfw.yaml")
    sp.add_argument("--dest", default=None, help="module folder (default: ./modules beside the config)")
    sp.add_argument("--kind", default="perception", choices=["perception", "model", "utility"])
    sp.add_argument("--requires", help="comma list of capabilities, e.g. rgb-camera")
    sp.add_argument("--binds", help="capability to instantiate per device, e.g. rgb-camera")
    sp.add_argument("--format", default="onnx", choices=["onnx", "torch", "hf", "custom"])
    sp.set_defaults(fn=cmd_new_module)

    att = sub.add_parser("attach", help="attach a model or an MCP server without writing code")
    asub = att.add_subparsers(dest="what", required=True)

    def att_common(x):
        x.add_argument("-c", "--config", help="path to atlasfw.yaml")
        x.add_argument("--dest", default=None, help="module folder (default: ./modules beside the config)")

    x = asub.add_parser("model", help="attach a model file or Hugging Face directory")
    x.add_argument("path")
    x.add_argument("--name")
    x.add_argument("--task", default="detect", choices=["detect", "classify", "custom"],
                   help="detect = zero-code YOLO/Ultralytics detector; others scaffold infer()")
    x.add_argument("--binds", default=None, help="sensor capability to run on (default rgb-camera)")
    x.add_argument("--requires", help="comma list of extra required capabilities")
    x.add_argument("--license", default="unknown -- check before deploying")
    att_common(x)
    x.set_defaults(fn=cmd_attach)

    x = asub.add_parser("mcp", help="attach any MCP server, local or remote")
    x.add_argument("name")
    g = x.add_mutually_exclusive_group(required=True)
    g.add_argument("--command", help='local server, e.g. "python my_server.py" or "npx some-mcp"')
    g.add_argument("--url", help="remote streamable-HTTP MCP endpoint")
    x.add_argument("--env", action="append", help="KEY=VALUE for a local server (repeatable)")
    x.add_argument("--header", action="append", help="KEY=VALUE HTTP header (repeatable)")
    x.add_argument("--requires", help="comma list of hardware capabilities it needs")
    x.add_argument("--kind", default="utility", choices=["utility", "model", "perception"])
    x.add_argument("--no-probe", action="store_true", help="do not start it to discover tools")
    x.add_argument("--tools", help="with --no-probe: comma list of its tool names")
    att_common(x)
    x.set_defaults(fn=cmd_attach)

    x = asub.add_parser("import", help="attach every server in a Claude Desktop/Cursor/VS Code MCP config")
    x.add_argument("path")
    x.add_argument("--no-probe", action="store_true")
    att_common(x)
    x.set_defaults(fn=cmd_attach)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
