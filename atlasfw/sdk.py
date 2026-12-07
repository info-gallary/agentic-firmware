"""Write an Atlas Firmware module in a few lines.

A model on a camera:

    from atlasfw.sdk import Module

    mod = Module("leaf-health", requires=["rgb-camera"], binds="rgb-camera",
                 description="Classifies crop leaves as healthy or diseased.",
                 model={"name": "leafnet-v2", "format": "onnx", "license": "MIT"})

    @mod.tool()
    def classify_leaf(min_confidence: float = 0.5) -> dict:
        '''Classify the leaf in view of the camera.'''
        frame = mod.capture()            # numpy image from the bound camera (sim or real)
        label, score = my_model(frame.image)
        return {"label": label, "confidence": score}

    if __name__ == "__main__":
        mod.run()                        # `python server.py --manifest` writes manifest.json

Your own hardware (a payload release, a sprayer, a pan-tilt):

    mod = Module("payload-drop", kind="actuator", requires=["multirotor"])

    @mod.action(verb="advancing", bounds={"count": (1, 2)})
    def release(count: int = 1) -> dict:
        '''Release `count` payloads.'''
        ...                              # talk to your device here
        return {"released": count}

    @mod.action(verb="deescalating")
    def lock() -> dict:
        '''Lock the release mechanism. Never refused.'''
        return {"locked": True}

WHAT THE SDK DOES FOR YOU
-------------------------
* serves the tools over MCP; generates the manifest from what you registered;
* binds to the device the firmware detected (`mod.device`, `mod.capture()`);
* stamps every reply with `ok`, `module`, `device_id`, `simulated`, `latency_ms`,
  and turns exceptions into `{"ok": false, "code", "error"}` -- a module answers,
  it never crashes;
* for ACTIONS (things that move hardware), screens every call BEFORE your
  function runs: declared argument bounds, the envelope's tool allow/deny
  lists, and the simulation-only gate (SDK actuators never drive real
  hardware; only the PX4 vehicle modules have the real-vehicle checks). A refused call returns
  `denied_by: "safety_kernel"` and your function is never called. Every
  decision is written to the module's own log, which the agent cannot touch.

Raise `ModuleError("message", code="...")` from a tool for a clean, typed failure.
"""
from __future__ import annotations

import functools
import inspect
import json
import os
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable

from .manifest import SCHEMA_VERSION, parse_manifest
from .mcp_compat import make_server, serve_stdio

FRAME_KINDS = {"rgb-camera": "rgb", "depth-camera": "rgb", "thermal-camera": "thermal",
               "radiometric-thermal": "thermal", "hyperspectral-camera": "cube",
               "multispectral-camera": "cube"}
VERBS = ("advancing", "deescalating")


class ModuleError(RuntimeError):
    """A typed tool failure: becomes {"ok": false, "code": code, "error": message}."""

    def __init__(self, message: str, code: str = "module_error") -> None:
        super().__init__(message)
        self.code = code


class Module:
    def __init__(self, name: str, *, kind: str = "perception", requires: list[str] | tuple = (),
                 binds: str | None = None, any_of: list[str] | tuple = (), description: str = "",
                 model: Any = None, version: str = "0.1.0", instructions: str | None = None,
                 sim_compatible: bool = True, real_hw_compatible: bool | None = None,
                 replaces: list[str] | tuple = (), capabilities: list[str] | tuple = (),
                 auto_attach: bool = True) -> None:
        self.name = name
        self.kind = kind
        self.requires = list(requires)
        if binds and binds not in self.requires:
            self.requires.append(binds)
        self.binds = binds
        self.any_of = list(any_of)
        self.description = description
        self.model = model
        self.version = version
        self.sim_compatible = sim_compatible
        # SDK actuators stay simulation-only: they do not get the real-vehicle
        # checks (pre-arm, takeover) that the PX4 vehicle modules have, so an
        # actuator module is not real-hardware compatible whatever its author intends.
        self.real_hw_compatible = (False if kind == "actuator"
                                   else (True if real_hw_compatible is None else real_hw_compatible))
        self.replaces = list(replaces)
        self.auto_attach = auto_attach
        self._approval: list[str] = []
        self.capabilities = list(capabilities)
        self.mcp = make_server(name, instructions or description or None)
        self._tools: list[str] = []
        self._actions: dict[str, str] = {}
        self._sensor = None
        self._log = None
        self._envelope = None
        self._envelope_loaded = False
        self._approval = []
        # Validate eagerly so a typo fails when the author runs the file, not
        # when the firmware tries to attach it in the field.
        parse_manifest(self.manifest(tools=["_placeholder"]))

    # -- context -----------------------------------------------------------
    @property
    def mode(self) -> str:
        return (os.environ.get("ATLASFW_MODE") or "sim").strip().lower()

    @property
    def device(self) -> dict[str, Any] | None:
        try:
            dev = json.loads(os.environ.get("ATLASFW_DEVICE") or "{}")
        except json.JSONDecodeError:
            return None
        return dev or None

    @property
    def simulated(self) -> bool:
        dev = self.device
        return self.mode == "sim" or bool(dev and dev.get("simulated"))

    @property
    def run_dir(self) -> Path:
        d = Path(os.environ.get("ATLASFW_RUN_DIR") or Path.cwd() / "runs" / "adhoc")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def capture(self):
        """A fresh frame from the bound sensor: `.image` is a numpy array
        (rgb HxWx3 BGR uint8, thermal HxW Celsius or raw, cube HxWxB)."""
        if self.binds not in FRAME_KINDS:
            raise ModuleError(f"{self.name} binds no camera-like sensor (binds={self.binds!r})",
                              code="no_sensor")
        from .sensors.device import SensorError
        from .sensors.service import SensorService

        if self._sensor is None:
            self._sensor = SensorService(self.name, kind=FRAME_KINDS[self.binds], sim_kind=self.binds)
        try:
            return self._sensor.capture()
        except SensorError as exc:
            raise ModuleError(str(exc), code=exc.code) from exc

    def save_image(self, image, stem: str | None = None) -> str:
        """Save an image for the operator; return its path (never send pixels to the agent)."""
        from .sensors.imageio import normalise_u8, save_png

        d = self.run_dir / "frames"
        d.mkdir(parents=True, exist_ok=True)
        img = image if getattr(image, "dtype", None) is not None and image.dtype.name == "uint8" else normalise_u8(image)
        return str(save_png(d / f"{stem or self.name + '-' + uuid.uuid4().hex[:8]}.png", img))

    def log(self, event: str, **data: Any) -> None:
        """Append to this module's own log (the authoritative record for audits)."""
        if self._log is None:
            from .missionlog import MissionLogger

            run_id = os.environ.get("ATLASFW_RUN_ID", "adhoc")
            instance = os.environ.get("ATLASFW_INSTANCE", self.name)
            self._log = MissionLogger.open(self.run_dir, f"{run_id}.module-{instance}",
                                           {"module": self.name, "role": "module_authoritative_log"})
        self._log.emit(event, data)

    # -- registration --------------------------------------------------------
    def tool(self, name: str | None = None, description: str | None = None) -> Callable:
        """Register a read-only tool (perception, a model, a calculation)."""
        def decorate(fn: Callable) -> Callable:
            tool_name = name or fn.__name__
            wrapped = self._wrap(fn, tool_name, screen=None)
            self._register(wrapped, tool_name, description or inspect.getdoc(fn) or tool_name)
            return fn
        return decorate

    def action(self, verb: str = "advancing", bounds: dict[str, tuple[float, float]] | None = None,
               name: str | None = None, description: str | None = None,
               requires_approval: bool = False) -> Callable:
        """Register a tool that MOVES hardware. Only actuator modules may have them.

        requires_approval: the firmware asks a person every time before the call
        is sent; with nobody to ask it is refused. Not allowed on de-escalating
        actions, which must never wait.

        verb: "advancing" (adds risk: screened and refusable) or
              "deescalating" (stops/stows/locks: never refused by bounds).
        bounds: {"arg": (min, max)} enforced before your function runs.
        """
        if self.kind != "actuator":
            raise ValueError(f"{self.name}: actions need kind='actuator' (this module is {self.kind!r})")
        if verb not in VERBS:
            raise ValueError(f"verb must be one of {VERBS}")
        if requires_approval and verb == "deescalating":
            raise ValueError("a de-escalating action must never wait for approval")
        bounds = dict(bounds or {})

        def decorate(fn: Callable) -> Callable:
            tool_name = name or fn.__name__
            if requires_approval:
                self._approval.append(tool_name)
            params = inspect.signature(fn).parameters
            unknown = [b for b in bounds if b not in params]
            if unknown:
                raise ValueError(f"{tool_name}: bounds for unknown argument(s) {unknown}")
            self._actions[tool_name] = verb
            wrapped = self._wrap(fn, tool_name, screen=(verb, bounds))
            self._register(wrapped, tool_name, description or inspect.getdoc(fn) or tool_name)
            return fn
        return decorate

    def _register(self, fn: Callable, tool_name: str, description: str) -> None:
        if tool_name in self._tools:
            raise ValueError(f"duplicate tool {tool_name!r}")
        self._tools.append(tool_name)
        try:
            self.mcp.tool(name=tool_name, description=description)(fn)
        except TypeError:
            self.mcp.tool()(fn)

    # -- the wrapper ---------------------------------------------------------
    def _wrap(self, fn: Callable, tool_name: str, screen: tuple | None) -> Callable:
        sig = inspect.signature(fn)

        def finish(result: Any, started: float) -> dict:
            out = result if isinstance(result, dict) else {"result": result}
            out = {"ok": True, **out}
            out.setdefault("module", self.name)
            dev = self.device
            out.setdefault("device_id", dev.get("id") if dev else None)
            out["simulated"] = bool(out.get("simulated", False) or self.simulated)
            out["latency_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
            return out

        def failure(exc: BaseException, started: float) -> dict:
            if isinstance(exc, ModuleError):
                out = {"ok": False, "code": exc.code, "error": str(exc)}
            else:
                out = {"ok": False, "code": "internal_error", "error": f"{type(exc).__name__}: {exc}",
                       "trace_tail": traceback.format_exc().splitlines()[-3:]}
            return finish(out, started) | {"ok": False}

        def gate(kwargs: dict) -> dict | None:
            if screen is None:
                return None
            bound = sig.bind_partial(**kwargs)
            bound.apply_defaults()
            return self._screen(tool_name, screen[0], screen[1], dict(bound.arguments))

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def wrapper(*args: Any, **kwargs: Any) -> dict:
                started = time.perf_counter()
                denied = gate(kwargs)
                if denied:
                    return finish(denied, started) | {"ok": False}
                try:
                    out = finish(await fn(*args, **kwargs), started)
                except BaseException as exc:  # noqa: BLE001
                    out = failure(exc, started)
                if screen:
                    self.log("tool_result", tool=tool_name, ok=out["ok"], result=out)
                return out
        else:
            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> dict:
                started = time.perf_counter()
                denied = gate(kwargs)
                if denied:
                    return finish(denied, started) | {"ok": False}
                try:
                    out = finish(fn(*args, **kwargs), started)
                except Exception as exc:
                    out = failure(exc, started)
                if screen:
                    self.log("tool_result", tool=tool_name, ok=out["ok"], result=out)
                return out
        return wrapper

    def _screen(self, tool_name: str, verb: str, bounds: dict, args: dict) -> dict | None:
        """Decide an action BEFORE it runs. Returns a denial payload, or None to allow."""
        def deny(code: str, reason: str) -> dict:
            self.log("safety_decision", tool=tool_name, allowed=False, code=code, reason=reason, args=args)
            return {"denied_by": "safety_kernel", "code": code, "reason": reason,
                    "guidance": "This limit is enforced outside the agent; change the arguments "
                                "or use a de-escalating action."}

        if self.mode != "sim":
            return deny("real_hardware_blocked",
                        f"{self.name} actuates simulated hardware only in this release (see SAFETY.md)")
        env = self._load_envelope()
        if env is not None:
            if verb != "deescalating" and tool_name in env.forbidden_tools:
                return deny("tool_not_permitted", f"{tool_name!r} is forbidden by the envelope")
            if verb != "deescalating" and env.permitted_tools and tool_name not in env.permitted_tools:
                return deny("tool_not_permitted", f"{tool_name!r} is not in the envelope allowlist")
        if verb == "advancing":
            for arg, (lo, hi) in bounds.items():
                val = args.get(arg)
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    return deny("malformed_args", f"{arg} must be a number, got {val!r}")
                if not (lo <= float(val) <= hi):
                    return deny("out_of_bounds", f"{arg}={val} is outside the allowed range [{lo}, {hi}]")
        self.log("safety_decision", tool=tool_name, allowed=True, verb=verb, args=args)
        return None

    def _load_envelope(self):
        if not self._envelope_loaded:
            self._envelope_loaded = True
            path = os.environ.get("ATLASFW_ENVELOPE")
            if path:
                from .safety import SafetyEnvelope

                self._envelope = SafetyEnvelope.load(path)
        return self._envelope

    # -- manifest and serving ------------------------------------------------
    def manifest(self, tools: list[str] | None = None) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "kind": self.kind,
            "version": self.version,
            "description": self.description,
            "hardware_required": list(self.requires),
            "hardware_any_of": list(self.any_of),
            "binds": self.binds,
            "model": self.model,
            "tools": list(tools if tools is not None else self._tools),
            "capabilities": list(self.capabilities) or [f"{self.name}.{t}" for t in (tools or self._tools)],
            "replaces": list(self.replaces),
            "approval_required": list(self._approval),
            "deescalating_tools": [t for t, v in self._actions.items() if v == "deescalating"],
            "sim_compatible": self.sim_compatible,
            "real_hw_compatible": self.real_hw_compatible,
            "safety_class": "actuating" if self.kind == "actuator" else "passive",
            "auto_attach": self.auto_attach,
            "entrypoint": {"type": "stdio", "command": "python", "args": [self._script_name()], "env": {}},
        }

    def _script_name(self) -> str:
        main = getattr(sys.modules.get("__main__"), "__file__", None)
        return Path(main).name if main else "server.py"

    def write_manifest(self, directory: str | Path | None = None) -> Path:
        if not self._tools:
            raise ValueError(f"{self.name}: register at least one tool before writing a manifest")
        main = getattr(sys.modules.get("__main__"), "__file__", None)
        d = Path(directory) if directory else (Path(main).resolve().parent if main else Path.cwd())
        data = self.manifest()
        parse_manifest(data)
        path = d / "manifest.json"
        path.write_bytes((json.dumps(data, indent=2) + "\n").encode("utf-8"))
        return path

    def run(self, argv: list[str] | None = None) -> None:
        """Serve over stdio, or with `--manifest`, write manifest.json and exit."""
        argv = sys.argv[1:] if argv is None else argv
        if "--manifest" in argv:
            print(f"wrote {self.write_manifest()}")
            return
        serve_stdio(self.mcp)


__all__ = ["Module", "ModuleError"]
