"""Firmware configuration (`atlasfw.yaml`).

Every key is optional; `atlasfw init` writes an annotated example. Relative
paths are resolved against the config file's directory, so a config can be
moved together with its worlds and envelopes.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .resources import MODULES_DIR, RESOURCE_ROOT

DEFAULTS: dict[str, Any] = {
    "mode": "sim",                         # sim | hardware
    "vehicle": {"mavlink": "udpin://0.0.0.0:14540"},
    "sim": {
        "vehicle": "multirotor",           # kinematic stand-in if no PX4 answers: multirotor | rover | none
        "sensors": ["rgb-camera", "thermal-camera"],
        "world": None,
        "time_scale": 0.0,
        "px4_sitl_without_gazebo": False,
    },
    "detect": {
        "mavlink": True, "mavlink_listen_s": 3.0, "usb": True, "gazebo": True,
        "compute": True, "opencv_probe": False, "usb_ids": {},
    },
    "hardware": [],
    "safety": {"envelope": None},
    "modules": {"paths": [], "disable": [], "enable": [], "env": {}, "extra": []},
    "agent": {"provider": None, "model": None, "max_steps": 150, "temperature": None,
              "thinking": "auto", "effort": None, "runtime_attach": True,
              "timeout_s": None},
    "approval": {"require": []},
    # Real-vehicle control: also needs mode: hardware, an explicit
    # safety.envelope and --real-vehicle on every run (SAFETY.md).
    "actuation": {"real_vehicle": False},
    "memory": {"enabled": True, "path": None},
    "budget": {"max_usd": None, "max_calls": None, "prices": {}},
    "run_dir": "runs",
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


@dataclass
class Config:
    raw: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(DEFAULTS))
    base_dir: Path = field(default_factory=Path.cwd)
    source: Path | None = None

    @staticmethod
    def load(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> "Config":
        raw: dict[str, Any] = {}
        base = Path.cwd()
        source = None
        if path:
            import yaml

            source = Path(path).resolve()
            raw = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
            base = source.parent
        merged = _merge(DEFAULTS, raw)
        merged = _merge(merged, overrides or {})
        cfg = Config(merged, base, source)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.mode not in ("sim", "hardware"):
            raise ValueError(f"mode must be 'sim' or 'hardware', not {self.mode!r}")
        if str(self.sim.get("vehicle")) not in ("multirotor", "rover", "ground-rover", "none", "None"):
            raise ValueError("sim.vehicle must be multirotor, rover or none")
        if not isinstance((self.raw.get("actuation") or {}).get("real_vehicle", False), bool):
            raise ValueError("actuation.real_vehicle must be true or false")

    def path(self, value: str | None) -> Path | None:
        if not value:
            return None
        p = Path(value).expanduser()
        if p.is_absolute():
            return p
        local = (self.base_dir / p).resolve()
        # "examples/worlds/x.yaml" works from any folder, also after pip install.
        shipped = RESOURCE_ROOT / p
        return shipped if not local.exists() and shipped.is_file() else local

    # -- sections ------------------------------------------------------------
    @property
    def mode(self) -> str:
        return str(self.raw["mode"])

    @property
    def vehicle(self) -> dict[str, Any]:
        return self.raw["vehicle"]

    @property
    def sim(self) -> dict[str, Any]:
        return self.raw["sim"]

    @property
    def detect(self) -> dict[str, Any]:
        return self.raw["detect"]

    @property
    def hardware(self) -> list[dict[str, Any]]:
        return list(self.raw.get("hardware") or [])

    @property
    def modules(self) -> dict[str, Any]:
        return self.raw["modules"]

    @property
    def agent(self) -> dict[str, Any]:
        return self.raw["agent"]

    @property
    def budget(self) -> dict[str, Any]:
        return self.raw["budget"]

    def module_paths(self) -> list[Path]:
        """User module folders first (so they can override shipped modules),
        then `./modules` beside the config, then the shipped modules."""
        out = [p for p in (self.path(x) for x in self.modules.get("paths") or []) if p]
        local = (self.base_dir / "modules").resolve()
        shipped = MODULES_DIR.resolve()
        for p in (local, shipped):
            if p not in out and (p == shipped or p.is_dir()):
                out.append(p)
        return out

    def user_module_dir(self) -> Path:
        """Where `atlasfw attach` and `new-module` write: the first configured
        path, else `./modules` beside the config."""
        paths = [p for p in (self.path(x) for x in self.modules.get("paths") or []) if p]
        return paths[0] if paths else (self.base_dir / "modules")

    def envelope_path(self) -> Path:
        return self.path(self.raw["safety"].get("envelope")) or (RESOURCE_ROOT / "examples" / "envelopes" / "default.json")

    def memory_path(self) -> Path | None:
        m = self.raw["memory"]
        return (self.path(m.get("path")) or self.run_dir() / "memory.jsonl") if m.get("enabled", True) else None

    def world_path(self) -> Path | None:
        return self.path(self.sim.get("world"))

    def run_dir(self) -> Path:
        return self.path(self.raw.get("run_dir") or "runs") or Path("runs").resolve()


EXAMPLE_CONFIG = """\
# atlasfw.yaml -- Atlas Firmware configuration. Every key is optional.

mode: sim            # sim | hardware. In hardware mode nothing actuates (see SAFETY.md):
                     # detection and perception run, vehicle modules are not attached.

vehicle:
  mavlink: udpin://0.0.0.0:14540   # where PX4 talks (SITL default). Detection only listens.

sim:
  vehicle: multirotor   # kinematic stand-in used when no PX4 heartbeat is heard: multirotor | rover | none
  sensors: [rgb-camera, thermal-camera, hyperspectral-camera, lidar]
  world: examples/worlds/search_and_rescue.yaml
  time_scale: 0.0       # 0 = instant; 0.1 = a tenth of real time, for watching
  px4_sitl_without_gazebo: false   # set true only for SIH/headless SITL you know is simulated

detect:
  mavlink: true
  mavlink_listen_s: 3
  usb: true
  gazebo: true
  compute: true
  opencv_probe: false   # macOS camera probing: opens cameras, lights LEDs (Linux and
                        # Windows detect cameras without opening them)
  usb_ids: {}           # add devices: {"1e4e:0100": {label: "...", capabilities: [thermal-camera]}}

# Devices that cannot identify themselves (e.g. a GigE hyperspectral imager).
hardware: []
#  - id: hsi0
#    label: Specim IQ
#    capabilities: [hyperspectral-camera]
#    address: {envi_dir: /data/hsi}

safety:
  envelope: examples/envelopes/default.json

modules:
  paths: []             # your module directories, searched before the shipped ones
  disable: []           # module names never to attach
  enable: []            # modules with auto_attach: false to attach anyway
  env: {}               # per-module environment, e.g. {rgb-detector: {ATLASFW_DETECTOR: onnx}}
  extra: []             # extra MCP servers, e.g. a model on a GPU box:
#  - name: segmenter
#    kind: model
#    version: "1.0"
#    hardware_required: []
#    tools: [segment]
#    sim_compatible: true
#    real_hw_compatible: true
#    entrypoint: {type: http, url: "http://gpu-box:8000/mcp"}

agent:
  provider: anthropic   # see `atlasfw providers`
  model: null           # null = provider default (only Anthropic has one); see `atlasfw models`
  max_steps: 150         # complex tasks need room; every step is one model call
  timeout_s: null        # per model request; default 90 s. Raise it for local models on a CPU

  runtime_attach: true   # let the agent switch sensors and registry models (never actuators)

approval:
  require: []            # tools that wait for a person, e.g. ["payload-drop.release", "*.spray"]

actuation:
  real_vehicle: false    # true lets a REAL vehicle be commanded, but only with mode: hardware,
                         # an explicit safety.envelope, and --real-vehicle on each run. Before
                         # every arm the firmware checks PX4's failsafe parameters; arm, takeoff
                         # and drive_to wait for your typed yes. Read SAFETY.md first.

memory:
  enabled: true          # notes that outlive a mission
  path: null             # default: <run_dir>/memory.jsonl

budget:                 # REQUIRED for metered providers; local ones ignore it
  max_usd: null
  max_calls: null

run_dir: runs
"""
