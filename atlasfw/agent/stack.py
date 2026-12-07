"""Tools the firmware itself gives the agent: sensors, models and memory.

    sense_attach / sense_detach     bring a detected sensor's modules up or down
    model_enable / model_disable    switch a model on the live sensor
    registry_list                   what is attached, what could be, what is external
    remember / recall               notes that outlive the mission

WHAT THE AGENT CANNOT DO HERE
  * attach or detach an ACTUATING module (vehicle control and user hardware);
  * attach anything the binder did not plan or the registry does not ship:
    no paths, package names, URLs or commands are accepted;
  * re-enable a module the operator disabled in the config.
"""
from __future__ import annotations

from typing import Any

from ..inventory import HardwareInventory
from ..memory import MemoryStore
from ..providers import ToolDef
from ..registry import find, for_capabilities
from ..runtime.binder import Binding
from ..runtime.pool import ModuleAttachError, ModulePool

# A physical camera can be opened by one process at a time.
EXCLUSIVE_KEYS = ("v4l2", "opencv_index", "libcamera", "usb")


def _obj(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required or []}


_S = {"type": "string"}
_N = {"type": "number"}

STACK_TOOLS = [
    ToolDef("registry_list", "List detected sensors, the modules attached or available for each, and the "
            "models in the registry that match them (builtin/adapter can be enabled; external cannot).",
            _obj({"sensor": {**_S, "description": "Only this capability, e.g. thermal-camera"}})),
    ToolDef("sense_attach", "Attach the perception modules of a detected sensor by its device id.",
            _obj({"device_id": _S}, ["device_id"])),
    ToolDef("sense_detach", "Detach a sensor's perception modules (saves compute). Vehicle control "
            "cannot be detached.", _obj({"device_id": _S}, ["device_id"])),
    ToolDef("model_enable", "Enable a registry model on its sensor. If a physical camera is already in "
            "use by another module, that module is detached first.", _obj({"model": _S}, ["model"])),
    ToolDef("model_disable", "Disable a registry model or perception module by name.",
            _obj({"model": _S}, ["model"])),
]
MEMORY_TOOLS = [
    ToolDef("remember", "Save a note for future missions: a measurement, a finding, a place. Include "
            "coordinates when it is about somewhere.",
            _obj({"text": _S, "tags": {"type": "array", "items": _S}, "latitude": _N, "longitude": _N},
                 ["text"])),
    ToolDef("recall", "Search notes from earlier missions by words and/or distance to a coordinate.",
            _obj({"query": _S, "latitude": _N, "longitude": _N, "radius_m": _N,
                  "limit": {"type": "integer"}})),
]


class StackTools:
    def __init__(self, pool: ModulePool, inventory: HardwareInventory, bindings: list[Binding],
                 optional: list[Binding] | None = None, memory: MemoryStore | None = None,
                 run_id: str = "", runtime_attach: bool = True) -> None:
        self.pool = pool
        self.inventory = inventory
        self.memory = memory
        self.run_id = run_id
        self.runtime_attach = runtime_attach
        # Everything the agent may bring up: what the binder planned, plus the
        # registry's adapters bound to the sensors present. Never an actuator.
        self._available: dict[str, Binding] = {}
        for b in list(bindings) + list(optional or []):
            if not b.manifest.is_actuating:
                self._available.setdefault(b.instance, b)

    def tooldefs(self) -> list[ToolDef]:
        return (STACK_TOOLS if self.runtime_attach else []) + (MEMORY_TOOLS if self.memory else [])

    def handles(self, name: str) -> bool:
        return any(t.name == name for t in self.tooldefs())

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            return await getattr(self, "_" + name)(**(args or {}))
        except TypeError as exc:            # wrong or missing arguments from the model
            return {"ok": False, "code": "bad_args", "error": str(exc)}

    # -- sensors and models --------------------------------------------------
    async def _registry_list(self, sensor: str | None = None) -> dict[str, Any]:
        attached = set(self.pool.attached)
        sensors = []
        for d in self.inventory.devices:
            if d.kind == "vehicle" or (sensor and sensor not in d.capabilities):
                continue
            mods = [b for b in self._available.values() if b.device and b.device.id == d.id]
            if not mods:
                continue
            sensors.append({"device_id": d.id, "label": d.label, "capabilities": d.capabilities,
                            "confidence": d.confidence, "simulated": d.simulated,
                            "modules": [{"name": b.instance, "attached": b.instance in attached}
                                        for b in mods]})
        caps = {sensor} if sensor else self.inventory.capabilities
        models = [{"name": c.name, "sensor": c.sensor, "task": c.task, "status": c.status,
                   "enabled": bool(c.module and self._instances(c.module) & attached),
                   "can_enable": bool(c.module and self._instances(c.module))}
                  for c in for_capabilities(caps & self.inventory.capabilities)]
        return {"ok": True, "sensors": sensors, "models": models}

    def _instances(self, module: str) -> set[str]:
        return {i for i, b in self._available.items() if b.manifest.name == module}

    async def _attach(self, b: Binding) -> dict[str, Any]:
        if b.instance in self.pool.attached:
            return {"module": b.instance, "attached": True, "already": True}
        swapped = []
        for other in list(self._available.values()):
            if other.instance != b.instance and other.instance in self.pool.attached \
                    and _same_exclusive_device(b, other):
                await self.pool.detach(other.instance)
                swapped.append(other.instance)
        try:
            mod = await self.pool.attach(b.manifest, b.instance, b.env, b.device.id if b.device else None)
        except ModuleAttachError as exc:
            restored = []
            for name in swapped:            # do not leave the sensor with nothing on it
                o = self._available[name]
                try:
                    await self.pool.attach(o.manifest, o.instance, o.env, o.device.id if o.device else None)
                    restored.append(name)
                except ModuleAttachError:
                    pass
            return {"module": b.instance, "attached": False, "error": str(exc), "restored": restored}
        return {"module": b.instance, "attached": True, "tools": [t.wire for t in mod.tools],
                "detached_to_free_the_device": swapped}

    async def _sense_attach(self, device_id: str) -> dict[str, Any]:
        # Default modules only: a registry adapter is an explicit model_enable.
        mine = [b for b in self._available.values()
                if b.device and b.device.id == device_id and b.manifest.auto_attach]
        if not mine:
            return self._no_such("sensor", device_id)
        results = [await self._attach(b) for b in mine]
        return {"ok": all(r["attached"] for r in results), "device_id": device_id, "modules": results}

    async def _sense_detach(self, device_id: str) -> dict[str, Any]:
        mine = [b.instance for b in self._available.values() if b.device and b.device.id == device_id]
        if not mine:
            return self._no_such("sensor", device_id)
        down = [i for i in mine if i in self.pool.attached]
        for i in down:
            await self.pool.detach(i)
        return {"ok": True, "device_id": device_id, "detached": down}

    async def _model_enable(self, model: str) -> dict[str, Any]:
        card = find(model)
        if card is not None and card.status == "external":
            return {"ok": False, "code": "external_model",
                    "error": f"{card.name} is an external project ({card.weights}); an operator must attach "
                             "it. Use a builtin or adapter model instead."}
        names = sorted(self._instances(card.module if card else model))
        if not names:
            return self._no_such("model", model)
        results = [await self._attach(self._available[n]) for n in names]
        return {"ok": all(r["attached"] for r in results), "model": model, "modules": results}

    async def _model_disable(self, model: str) -> dict[str, Any]:
        card = find(model)
        names = self._instances(card.module if card and card.module else model)
        names |= {model} & set(self._available)
        if not names:
            return self._no_such("model", model)
        down = sorted(n for n in names if n in self.pool.attached)
        for n in down:
            await self.pool.detach(n)
        return {"ok": True, "model": model, "detached": down}

    def _no_such(self, kind: str, name: str) -> dict[str, Any]:
        return {"ok": False, "code": "not_available",
                "error": f"no {kind} {name!r} can be changed here. Vehicle control and other actuating "
                         "modules are never attached or detached by the agent; see registry_list."}

    # -- memory --------------------------------------------------------------
    async def _remember(self, text: str, tags: list[str] | None = None, latitude: float | None = None,
                        longitude: float | None = None) -> dict[str, Any]:
        return self.memory.remember(text, tags if isinstance(tags, list) else None, latitude, longitude,
                                    self.run_id, simulated=self.inventory.mode == "sim")

    async def _recall(self, query: str = "", latitude: float | None = None, longitude: float | None = None,
                      radius_m: float = 100.0, limit: int = 5) -> dict[str, Any]:
        return self.memory.recall(query, latitude, longitude, radius_m, limit)


def _same_exclusive_device(a: Binding, b: Binding) -> bool:
    if not a.device or not b.device or a.device.id != b.device.id:
        return False
    return any(k in a.device.address for k in EXCLUSIVE_KEYS)
