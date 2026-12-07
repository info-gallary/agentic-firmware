"""Binder: decide which modules attach to which devices.

Input: the hardware inventory and every discovered manifest. Output: a plan of
module instances (manifest + the device each owns + the environment it is
started with) and, just as important, a reason for every module NOT attached.
`atlasfw plan` prints both, so an operator can see why a camera they plugged in
did or did not get a model.

The rules, in order:
  1. disabled in config                      -> skip
  2. auto_attach false and not enabled       -> skip
  3. sim mode and not sim_compatible         -> skip
  4. hardware mode and actuating, unless real-vehicle control was authorised
     (config `actuation.real_vehicle: true` AND the per-run flag)  -> skip
  5. hardware mode and not real_hw_compatible-> skip
  6. hardware_required / hardware_any_of unmet -> skip, naming what is missing
  7. `binds`: one instance per device providing the capability;
     actuating modules bind at most ONE device (one vehicle per firmware)
  8. an actuating module bound to a MAVLink vehicle while the inventory
     carries a "may be real" warning           -> skip
  9. hardware mode, actuating: the device must be a PX4 flight controller
     confirmed over MAVLink and not simulated; the instance is started with
     ATLASFW_REAL_VEHICLE=1, the only way a vehicle module commands a real
     vehicle
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..inventory import Device, HardwareInventory
from ..manifest import Manifest, parse_manifest


@dataclass
class Binding:
    instance: str
    manifest: Manifest
    device: Device | None
    env: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance": self.instance,
            "module": self.manifest.name,
            "kind": self.manifest.kind,
            "safety_class": self.manifest.safety_class,
            "device": self.device.id if self.device else None,
            "device_label": self.device.label if self.device else None,
            "entrypoint": self.manifest.entrypoint.type,
        }


@dataclass
class Skip:
    module: str
    reason: str


@dataclass
class BindingPlan:
    bindings: list[Binding] = field(default_factory=list)
    skipped: list[Skip] = field(default_factory=list)
    optional: list[Binding] = field(default_factory=list)   # enable-able at run time
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "attach": [b.to_dict() for b in self.bindings],
            "optional": [b.to_dict() for b in self.optional],
            "skipped": [{"module": s.module, "reason": s.reason} for s in self.skipped],
            "manifest_errors": list(self.errors),
        }


def extra_manifests(entries: list[dict[str, Any]], base_dir: Path) -> tuple[list[Manifest], list[str]]:
    """Inline manifests from config (`modules.extra`), e.g. a remote http MCP server."""
    out, errors = [], []
    for raw in entries or []:
        raw = dict(raw)
        path = raw.pop("path", None)
        try:
            out.append(parse_manifest(raw, path=(base_dir / path).resolve() if path else base_dir))
        except Exception as exc:
            errors.append(f"modules.extra {raw.get('name', '?')}: {exc}")
    return out, errors


def plan(inventory: HardwareInventory, manifests: list[Manifest], *,
         disable: list[str] | None = None, enable: list[str] | None = None,
         base_env: dict[str, str] | None = None, module_env: dict[str, dict[str, str]] | None = None,
         envelope_path: str | None = None, real_vehicle: bool = False) -> BindingPlan:
    result = BindingPlan()
    caps = inventory.capabilities
    disable, enable = set(disable or ()), set(enable or ())
    mode = inventory.mode
    used_names: set[str] = set()

    for m in sorted(manifests, key=lambda m: (m.kind != "actuator", m.name)):
        if m.name in disable:
            result.skipped.append(Skip(m.name, "disabled in config"))
            continue
        if not m.auto_attach and m.name not in enable:
            result.skipped.append(Skip(m.name, "auto_attach is false (add to modules.enable to attach)"))
            continue
        if mode == "sim" and not m.sim_compatible:
            result.skipped.append(Skip(m.name, "not sim_compatible"))
            continue
        if mode == "hardware" and m.is_actuating and not real_vehicle:
            result.skipped.append(Skip(m.name, "real-vehicle control is off: it needs actuation.real_vehicle: "
                                               "true in the config AND --real-vehicle on the command line "
                                               "(see SAFETY.md); detection and perception still run"))
            continue
        if mode == "hardware" and not m.real_hw_compatible:
            result.skipped.append(Skip(m.name, "not marked real_hw_compatible"))
            continue
        missing = m.missing_hardware(caps)
        if missing:
            result.skipped.append(Skip(m.name, "missing hardware: " + ", ".join(missing)))
            continue

        devices: list[Device | None]
        if m.binds:
            devices = list(inventory.providing(m.binds))
            if m.is_actuating:
                if len(devices) > 1:
                    result.skipped.append(Skip(
                        f"{m.name} (extra)",
                        f"{len(devices)} devices provide {m.binds}; an actuating module binds one "
                        f"vehicle -- using {devices[0].id}"))
                devices = devices[:1]
        else:
            devices = [None]

        for i, dev in enumerate(devices):
            real = mode == "hardware" and m.is_actuating
            if real and dev is None:
                result.skipped.append(Skip(m.name, "an actuating module with no bound vehicle (e.g. an SDK "
                                                   "payload module) stays simulation-only"))
                continue
            if real and not _px4_confirmed(dev):
                result.skipped.append(Skip(m.name, "real-vehicle control needs a PX4 flight controller "
                                                   f"confirmed over MAVLink; {dev.id} is not one"))
                continue
            if (m.is_actuating and not real and dev is not None and dev.source == "mavlink"
                    and inventory.warnings):
                result.skipped.append(Skip(m.name, "refusing to actuate a MAVLink vehicle that may be "
                                                   "real: " + inventory.warnings[0]))
                continue
            instance = m.name if i == 0 else f"{m.name}-{i + 1}"
            while instance in used_names:
                instance += "x"
            used_names.add(instance)
            env = dict(base_env or {})
            env["ATLASFW_DEVICE"] = json.dumps(dev.to_dict() if dev else {})
            env["ATLASFW_INSTANCE"] = instance
            if m.is_actuating and envelope_path:
                env["ATLASFW_ENVELOPE"] = str(envelope_path)
            env.update((module_env or {}).get(m.name, {}))
            env.update((module_env or {}).get(instance, {}))
            # Set last, so no module_env entry can grant or fake it.
            env.pop("ATLASFW_REAL_VEHICLE", None)
            if real:
                env["ATLASFW_REAL_VEHICLE"] = "1"
            result.bindings.append(Binding(instance, m, dev, env))
    _apply_replacements(result)
    return result


def _px4_confirmed(dev: Device | None) -> bool:
    return (dev is not None and dev.source == "mavlink" and not dev.simulated
            and dev.confidence == "confirmed" and "px4-flight-controller" in dev.capabilities)


def _apply_replacements(result: BindingPlan) -> None:
    """Drop modules superseded by another attached module's `replaces`.

    Replacement is per device where both bind one (a YOLO module on camera A
    replaces the colour detector on camera A, not on camera B). Actuating
    modules are never replaced: vehicle control stays with the kernel-mediated
    modules, whatever a third-party manifest asks for.
    """
    by_name = {b.manifest.name for b in result.bindings}
    drop: set[int] = set()
    for b in result.bindings:
        for target in b.manifest.replaces:
            if target not in by_name:
                continue
            for i, other in enumerate(result.bindings):
                if other.manifest.name != target or other is b:
                    continue
                if other.manifest.is_actuating:
                    result.errors.append(f"{b.instance}: may not replace actuating module {target!r}; "
                                         "both stay attached")
                    continue
                if b.device and other.device and b.device.id != other.device.id:
                    continue
                drop.add(i)
                result.skipped.append(Skip(other.instance, f"replaced by {b.instance}"))
    result.bindings = [b for i, b in enumerate(result.bindings) if i not in drop]
