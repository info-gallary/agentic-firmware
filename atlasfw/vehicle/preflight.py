"""Pre-arm check for a real PX4 vehicle: are PX4's own failsafes switched on?

The firmware never sets a parameter (no tool can). Before every arm on a real
vehicle it READS the parameters below and refuses to arm unless PX4 itself
would act when something goes wrong: leaving the fence, losing the remote
control, losing the link to this computer, running the battery down. It also
checks that PX4's own fence contains the agent's envelope, so the kernel's
limits sit inside a hard limit the flight controller enforces on its own.

Parameter meanings are those of PX4 v1.18 (src/modules/commander/
commander_params.yaml, navigator/geofence_params.yaml, rc_update/params.yaml).
A parameter that cannot be read fails its check: an autopilot that is not
PX4, or a PX4 too old to have it, is not one this check can vouch for.

    report = evaluate(params, envelope, "multirotor", health)
    report.passed, report.failures()
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# name -> "int" | "float"
PARAMS: dict[str, str] = {
    "GF_ACTION": "int",
    "GF_MAX_HOR_DIST": "float",
    "GF_MAX_VER_DIST": "float",
    "COM_RC_IN_MODE": "int",
    "NAV_RCL_ACT": "int",
    "COM_RCL_EXCEPT": "int",
    "NAV_DLL_ACT": "int",
    "COM_DLL_EXCEPT": "int",
    "COM_LOW_BAT_ACT": "int",
    "RC_MAP_KILL_SW": "int",
}

GF_ACTIONS = {0: "None", 1: "Warning", 2: "Hold", 3: "Return", 4: "Terminate", 5: "Land"}
LOSS_ACTIONS = {0: "Disabled", 1: "Hold", 2: "Return", 3: "Land", 5: "Terminate", 6: "Disarm",
                7: "Hold (no failsafe)"}
RC_IN_MODES = {0: "RC only", 1: "MAVLink only", 2: "RC or MAVLink with fallback",
               3: "RC or MAVLink keep first", 4: "Disable manual control"}
BAT_ACTIONS = {0: "Warning", 2: "Land", 3: "Return, then land", 4: "Return, then terminate"}
AUTO_MODES_BIT = 1 << 1          # COM_RCL_EXCEPT / COM_DLL_EXCEPT bit 1: "Auto modes"


@dataclass
class Check:
    name: str
    ok: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"check": self.name, "ok": self.ok, "detail": self.detail}


@dataclass
class PreflightReport:
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.ok for c in self.checks)

    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.ok]

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "checks": [c.to_dict() for c in self.checks]}


def _name(table: dict[int, str], value: Any) -> str:
    try:
        return f"{table.get(int(value), 'unknown')} ({int(value)})"
    except (TypeError, ValueError):
        return str(value)


def evaluate(params: dict[str, Any], envelope, vehicle_class: str,
             health: dict[str, Any] | None = None) -> PreflightReport:
    """Judge read-back parameters and PX4 health. Pure; no I/O."""
    rep = PreflightReport()
    add = rep.checks.append
    missing = [p for p in PARAMS if params.get(p) is None]
    for p in missing:
        add(Check(f"read {p}", False, f"could not read {p}: not a PX4 autopilot, or a PX4 "
                                      "version without it; the firmware will not vouch for it"))

    def have(*names: str) -> bool:
        return all(params.get(n) is not None for n in names)

    if have("GF_ACTION"):
        v = int(params["GF_ACTION"])
        add(Check("geofence action", v in (2, 3, 4, 5),
                  f"GF_ACTION is {_name(GF_ACTIONS, v)}; PX4 must act on a breach: "
                  "Hold (2), Return (3), Land (5) or Terminate (4)"))
    radius = float(getattr(envelope, "geofence_radius_m", 0.0) or 0.0)
    if radius <= 0:
        add(Check("envelope fence", False, "the envelope has no geofence radius; a real vehicle needs "
                                           "geofence_radius_m > 0"))
    if have("GF_MAX_HOR_DIST"):
        h = float(params["GF_MAX_HOR_DIST"])
        add(Check("geofence horizontal", h > 0 and h >= radius > 0,
                  f"GF_MAX_HOR_DIST is {h:g} m; it must be on (> 0) and at least the envelope's "
                  f"{radius:g} m radius, so PX4's fence contains the agent's"))
    if vehicle_class == "multirotor" and have("GF_MAX_VER_DIST"):
        v_lim = float(params["GF_MAX_VER_DIST"])
        ceiling = float(getattr(envelope, "max_altitude_m", 0.0) or 0.0)
        add(Check("geofence vertical", v_lim > 0 and v_lim >= ceiling,
                  f"GF_MAX_VER_DIST is {v_lim:g} m; it must be on (> 0) and at least the envelope's "
                  f"{ceiling:g} m ceiling"))
    if have("COM_RC_IN_MODE"):
        v = int(params["COM_RC_IN_MODE"])
        add(Check("pilot input", v not in (1, 4),
                  f"COM_RC_IN_MODE is {_name(RC_IN_MODES, v)}; a pilot must be able to take over "
                  "with a remote control (not 1 MAVLink only, not 4 disabled)"))
    if have("NAV_RCL_ACT"):
        v = int(params["NAV_RCL_ACT"])
        add(Check("remote-control loss action", v in (1, 2, 3, 5, 6),
                  f"NAV_RCL_ACT is {_name(LOSS_ACTIONS, v)}; losing the remote control must trigger a "
                  "failsafe (Hold, Return, Land, Terminate or Disarm), not 7 'no failsafe'"))
    if have("COM_RCL_EXCEPT"):
        v = int(params["COM_RCL_EXCEPT"])
        add(Check("remote-control loss in auto modes", not v & AUTO_MODES_BIT,
                  f"COM_RCL_EXCEPT is {v}; bit 1 (auto modes) must be clear: the firmware flies in "
                  "auto modes, and remote-control loss there must still trigger the failsafe"))
    if have("NAV_DLL_ACT"):
        v = int(params["NAV_DLL_ACT"])
        add(Check("link loss action", v in (1, 2, 3, 5, 6),
                  f"NAV_DLL_ACT is {_name(LOSS_ACTIONS, v)}; losing the link to this computer must "
                  "trigger a failsafe (Hold, Return, Land, Terminate or Disarm)"))
    if have("COM_DLL_EXCEPT"):
        v = int(params["COM_DLL_EXCEPT"])
        add(Check("link loss in auto modes", not v & AUTO_MODES_BIT,
                  f"COM_DLL_EXCEPT is {v}; bit 1 (auto modes) must be clear"))
    if have("COM_LOW_BAT_ACT"):
        v = int(params["COM_LOW_BAT_ACT"])
        add(Check("battery failsafe", v in (2, 3, 4),
                  f"COM_LOW_BAT_ACT is {_name(BAT_ACTIONS, v)}; a low battery must make PX4 return or "
                  "land, not only warn"))
    if have("RC_MAP_KILL_SW"):
        v = int(params["RC_MAP_KILL_SW"])
        add(Check("kill switch", v > 0,
                  f"RC_MAP_KILL_SW is {v}; map the emergency kill switch to a remote-control channel"))
    if health is not None:
        for key, label in (("is_global_position_ok", "global position"),
                           ("is_home_position_ok", "home position"),
                           ("is_armable", "PX4 arming checks")):
            ok = bool(health.get(key))
            add(Check(label, ok, f"{label}: {'ok' if ok else 'not ok (PX4 reports it is not ready)'}"))
    return rep


async def read_params(drone) -> dict[str, Any]:
    """Read PARAMS through MAVSDK. Unreadable -> None. Reads only; never sets."""
    out: dict[str, Any] = {}
    for name, kind in PARAMS.items():
        getter = drone.param.get_param_float if kind == "float" else drone.param.get_param_int
        try:
            out[name] = await getter(name)
        except Exception:
            out[name] = None
    return out


async def read_health(drone, timeout_s: float = 5.0) -> dict[str, Any]:
    import asyncio

    async def first() -> dict[str, Any]:
        async for h in drone.telemetry.health():
            return {k: bool(getattr(h, k, False)) for k in
                    ("is_global_position_ok", "is_home_position_ok", "is_armable")}
        return {}

    try:
        return await asyncio.wait_for(first(), timeout_s)
    except asyncio.TimeoutError:
        return {}
