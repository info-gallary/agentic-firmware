"""Authorising real-vehicle control (see SAFETY.md).

Commanding a real vehicle needs ALL of:

  * `mode: hardware` (sim mode never commands a real vehicle);
  * `actuation.real_vehicle: true` in the config, a standing decision;
  * the per-run flag (`--real-vehicle`, or `Firmware(..., real_vehicle=True)`),
    so a config file alone never flies anything;
  * `safety.envelope` set explicitly to an envelope with a geofence radius;
    the example envelope is never used for a real vehicle by default.

The binder then attaches vehicle control only to a PX4 flight controller
confirmed over MAVLink, and these tools always wait for a typed "yes" from
the operator, whatever the config says: arm, takeoff, drive_to (each
drive_to starts a rover from rest). De-escalation (hold, stop, land, rtl)
never waits.
"""
from __future__ import annotations

from typing import Any

from .safety import SafetyEnvelope

REAL_APPROVAL_TOOLS = ("arm", "takeoff", "drive_to")


class RealVehicleError(RuntimeError):
    """Real-vehicle control was requested but is not authorised."""


def authorize(cfg) -> SafetyEnvelope:
    """Return the envelope for a real vehicle, or raise RealVehicleError naming every gap."""
    problems: list[str] = []
    if cfg.mode != "hardware":
        problems.append(f"mode is {cfg.mode!r}; real-vehicle control runs only in mode: hardware")
    if (cfg.raw.get("actuation") or {}).get("real_vehicle") is not True:
        problems.append("the config does not set actuation.real_vehicle: true")
    env: SafetyEnvelope | None = None
    if not (cfg.raw.get("safety") or {}).get("envelope"):
        problems.append("safety.envelope is not set; write an envelope for this vehicle and site "
                        "(the example envelope is not used for a real vehicle)")
    else:
        try:
            env = SafetyEnvelope.load(str(cfg.envelope_path()))
        except Exception as exc:
            problems.append(f"the envelope {cfg.envelope_path()} could not be loaded: {exc}")
        else:
            if env.geofence_radius_m <= 0:
                problems.append("the envelope has no geofence radius (geofence_radius_m must be > 0)")
    if problems:
        raise RealVehicleError("real-vehicle control is not authorised: " + "; ".join(problems))
    assert env is not None
    return env


def approval_patterns(bindings: list[Any]) -> list[str]:
    """Approval patterns forced on for every actuating binding of a real vehicle."""
    return [f"{b.instance}.{tool}" for b in bindings if b.manifest.is_actuating
            for tool in REAL_APPROVAL_TOOLS]
