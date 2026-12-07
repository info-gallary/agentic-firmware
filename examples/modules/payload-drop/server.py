"""payload-drop -- example: your own hardware as an agent tool, behind the safety screen.

An actuator module declares each action as "advancing" (adds risk: screened,
refusable) or "deescalating" (makes things safer: never refused), with bounds
on its arguments. The SDK checks every call BEFORE your function runs and logs
the decision to this module's own log. In this release actions run only in
simulation (ATLASFW_MODE=sim); see SAFETY.md.

To drive real hardware later, replace `_actuate()` with your driver
(a servo on a GPIO pin, a relay, a MAVLink servo output...).
"""
from __future__ import annotations

from atlasfw.sdk import Module, ModuleError

mod = Module(
    "payload-drop", kind="actuator", requires=["multirotor"],
    description="Releases up to two payloads (e.g. rescue kits) from a latch under the drone.",
)

_state = {"loaded": 2, "locked": True}


def _actuate(command: str) -> None:
    """Your hardware driver goes here. In simulation, nothing to drive."""
    mod.log("actuator_command", command=command, simulated=mod.simulated)


@mod.tool()
def payload_status() -> dict:
    """How many payloads remain and whether the latch is locked."""
    return dict(_state)


@mod.action(verb="advancing")          # unlocking adds risk, so it can be refused
def unlock() -> dict:
    """Unlock the latch so payloads can be released."""
    _actuate("unlock")
    _state["locked"] = False
    return dict(_state)


@mod.action(verb="advancing", bounds={"count": (1, 2)}, requires_approval=True)
def release(count: int = 1) -> dict:
    """Release `count` payloads (1-2) at the current position. The latch must be unlocked.
    Hover low and steady over the drop point first."""
    if _state["locked"]:
        raise ModuleError("latch is locked; call unlock first", code="precondition_not_met")
    if count > _state["loaded"]:
        raise ModuleError(f"only {_state['loaded']} payload(s) left", code="insufficient_payload")
    _actuate(f"release {count}")
    _state["loaded"] -= count
    return {"released": count, **_state}


@mod.action(verb="deescalating")
def lock() -> dict:
    """Lock the latch. Never refused."""
    _actuate("lock")
    _state["locked"] = True
    return dict(_state)


if __name__ == "__main__":
    mod.run()
