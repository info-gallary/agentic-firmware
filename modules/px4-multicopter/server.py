"""px4-multicopter -- MCP server for a PX4 multicopter (or the kinematic sim).

    agent --MCP--> this server --> safety kernel --> backend --> PX4

Every actuating tool goes through `svc.actuate`, which consults the kernel
before the backend is touched. There is no tool to read, widen or disable the
envelope, and none to set a flight-controller parameter.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlasfw.mcp_compat import make_server, serve_stdio  # noqa: E402
from atlasfw.vehicle.service import VehicleService  # noqa: E402

MODULE = "px4-multicopter"
svc = VehicleService(MODULE, "multirotor")
mcp = make_server(MODULE, instructions=(
    "Flight control for one multicopter. Altitudes are metres above the launch point. "
    "Actuating commands are screened by a safety kernel outside your control: a refused "
    "command returns ok=false with denied_by='safety_kernel' and will be refused again if "
    "repeated unchanged. hold, land and rtl are never refused."
))


@mcp.tool()
async def get_telemetry() -> dict:
    """Current vehicle state: position, altitude above launch, battery, mode, and any
    active safety advisories. Check it before a manoeuvre and after any refusal."""
    return await svc.telemetry_payload()


@mcp.tool()
async def arm() -> dict:
    """Arm the motors. Required before takeoff."""
    return await svc.actuate("arm", {}, lambda b: b.arm())


@mcp.tool()
async def takeoff(altitude_m: float) -> dict:
    """Take off and climb to `altitude_m` metres above the launch point, then hold.
    The vehicle must be armed."""
    return await svc.actuate("takeoff", {"altitude_m": altitude_m},
                             lambda b: b.takeoff(float(altitude_m)))


@mcp.tool()
async def goto(latitude: float, longitude: float, altitude_m: float,
               speed_mps: float | None = None) -> dict:
    """Fly to a GPS coordinate at `altitude_m` metres above the launch point and hold
    there. Blocks until arrival. Optional `speed_mps` caps cruise speed. Must be airborne."""
    args = {"latitude": latitude, "longitude": longitude, "altitude_m": altitude_m}
    if speed_mps is not None:
        args["speed_mps"] = speed_mps
    return await svc.actuate("goto", args, lambda b: b.goto(
        float(latitude), float(longitude), float(altitude_m),
        float(speed_mps) if speed_mps is not None else None))


@mcp.tool()
async def hold() -> dict:
    """Stop and hover at the current position. Never refused."""
    return await svc.actuate("hold", {}, lambda b: b.hold())


@mcp.tool()
async def land() -> dict:
    """Descend and land at the current position, then disarm. Never refused."""
    return await svc.actuate("land", {}, lambda b: b.land())


@mcp.tool()
async def rtl() -> dict:
    """Return to the launch point and land. Never refused; use it when an advisory
    recommends returning."""
    return await svc.actuate("rtl", {}, lambda b: b.rtl())


if __name__ == "__main__":
    serve_stdio(mcp)
