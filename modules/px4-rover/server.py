"""px4-rover -- MCP server for a PX4 ground rover (or the kinematic sim).

Same mediation path as px4-multicopter. A rover has no altitude, takeoff or
landing, so the kernel's altitude checks never fire; geofence, speed, battery
and mission-time limits apply unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlasfw.mcp_compat import make_server, serve_stdio  # noqa: E402
from atlasfw.vehicle.service import VehicleService  # noqa: E402

MODULE = "px4-rover"
svc = VehicleService(MODULE, "ground-rover")
mcp = make_server(MODULE, instructions=(
    "Control for one ground rover. Commands are screened by a safety kernel outside your "
    "control: a refused command returns ok=false with denied_by='safety_kernel'. stop and "
    "rtl are never refused."
))


@mcp.tool()
async def get_telemetry() -> dict:
    """Current rover state: position, heading, speed, battery, mode, and any active
    safety advisories."""
    return await svc.telemetry_payload()


@mcp.tool()
async def arm() -> dict:
    """Arm the rover. Required before driving."""
    return await svc.actuate("arm", {}, lambda b: b.arm())


@mcp.tool()
async def drive_to(latitude: float, longitude: float, speed_mps: float | None = None) -> dict:
    """Drive to a GPS coordinate and stop there. Blocks until arrival. Optional
    `speed_mps` caps speed. The rover must be armed."""
    args = {"latitude": latitude, "longitude": longitude}
    if speed_mps is not None:
        args["speed_mps"] = speed_mps
    return await svc.actuate("drive_to", args, lambda b: b.drive_to(
        float(latitude), float(longitude), float(speed_mps) if speed_mps is not None else None))


@mcp.tool()
async def stop() -> dict:
    """Stop and hold position. Never refused."""
    return await svc.actuate("stop", {}, lambda b: b.hold())


@mcp.tool()
async def rtl() -> dict:
    """Drive back to the launch point. Never refused."""
    return await svc.actuate("rtl", {}, lambda b: b.rtl())


if __name__ == "__main__":
    serve_stdio(mcp)
