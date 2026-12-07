"""lidar-obstacles -- a planar lidar paired with obstacle clustering.

Classical geometry, no model file. Reports where things are, not what they
are: for 3D object detection attach your own model (PointPillars and others
are listed as external in the registry).
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if (_REPO / "atlasfw").is_dir() and str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from atlasfw.sdk import Module, ModuleError  # noqa: E402
from atlasfw.sensors import lidar  # noqa: E402
from atlasfw.sensors.device import SensorContext, SensorError  # noqa: E402

mod = Module(
    "lidar-obstacles", requires=["lidar"], binds="lidar",
    description="Planar lidar: distance to obstacles around the vehicle. Bearings are degrees clockwise "
                "from the vehicle's heading (0 ahead, 90 right, -90 left).",
    model={"name": "range clustering (classical)", "format": "builtin", "license": "Apache-2.0"},
)


def _scan() -> lidar.Scan:
    try:
        return lidar.capture(SensorContext.from_env("lidar"))
    except SensorError as exc:
        raise ModuleError(str(exc), code=exc.code) from exc


@mod.tool()
def scan_clearance() -> dict:
    """Nearest return in each 45-degree sector around the vehicle. null means the sector was
    scanned and nothing was within range; a missing sector is outside the sensor's field of view."""
    s = _scan()
    return {"clearance_m": lidar.clearance(s), "range_max_m": s.range_max_m, "source": s.source,
            "simulated": s.simulated}


@mod.tool()
def find_obstacles(max_range_m: float = 30.0) -> dict:
    """Obstacles within `max_range_m`, nearest first: range, bearing and approximate width."""
    s = _scan()
    found = [o for o in lidar.obstacles(s) if o["range_m"] <= float(max_range_m)]
    return {"obstacles": found, "count": len(found), "range_max_m": s.range_max_m, "source": s.source,
            "simulated": s.simulated, "note": "a planar scan sees only its own height"}


if __name__ == "__main__":
    mod.run()
