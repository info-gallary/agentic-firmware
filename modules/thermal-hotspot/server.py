"""thermal-hotspot -- a thermal camera paired with hotspot analysis, as one MCP module.

Bound per `thermal-camera` device. Works with radiometric cores (FLIR Lepton
in TLinear mode over a PureThermal board, Boson+ radiometric, the Gazebo
thermal sensor) and with the built-in simulator. For a non-radiometric camera
it still reports relative intensity, flagged `radiometric: false`, and refuses
temperature thresholds rather than inventing temperatures.
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if (_REPO / "atlasfw").is_dir() and str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np  # noqa: E402

from atlasfw.mcp_compat import make_server, serve_stdio  # noqa: E402
from atlasfw.sensors.device import SensorError  # noqa: E402
from atlasfw.sensors.imageio import normalise_u8, save_png  # noqa: E402
from atlasfw.sensors.service import SensorService  # noqa: E402
from atlasfw.sensors.thermal import find_hotspots as _find, thermal_stats, to_celsius  # noqa: E402

MODULE_NAME = "thermal-hotspot"
service = SensorService(MODULE_NAME, kind="thermal", sim_kind="thermal-camera")

mcp = make_server(
    MODULE_NAME,
    instructions=(
        "Thermal camera. capture_thermal reports min/max/mean temperature and the hottest "
        "pixel; find_hotspots returns regions at or above a temperature threshold, hottest "
        "first. Positions are center_offset in [-1, 1] (+x right, +y down in the image). "
        "Check `simulated` and `radiometric` in every reply."
    ),
)


def _reset() -> None:
    service.reset()


def _frame_celsius():
    frame = service.capture()
    details = service.context().details
    temps, radiometric, note = to_celsius(
        frame.image, frame.units,
        kelvin_per_count=details.get("kelvin_per_count"),
        offset_c=details.get("offset_c"),
    )
    return frame, temps, radiometric, note


@service.guarded
def capture_thermal(save: bool = False) -> dict:
    """Capture one thermal frame and report its temperature statistics (Celsius
    when the camera is radiometric) and the hottest pixel. With `save`, writes the
    temperatures (.npy) and a greyscale preview (.png) for the operator."""
    frame, temps, radiometric, note = _frame_celsius()
    out = service.base(frame)
    out.update(thermal_stats(temps, radiometric))
    if note:
        out["note"] = note
    if save:
        d = service.context().frames_dir()
        npy = d / f"{frame.frame_id}.npy"
        np.save(npy, temps)
        out["saved_path"] = str(npy)
        out["preview_path"] = str(save_png(d / f"{frame.frame_id}.png", normalise_u8(temps)))
    return out


@service.guarded
def find_hotspots(threshold_c: float = 50.0, min_area_px: int = 4) -> dict:
    """Capture a fresh thermal frame and return connected regions at or above
    `threshold_c` degrees Celsius with at least `min_area_px` pixels, hottest
    first (at most 20). Each hotspot has centroid, center_offset, area, and
    max/mean temperature."""
    frame, temps, radiometric, note = _frame_celsius()
    if not radiometric:
        raise SensorError(
            "this camera is not radiometric, so a temperature threshold has no meaning "
            f"({note}); use capture_thermal for relative intensity", code="not_radiometric")
    spots = _find(temps, float(threshold_c), int(min_area_px))
    out = service.base(frame)
    out.update({
        "radiometric": True,
        "threshold_c": float(threshold_c),
        "frame_max_c": round(float(temps.max()), 2),
        "hotspots": spots,
        "count": len(spots),
    })
    return out


mcp.tool()(capture_thermal)
mcp.tool()(find_hotspots)


if __name__ == "__main__":
    serve_stdio(mcp)
