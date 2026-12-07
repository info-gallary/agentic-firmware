"""mission-tools -- navigation math for the agent, so it never does trigonometry in its head.

Language models are unreliable at coordinate arithmetic. These tools do it
exactly: offset a position by metres, measure distance and bearing, lay out a
survey pattern, and turn a detection's image position into a ground
coordinate. They need no hardware and move nothing; the agent still flies each
waypoint through the vehicle module, where the safety kernel screens it.

Built with atlasfw.sdk -- read this file as an example of writing a module.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if (_REPO / "atlasfw").is_dir() and str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from atlasfw.geo import bearing_deg, destination, haversine_m  # noqa: E402
from atlasfw.sdk import Module, ModuleError  # noqa: E402

MAX_WAYPOINTS = 200

mod = Module(
    "mission-tools", kind="utility",
    description="Exact navigation math: offsets, distance/bearing, survey patterns, image-to-ground "
                "projection. Use these instead of computing coordinates yourself.",
)


def _offset(lat: float, lon: float, north_m: float, east_m: float) -> tuple[float, float]:
    lat2, lon2 = destination(lat, lon, 0.0, north_m)
    return destination(lat2, lon2, 90.0, east_m)


def _rotate(north: float, east: float, heading_deg: float) -> tuple[float, float]:
    """Rotate a pattern laid out heading-up into the world frame."""
    h = math.radians(heading_deg)
    return north * math.cos(h) - east * math.sin(h), north * math.sin(h) + east * math.cos(h)


def _check_coord(lat: float, lon: float) -> None:
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ModuleError(f"({lat}, {lon}) is not a valid coordinate", code="bad_args")


@mod.tool()
def offset_position(latitude: float, longitude: float, north_m: float = 0.0, east_m: float = 0.0) -> dict:
    """The coordinate `north_m` metres north and `east_m` metres east of a point
    (negative values go south/west)."""
    _check_coord(latitude, longitude)
    lat, lon = _offset(latitude, longitude, north_m, east_m)
    return {"latitude": round(lat, 7), "longitude": round(lon, 7)}


@mod.tool()
def distance_bearing(from_latitude: float, from_longitude: float,
                     to_latitude: float, to_longitude: float) -> dict:
    """Ground distance (m) and initial bearing (degrees clockwise from north)
    from one coordinate to another."""
    _check_coord(from_latitude, from_longitude)
    _check_coord(to_latitude, to_longitude)
    return {
        "distance_m": round(haversine_m(from_latitude, from_longitude, to_latitude, to_longitude), 2),
        "bearing_deg": round(bearing_deg(from_latitude, from_longitude, to_latitude, to_longitude), 1),
    }


@mod.tool()
def survey_pattern(center_latitude: float, center_longitude: float, pattern: str = "lawnmower",
                   width_m: float = 100.0, height_m: float = 100.0, spacing_m: float = 20.0,
                   radius_m: float = 30.0, points: int = 12, legs: int = 8,
                   heading_deg: float = 0.0) -> dict:
    """Waypoints for a search or survey around a centre point.

    pattern:
      "lawnmower"        back-and-forth rows covering width_m x height_m, row spacing spacing_m
                         (set spacing to about the camera footprint width: 2*alt*tan(hfov/2))
      "orbit"            `points` waypoints on a circle of radius_m
      "expanding_square" classic search pattern spiralling out from the centre, `legs` legs,
                         track spacing spacing_m -- best when the target is probably near the centre
    heading_deg rotates the pattern (0 = rows run east-west)."""
    _check_coord(center_latitude, center_longitude)
    if spacing_m <= 0 or width_m < 0 or height_m < 0 or radius_m <= 0:
        raise ModuleError("sizes must be positive", code="bad_args")
    offsets: list[tuple[float, float]] = []          # (north, east) before rotation
    if pattern == "lawnmower":
        rows = int(height_m // spacing_m) + 1
        for r in range(rows):
            north = -height_m / 2 + r * spacing_m
            west, east = -width_m / 2, width_m / 2
            offsets += [(north, west), (north, east)] if r % 2 == 0 else [(north, east), (north, west)]
    elif pattern == "orbit":
        n = max(3, int(points))
        offsets = [(radius_m * math.cos(2 * math.pi * k / n), radius_m * math.sin(2 * math.pi * k / n))
                   for k in range(n)]
    elif pattern == "expanding_square":
        north = east = 0.0
        offsets.append((0.0, 0.0))
        directions = [(1, 0), (0, 1), (-1, 0), (0, -1)]          # N, E, S, W
        for leg in range(max(1, int(legs))):
            length = spacing_m * (leg // 2 + 1)
            dn, de = directions[leg % 4]
            north, east = north + dn * length, east + de * length
            offsets.append((north, east))
    else:
        raise ModuleError("pattern must be lawnmower, orbit or expanding_square", code="bad_args")
    if len(offsets) > MAX_WAYPOINTS:
        raise ModuleError(f"{len(offsets)} waypoints exceeds {MAX_WAYPOINTS}; increase spacing_m",
                          code="too_many_waypoints")
    wps = []
    for north, east in offsets:
        n, e = _rotate(north, east, heading_deg)
        lat, lon = _offset(center_latitude, center_longitude, n, e)
        wps.append({"latitude": round(lat, 7), "longitude": round(lon, 7)})
    path = sum(haversine_m(a["latitude"], a["longitude"], b["latitude"], b["longitude"])
               for a, b in zip(wps, wps[1:]))
    return {"pattern": pattern, "count": len(wps), "path_length_m": round(path, 1), "waypoints": wps}


@mod.tool()
def image_point_to_ground(latitude: float, longitude: float, altitude_m: float, heading_deg: float,
                          offset_x: float, offset_y: float, hfov_deg: float,
                          image_width: int = 4, image_height: int = 3) -> dict:
    """Estimate the ground coordinate of something seen by a DOWNWARD-facing camera.

    Pass the vehicle's position, altitude above ground and heading at capture time,
    the detection's center_offset [x, y] (each -1..1, +x right, +y down in the image),
    the camera's horizontal field of view, and the image size (or just its aspect).
    Assumes flat ground, a level vehicle and a nadir camera: treat the answer as an
    estimate (typically a few metres off) and confirm by flying over it."""
    _check_coord(latitude, longitude)
    if altitude_m <= 0:
        raise ModuleError("altitude_m must be above ground", code="bad_args")
    if not (0 < hfov_deg < 179):
        raise ModuleError("hfov_deg must be between 0 and 179", code="bad_args")
    if abs(offset_x) > 1.0001 or abs(offset_y) > 1.0001:
        raise ModuleError("offsets must be within [-1, 1]", code="bad_args")
    half_w = altitude_m * math.tan(math.radians(hfov_deg) / 2)
    half_h = half_w * image_height / max(1, image_width)
    right = offset_x * half_w
    forward = -offset_y * half_h                  # +y is down in the image = behind the vehicle
    north, east = _rotate(forward, right, heading_deg)
    lat, lon = _offset(latitude, longitude, north, east)
    return {"latitude": round(lat, 7), "longitude": round(lon, 7),
            "ground_offset_m": {"north": round(north, 2), "east": round(east, 2)},
            "footprint_m": {"width": round(2 * half_w, 1), "height": round(2 * half_h, 1)},
            "assumptions": "nadir camera, level vehicle, flat ground"}


if __name__ == "__main__":
    mod.run()
