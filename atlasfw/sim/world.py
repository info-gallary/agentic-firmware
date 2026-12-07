"""The simulated world shared by simulated vehicles and simulated sensors.

In the real world a camera sees what is below the drone because physics puts
it there. In simulation something has to play that role. With PX4 + Gazebo,
Gazebo does. With the built-in kinematic simulator, this file does: a scenario
lists targets at GPS coordinates, the simulated vehicle publishes its pose to a
small file, and each simulated sensor renders whatever falls inside its field
of view from that pose.

This is the HARDWARE layer, not module-to-module coordination. Modules still
never call each other; they each read the world, exactly as two real sensors
on one airframe each see the same field.

SCENARIO FILE (YAML or JSON)
----------------------------
    home: {lat: 47.397742, lon: 8.545594, alt_m: 488.0}
    targets:
      - {id: fire-1,   kind: fire,       lat: 47.39810, lon: 8.54620, radius_m: 3, temperature_c: 420}
      - {id: person-1, kind: person,     lat: 47.39790, lon: 8.54700, radius_m: 0.6, temperature_c: 36.5}
      - {id: pad,      kind: marker,     lat: 47.39760, lon: 8.54580, radius_m: 1.5, color: orange}
      - {id: field-a,  kind: vegetation, lat: 47.39830, lon: 8.54540, radius_m: 12}

Known kinds and their defaults live in TARGET_DEFAULTS. A target may override
`temperature_c`, `color` (name or [B, G, R]) and `material` (a key into the
hyperspectral library).

POSE FILE (JSON, written atomically by the simulated vehicle)
-------------------------------------------------------------
    {"lat": .., "lon": .., "rel_alt_m": .., "heading_deg": .., "vehicle_class": "multirotor", "t": ..}
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

M_PER_DEG_LAT = 111_320.0

# Defaults per target kind. Temperatures in Celsius; colours BGR (OpenCV order).
TARGET_DEFAULTS: dict[str, dict[str, Any]] = {
    "fire": {"temperature_c": 400.0, "color": (0, 80, 255), "material": "char"},
    "person": {"temperature_c": 36.5, "color": (60, 60, 200), "material": "fabric"},
    "vehicle": {"temperature_c": 55.0, "color": (40, 40, 40), "material": "painted_metal"},
    "animal": {"temperature_c": 38.5, "color": (40, 90, 140), "material": "fur"},
    "marker": {"temperature_c": 25.0, "color": (0, 140, 255), "material": "plastic"},
    "vegetation": {"temperature_c": 18.0, "color": (40, 140, 40), "material": "vegetation"},
    "water": {"temperature_c": 12.0, "color": (140, 80, 20), "material": "water"},
    "soil": {"temperature_c": 24.0, "color": (60, 90, 120), "material": "soil"},
    "plastic": {"temperature_c": 26.0, "color": (230, 230, 230), "material": "plastic"},
}

# Metres above ground. Flat things (markers, water, soil) are invisible to a lidar.
TARGET_HEIGHTS: dict[str, float] = {
    "person": 1.7, "vehicle": 1.6, "animal": 0.9, "fire": 1.5, "vegetation": 0.5,
    "building": 8.0, "tower": 30.0, "tree": 10.0, "rock": 1.0,
}

NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "red": (0, 0, 255), "orange": (0, 140, 255), "yellow": (0, 230, 255),
    "green": (0, 200, 0), "blue": (255, 80, 0), "white": (240, 240, 240),
    "black": (20, 20, 20), "purple": (180, 40, 140),
}

AMBIENT_C = 20.0
GROUND_BGR = (70, 110, 95)


@dataclass
class Target:
    id: str
    kind: str
    lat: float
    lon: float
    radius_m: float = 1.0
    temperature_c: float = AMBIENT_C
    color: tuple[int, int, int] = (128, 128, 128)
    material: str = "soil"
    height_m: float = 0.0          # what a horizontal lidar can hit

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> "Target":
        kind = str(raw.get("kind", "marker"))
        defaults = TARGET_DEFAULTS.get(kind, TARGET_DEFAULTS["marker"])
        color = raw.get("color", defaults["color"])
        if isinstance(color, str):
            color = NAMED_COLORS.get(color.lower(), defaults["color"])
        return Target(
            id=str(raw.get("id", kind)),
            kind=kind,
            lat=float(raw["lat"]),
            lon=float(raw["lon"]),
            radius_m=float(raw.get("radius_m", 1.0)),
            temperature_c=float(raw.get("temperature_c", defaults["temperature_c"])),
            color=tuple(int(c) for c in color),
            material=str(raw.get("material", defaults["material"])),
            height_m=float(raw.get("height_m", TARGET_HEIGHTS.get(kind, 0.0))),
        )


@dataclass
class Pose:
    lat: float
    lon: float
    rel_alt_m: float = 0.0
    heading_deg: float = 0.0
    vehicle_class: str = "multirotor"
    t: float = 0.0


@dataclass
class Sighting:
    """A target as it appears in one sensor frame."""

    target: Target
    px: float          # pixel column of the target centre
    py: float          # pixel row
    radius_px: float
    range_m: float     # ground distance from the vehicle


@dataclass
class SimWorld:
    home_lat: float = 47.397742
    home_lon: float = 8.545594
    home_alt_m: float = 488.0
    targets: list[Target] = field(default_factory=list)

    @staticmethod
    def load(path: str | Path | None) -> "SimWorld":
        if not path:
            return SimWorld()
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml

            raw = yaml.safe_load(text) or {}
        else:
            raw = json.loads(text)
        home = raw.get("home") or {}
        return SimWorld(
            home_lat=float(home.get("lat", 47.397742)),
            home_lon=float(home.get("lon", 8.545594)),
            home_alt_m=float(home.get("alt_m", 488.0)),
            targets=[Target.from_dict(t) for t in raw.get("targets", [])],
        )

    def visible(self, pose: Pose, width: int, height: int,
                hfov_deg: float = 70.0, vfov_deg: float | None = None,
                ground_range_m: float = 25.0) -> list[Sighting]:
        """Targets inside the sensor's field of view from `pose`.

        Airborne (rel_alt > 0.5 m): a nadir camera; the ground footprint is
        alt * tan(fov/2) either side of the vehicle, rotated by heading.
        On the ground: a forward-looking camera; targets within
        `ground_range_m` and the horizontal FOV project onto a horizon strip.
        """
        if vfov_deg is None:
            # Pinhole camera: the half-angles' tangents scale with the sides.
            vfov_deg = math.degrees(2 * math.atan(math.tan(math.radians(hfov_deg) / 2)
                                                  * height / max(1, width)))
        out: list[Sighting] = []
        hd = math.radians(pose.heading_deg)
        for t in self.targets:
            north = (t.lat - pose.lat) * M_PER_DEG_LAT
            east = (t.lon - pose.lon) * M_PER_DEG_LAT * math.cos(math.radians(pose.lat))
            # Rotate into the body frame: forward along heading, right to starboard.
            fwd = north * math.cos(hd) + east * math.sin(hd)
            right = -north * math.sin(hd) + east * math.cos(hd)
            rng = math.hypot(north, east)
            if pose.rel_alt_m > 0.5:
                half_w = pose.rel_alt_m * math.tan(math.radians(hfov_deg) / 2)
                half_h = pose.rel_alt_m * math.tan(math.radians(vfov_deg) / 2)
                if abs(right) > half_w + t.radius_m or abs(fwd) > half_h + t.radius_m:
                    continue
                px = width / 2 + right / half_w * (width / 2)
                py = height / 2 - fwd / half_h * (height / 2)
                r_px = t.radius_m / half_w * (width / 2)
            else:
                if fwd <= 0.3 or rng > ground_range_m:
                    continue
                bearing = math.degrees(math.atan2(right, fwd))
                if abs(bearing) > hfov_deg / 2:
                    continue
                px = width / 2 + bearing / (hfov_deg / 2) * (width / 2)
                py = height * 0.55
                r_px = max(1.0, math.degrees(math.atan2(t.radius_m, fwd)) / hfov_deg * width)
            out.append(Sighting(t, px, py, max(1.0, r_px), rng))
        return out


def write_pose(path: str | Path, pose: Pose) -> None:
    """Atomic write: readers never see a half-written file."""
    p = Path(path)
    tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(json.dumps({
        "lat": pose.lat, "lon": pose.lon, "rel_alt_m": pose.rel_alt_m,
        "heading_deg": pose.heading_deg, "vehicle_class": pose.vehicle_class,
        "t": pose.t or time.time(),
    }).encode("utf-8"))
    os.replace(tmp, p)


def read_pose(path: str | Path | None, world: SimWorld | None = None) -> Pose:
    """The vehicle's last published pose; home on the ground if none yet."""
    world = world or SimWorld()
    if path:
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            return Pose(
                lat=float(raw["lat"]), lon=float(raw["lon"]),
                rel_alt_m=float(raw.get("rel_alt_m", 0.0)),
                heading_deg=float(raw.get("heading_deg", 0.0)),
                vehicle_class=str(raw.get("vehicle_class", "multirotor")),
                t=float(raw.get("t", 0.0)),
            )
        except (OSError, ValueError, KeyError):
            pass
    return Pose(lat=world.home_lat, lon=world.home_lon)
