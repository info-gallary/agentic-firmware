"""Planar lidar: scan sources and obstacle extraction.

A `Scan` is ranges by BEARING: degrees clockwise from the vehicle's heading
(0 ahead, +90 right, -90 left), the convention the rest of the firmware uses.

Sources, chosen from the bound device's address:
    {"sim": "lidar"}          rays cast against the scenario's targets
    {"gz_topic": ".../scan"}  a Gazebo LaserScan, through the `gz` CLI
    {"scan_file": "path"}     JSON {"ranges": [...], "angle_min_deg", "angle_max_deg",
                              "range_max_m"} written by your own lidar driver
There is no built-in driver for a physical lidar: bridge it through scan_file
or write a module with the SDK.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..sim.world import M_PER_DEG_LAT, Pose, SimWorld, read_pose
from .device import SensorContext, SensorError

SIM_RANGE_M = 40.0
SIM_RAYS = 360
SENSOR_HEIGHT_M = 0.3


@dataclass
class Scan:
    bearings_deg: list[float]
    ranges_m: list[float | None]      # None = no return
    range_max_m: float
    source: str
    simulated: bool
    captured_at: float


def simulate(world: SimWorld, pose: Pose, rays: int = SIM_RAYS, range_max: float = SIM_RANGE_M) -> Scan:
    """Cast horizontal rays at the sensor's height against cylindrical targets."""
    z = max(0.0, pose.rel_alt_m) + SENSOR_HEIGHT_M
    hd = math.radians(pose.heading_deg)
    bodies = []
    for t in world.targets:
        if t.height_m <= z:
            continue                    # the scan plane passes over it
        north = (t.lat - pose.lat) * M_PER_DEG_LAT
        east = (t.lon - pose.lon) * M_PER_DEG_LAT * math.cos(math.radians(pose.lat))
        bodies.append((north * math.cos(hd) + east * math.sin(hd),
                       -north * math.sin(hd) + east * math.cos(hd), t.radius_m))
    bearings, ranges = [], []
    for i in range(rays):
        b = -180.0 + 360.0 * i / rays
        ux, uy = math.cos(math.radians(b)), math.sin(math.radians(b))
        best = None
        for fwd, right, r in bodies:
            along = fwd * ux + right * uy
            off2 = fwd * fwd + right * right - along * along
            if off2 > r * r:
                continue
            hit = along - math.sqrt(max(0.0, r * r - off2))
            if 0.05 < hit <= range_max and (best is None or hit < best):
                best = hit
        bearings.append(b)
        ranges.append(best)
    return Scan(bearings, ranges, range_max, "sim", True, time.time())


def from_laserscan(msg: dict[str, Any], source: str, simulated: bool) -> Scan:
    """gz.msgs.LaserScan JSON: angles are radians counter-clockwise from forward."""
    raw = msg.get("ranges") or []
    n = len(raw)
    if n < 2:
        raise SensorError("laser scan has no ranges", code="bad_frame")
    a0, a1 = float(msg.get("angleMin", -math.pi)), float(msg.get("angleMax", math.pi))
    rmin, rmax = float(msg.get("rangeMin", 0.0)), float(msg.get("rangeMax", 0.0) or 0.0)
    pairs = []
    for i, v in enumerate(raw):
        try:
            r = float(v)                 # protobuf JSON prints inf as "Infinity"
        except (TypeError, ValueError):
            r = math.inf
        ok = math.isfinite(r) and r > rmin and (rmax <= 0 or r < rmax)
        pairs.append((-math.degrees(a0 + (a1 - a0) * i / (n - 1)), r if ok else None))
    pairs.sort(key=lambda p: p[0])
    return Scan([p[0] for p in pairs], [p[1] for p in pairs], rmax, source, simulated, time.time())


def _gz_scan(topic: str, timeout_s: float = 8.0) -> Scan:
    gz = shutil.which("gz")
    if not gz:
        raise SensorError("`gz` is not on PATH", code="dependency_missing")
    try:
        out = subprocess.run([gz, "topic", "-e", "-n", "1", "--json-output", "-t", topic],
                             capture_output=True, text=True, timeout=timeout_s).stdout
    except subprocess.TimeoutExpired as exc:
        raise SensorError(f"no scan on {topic} within {timeout_s:.0f}s", code="no_frame") from exc
    line = next((l for l in out.splitlines() if l.strip().startswith("{")), "")
    if not line:
        raise SensorError(f"no scan message on {topic}", code="no_frame")
    return from_laserscan(json.loads(line), "gazebo", True)


def _file_scan(path: str, simulated: bool) -> Scan:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        ranges = raw["ranges"]
        a0, a1 = float(raw.get("angle_min_deg", -180)), float(raw.get("angle_max_deg", 180))
        rmax = float(raw.get("range_max_m", 0) or 0)
        n = len(ranges)
        bearings = [a0 + (a1 - a0) * i / max(1, n - 1) for i in range(n)]
        vals = [float(r) if isinstance(r, (int, float)) and math.isfinite(r) and r > 0
                and (rmax <= 0 or r < rmax) else None for r in ranges]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SensorError(f"cannot read scan file {path}: {exc}", code="bad_frame") from exc
    return Scan(bearings, vals, rmax, "file", simulated, time.time())


def capture(ctx: SensorContext) -> Scan:
    addr = ctx.device.address if ctx.device else {}
    if "gz_topic" in addr:
        return _gz_scan(addr["gz_topic"])
    if "scan_file" in addr:
        return _file_scan(addr["scan_file"], ctx.simulated)
    if "sim" in addr and ctx.mode == "sim":
        world = SimWorld.load(ctx.world_path)
        return simulate(world, read_pose(ctx.pose_path, world))
    raise SensorError("no lidar source for this device (supported: sim, gz_topic, scan_file)",
                      code="no_source")


def obstacles(scan: Scan, gap_m: float = 1.0, min_points: int = 2, limit: int = 20) -> list[dict[str, Any]]:
    """Group neighbouring returns whose ranges differ by less than `gap_m`; nearest first."""
    pts = [(b, r) for b, r in zip(scan.bearings_deg, scan.ranges_m)]
    if not pts:
        return []
    step = abs(scan.bearings_deg[-1] - scan.bearings_deg[0]) / max(1, len(pts) - 1)
    groups: list[list[tuple[float, float]]] = []
    prev: tuple[float, float] | None = None
    for b, r in pts:
        if r is None:
            prev = None
            continue
        if prev is not None and abs(r - prev[1]) <= gap_m:
            groups[-1].append((b, r))
        else:
            groups.append([(b, r)])
        prev = (b, r)
    # A full circle wraps: the object straight behind is split across the ends.
    full = abs(scan.bearings_deg[-1] - scan.bearings_deg[0]) + step >= 359.0
    if full and len(groups) > 1 and pts[0][1] is not None and pts[-1][1] is not None \
            and abs(pts[0][1] - pts[-1][1]) <= gap_m:
        groups[0] = [(b - 360.0, r) for b, r in groups.pop()] + groups[0]
    out = []
    for g in groups:
        if len(g) < min_points:
            continue
        near = min(g, key=lambda p: p[1])
        mid = (g[0][0] + g[-1][0]) / 2
        mean = sum(r for _, r in g) / len(g)
        out.append({
            "range_m": round(near[1], 2),
            "bearing_deg": round((mid + 180.0) % 360.0 - 180.0, 1),
            "width_m": round(2 * mean * math.tan(math.radians(min(170.0, g[-1][0] - g[0][0] + step) / 2)), 2),
            "points": len(g),
        })
    out.sort(key=lambda o: o["range_m"])
    return out[:limit]


def clearance(scan: Scan) -> dict[str, float | None]:
    """Nearest return in each of eight 45-degree sectors. None = nothing seen there."""
    names = ["ahead", "ahead_right", "right", "behind_right", "behind", "behind_left", "left", "ahead_left"]
    best: dict[str, float | None] = {}
    seen: set[str] = set()
    for b, r in zip(scan.bearings_deg, scan.ranges_m):
        name = names[int(((b + 22.5) % 360.0) // 45.0)]
        seen.add(name)
        if r is not None and (best.get(name) is None or r < best[name]):
            best[name] = round(r, 2)
    # Only report sectors the sensor actually covers: an unscanned sector is
    # unknown, and must not read as clear.
    return {n: best.get(n) for n in names if n in seen}
