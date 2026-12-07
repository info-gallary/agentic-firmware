"""Thermal frames: counts -> Celsius, statistics, and hotspot finding.

RADIOMETRIC OR NOT
------------------
A radiometric core (FLIR Lepton 3.5 in TLinear mode, Boson+ radiometric, the
Gazebo thermal sensor) reports a temperature per pixel. In TLinear the 16-bit
value is temperature in Kelvin times 100 (resolution 0.01 K), so
C = raw * 0.01 - 273.15. Gain and offset are configurable for cores that use a
different resolution.

A non-radiometric camera (8-bit AGC video) reports relative intensity only.
Treating that as temperature would fabricate numbers, so such frames are
flagged `radiometric: false` and temperature thresholds are refused for them.
"""
from __future__ import annotations

import os

import numpy as np

from .components import center_offset, component_stats, label
from .device import SensorError

ABS_ZERO_C = 273.15
PLAUSIBLE_C = (-80.0, 1500.0)


def to_celsius(image: np.ndarray, units: str, kelvin_per_count: float | None = None,
               offset_c: float | None = None) -> tuple[np.ndarray, bool, str]:
    """Convert a thermal frame to Celsius.

    Returns (temperatures float32, radiometric, note). For non-radiometric
    input the array holds relative intensity and `radiometric` is False.
    """
    if kelvin_per_count is None:
        kelvin_per_count = float(os.environ.get("ATLASFW_THERMAL_GAIN", "0.01"))
    if offset_c is None:
        offset_c = float(os.environ.get("ATLASFW_THERMAL_OFFSET_C", "0"))
    img = np.asarray(image)
    if img.ndim == 3:
        img = img.mean(axis=2)
    if units == "celsius":
        return img.astype(np.float32), True, ""
    if units == "raw" and img.dtype in (np.uint16, np.int32, np.uint32, np.float32, np.float64):
        temps = (img.astype(np.float64) * kelvin_per_count - ABS_ZERO_C + offset_c).astype(np.float32)
        lo, hi = float(temps.min()), float(temps.max())
        if lo < PLAUSIBLE_C[0] or hi > PLAUSIBLE_C[1]:
            return img.astype(np.float32), False, (
                f"converted values {lo:.0f}..{hi:.0f} C are implausible for a radiometric "
                f"frame at {kelvin_per_count} K/count; the camera is probably not in a "
                "radiometric (TLinear) mode -- reporting relative intensity")
        return temps, True, ""
    return img.astype(np.float32), False, (
        "8-bit or AGC thermal video carries relative intensity, not temperature")


def thermal_stats(values: np.ndarray, radiometric: bool) -> dict:
    h, w = values.shape
    iy, ix = np.unravel_index(int(np.argmax(values)), values.shape)
    unit = "temperature_c" if radiometric else "intensity"
    return {
        "radiometric": radiometric,
        "units": "celsius" if radiometric else "relative",
        "min": round(float(values.min()), 2),
        "max": round(float(values.max()), 2),
        "mean": round(float(values.mean()), 2),
        "hottest": {
            "px": [int(ix), int(iy)],
            "center_offset": center_offset(ix, iy, w, h),
            unit: round(float(values[iy, ix]), 2),
        },
    }


def find_hotspots(temps: np.ndarray, threshold_c: float, min_area_px: int = 4,
                  max_results: int = 20) -> list[dict]:
    """Connected regions at or above `threshold_c`, hottest first."""
    if min_area_px < 1:
        raise SensorError("min_area_px must be at least 1", code="bad_args")
    h, w = temps.shape
    labels, n = label(temps >= threshold_c)
    spots = []
    for rec in component_stats(labels, n, values=temps):
        if rec["area_px"] < min_area_px:
            continue
        cx, cy = rec["centroid_px"]
        spots.append({
            "centroid_px": [round(cx, 1), round(cy, 1)],
            "center_offset": center_offset(cx, cy, w, h),
            "area_px": rec["area_px"],
            "area_fraction": round(rec["area_px"] / float(h * w), 5),
            "bbox_px": rec["bbox_px"],
            "max_c": round(rec["max"], 2),
            "mean_c": round(rec["mean"], 2),
        })
    spots.sort(key=lambda s: -s["max_c"])
    return spots[:max_results]
