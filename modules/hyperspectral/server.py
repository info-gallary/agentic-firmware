"""hyperspectral -- a hyperspectral imager paired with spectral analysis, as one MCP module.

Bound per `hyperspectral-camera` device. Real imagers are read from ENVI cubes
in a directory (`envi_dir` address) because vendor drivers are not portable;
the simulator renders cubes from the scenario. Analysis: named or generic
normalised-difference indices, and Spectral Angle Mapper material
classification against a library.

The built-in library is SYNTHETIC (see atlasfw/sensors/hyperspectral.py). For
real material identification set ATLASFW_SPECTRAL_LIBRARY to a measured
library (CSV or JSON). Every classification reply names the library used.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if (_REPO / "atlasfw").is_dir() and str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np  # noqa: E402

from atlasfw.mcp_compat import make_server, serve_stdio  # noqa: E402
from atlasfw.sensors import hyperspectral as hs  # noqa: E402
from atlasfw.sensors.service import SensorService  # noqa: E402

MODULE_NAME = "hyperspectral"
service = SensorService(MODULE_NAME, kind="cube", sim_kind="hyperspectral-camera")

mcp = make_server(
    MODULE_NAME,
    instructions=(
        "Hyperspectral imager. capture_cube reports the cube's size and wavelength range; "
        "spectral_index computes NDVI (vegetation vigour), NDWI (open water), NDRE "
        "(red-edge chlorophyll) or any 'nd:<a_nm>:<b_nm>'; classify_materials reports what "
        "fraction of the scene matches each library material. Check `simulated` and "
        "`library` in every reply."
    ),
)


def _reset() -> None:
    service.reset()


def _library(wavelengths: np.ndarray) -> tuple[dict, str]:
    path = (os.environ.get("ATLASFW_SPECTRAL_LIBRARY") or "").strip()
    if path:
        return hs.load_library(path, wavelengths), path
    return hs.builtin_library(wavelengths), "builtin-synthetic"


@service.guarded
def capture_cube(save: bool = False) -> dict:
    """Capture one hyperspectral cube and report its dimensions, band count,
    wavelength range and mean reflectance. With `save`, writes the cube as ENVI
    (.hdr + .raw) under the run directory for the operator."""
    frame = service.capture()
    out = service.base(frame)
    cube = frame.image
    out.update({
        "lines": int(cube.shape[0]),
        "samples": int(cube.shape[1]),
        "units": frame.units,
        "mean_value": round(float(cube.mean()), 5),
        "has_wavelengths": frame.wavelengths is not None,
    })
    if save:
        hdr = service.context().frames_dir() / f"{frame.frame_id}.hdr"
        out["saved_path"] = str(hs.write_envi(hdr, cube, frame.wavelengths))
    return out


@service.guarded
def spectral_index(index: str = "ndvi", threshold: float | None = None) -> dict:
    """Capture a fresh cube and compute a normalised-difference index over it:
    'ndvi', 'ndwi', 'ndre', or 'nd:<a_nm>:<b_nm>'. Returns mean/min/max and
    percentiles; with `threshold`, also the fraction of pixels above it."""
    frame = service.capture()
    values, used = hs.spectral_index(frame.image, frame.wavelengths, index)
    valid = values[np.isfinite(values)]
    out = service.base(frame)
    out.update({"index": index.lower(), "bands_used_nm": used, "valid_pixels": int(valid.size)})
    if valid.size:
        p10, p50, p90 = np.percentile(valid, [10, 50, 90])
        out.update({
            "mean": round(float(valid.mean()), 4), "min": round(float(valid.min()), 4),
            "max": round(float(valid.max()), 4), "p10": round(float(p10), 4),
            "p50": round(float(p50), 4), "p90": round(float(p90), 4),
        })
        if threshold is not None:
            out["threshold"] = float(threshold)
            out["fraction_above"] = round(float((valid > float(threshold)).mean()), 4)
    return out


@service.guarded
def classify_materials(min_fraction: float = 0.01) -> dict:
    """Capture a fresh cube and classify every pixel by Spectral Angle Mapper
    against the spectral library. Returns materials covering at least
    `min_fraction` of the scene, largest first, plus the unclassified fraction."""
    frame = service.capture()
    if frame.wavelengths is None:
        out = service.fail("band_unavailable",
                           "cube has no wavelength calibration; cannot match a spectral library")
        out.update(frame.describe())
        return out
    library, lib_name = _library(frame.wavelengths)
    max_angle = float(os.environ.get("ATLASFW_SAM_MAX_ANGLE_RAD", "0.10"))
    labels, angles, names = hs.sam_classify(frame.image, library, max_angle_rad=max_angle)
    total = labels.size
    materials = []
    for i, name in enumerate(names):
        mask = labels == i
        count = int(mask.sum())
        if count and count / total >= float(min_fraction):
            materials.append({
                "material": name,
                "fraction": round(count / total, 4),
                "pixels": count,
                "mean_angle_rad": round(float(angles[mask].mean()), 4),
            })
    materials.sort(key=lambda m: -m["fraction"])
    out = service.base(frame)
    out.update({
        "library": lib_name,
        "library_is_synthetic": lib_name == "builtin-synthetic",
        "max_angle_rad": max_angle,
        "materials": materials,
        "unclassified_fraction": round(float((labels == -1).mean()), 4),
    })
    return out


mcp.tool()(capture_cube)
mcp.tool()(spectral_index)
mcp.tool()(classify_materials)


if __name__ == "__main__":
    serve_stdio(mcp)
