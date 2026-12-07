"""Hyperspectral cubes: ENVI I/O, spectral indices, and material classification.

ENVI (.hdr + raw binary) is the de-facto open interchange format for
hyperspectral imagers; most push-broom and snapshot cameras can write it, so
reading it is the portable bridge to real hardware while vendor SDK drivers
remain vendor-specific.

THE BUILT-IN SPECTRAL LIBRARY IS SYNTHETIC
------------------------------------------
`BUILTIN_SPECTRA` are analytic curves shaped after well-known physical
features -- the vegetation red edge near 700-720 nm and chlorophyll absorption
at ~670 nm, liquid water's strong NIR absorption, soil's monotonic rise, a
C-H overtone dip near 930 nm for polymers. They are good enough to exercise
indices and classification in simulation. They are NOT measured reference
spectra and must not be used to identify real materials; supply a measured
library (e.g. exported from the USGS Spectral Library) with `load_library`.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .device import SensorError

# ENVI data type codes -> numpy dtypes (byte order applied separately).
ENVI_DTYPES: dict[int, np.dtype] = {
    1: np.dtype(np.uint8),
    2: np.dtype(np.int16),
    3: np.dtype(np.int32),
    4: np.dtype(np.float32),
    5: np.dtype(np.float64),
    12: np.dtype(np.uint16),
    13: np.dtype(np.uint32),
    14: np.dtype(np.int64),
    15: np.dtype(np.uint64),
}
DTYPE_TO_ENVI = {v: k for k, v in ENVI_DTYPES.items()}
DATA_SUFFIXES = ("", ".raw", ".img", ".dat", ".bsq", ".bil", ".bip", ".bin")


# -- ENVI header -------------------------------------------------------------
def parse_envi_header(path: str | Path) -> dict[str, Any]:
    """Parse an ENVI .hdr into a dict. Brace values may span lines."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    if not lines or not lines[0].strip().upper().startswith("ENVI"):
        raise SensorError(f"{path} is not an ENVI header (first line must be 'ENVI')",
                          code="bad_frame")
    header: dict[str, Any] = {}
    body = "\n".join(lines[1:])
    i = 0
    pattern = re.compile(r"\s*([^=\n]+?)\s*=\s*", re.M)
    while i < len(body):
        m = pattern.match(body, i)
        if not m:
            nl = body.find("\n", i)
            if nl == -1:
                break
            i = nl + 1
            continue
        key = m.group(1).strip().lower()
        i = m.end()
        if i < len(body) and body[i] == "{":
            end = body.find("}", i)
            if end == -1:
                raise SensorError(f"{path}: unterminated '{{' for {key!r}", code="bad_frame")
            value: Any = [v.strip() for v in body[i + 1:end].replace("\n", " ").split(",")
                          if v.strip()]
            i = end + 1
        else:
            nl = body.find("\n", i)
            nl = len(body) if nl == -1 else nl
            value = body[i:nl].strip()
            i = nl + 1
        header[key] = value
    for k in ("samples", "lines", "bands"):
        if k not in header:
            raise SensorError(f"{path}: header lacks required '{k}'", code="bad_frame")
    return header


def _wavelengths_nm(header: dict[str, Any]) -> np.ndarray | None:
    wl = header.get("wavelength")
    if not wl:
        return None
    arr = np.array([float(x) for x in wl], dtype=np.float64)
    units = str(header.get("wavelength units", "")).lower()
    if units.startswith("micro") or units in ("um", "µm") or (not units and arr.max() < 50):
        arr = arr * 1000.0
    return arr


def read_envi(hdr_path: str | Path) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Read an ENVI cube. Returns (cube lines x samples x bands float32, wavelengths nm, header)."""
    hdr = Path(hdr_path)
    header = parse_envi_header(hdr)
    samples, lines, bands = (int(header["samples"]), int(header["lines"]), int(header["bands"]))
    dcode = int(header.get("data type", 4))
    if dcode not in ENVI_DTYPES:
        raise SensorError(f"{hdr}: unsupported ENVI data type {dcode}", code="bad_frame")
    dtype = ENVI_DTYPES[dcode].newbyteorder(">" if int(header.get("byte order", 0)) == 1 else "<")
    offset = int(header.get("header offset", 0))
    interleave = str(header.get("interleave", "bsq")).strip().lower()

    stem = hdr.with_suffix("")
    data_path = None
    for suffix in DATA_SUFFIXES:
        cand = Path(str(stem) + suffix)
        if cand.is_file() and cand != hdr:
            data_path = cand
            break
    if data_path is None:
        raise SensorError(f"{hdr}: no data file next to the header (tried {stem}.raw/.img/...)",
                          code="bad_frame")

    count = samples * lines * bands
    data = np.fromfile(data_path, dtype=dtype, count=count, offset=offset)
    if data.size != count:
        raise SensorError(f"{data_path}: expected {count} values, found {data.size}",
                          code="bad_frame")
    if interleave == "bsq":
        cube = data.reshape(bands, lines, samples).transpose(1, 2, 0)
    elif interleave == "bil":
        cube = data.reshape(lines, bands, samples).transpose(0, 2, 1)
    elif interleave == "bip":
        cube = data.reshape(lines, samples, bands)
    else:
        raise SensorError(f"{hdr}: unknown interleave {interleave!r}", code="bad_frame")
    cube = cube.astype(np.float32)
    scale = header.get("reflectance scale factor")
    if scale:
        try:
            cube = cube / float(scale)
        except ValueError:
            pass
    return np.ascontiguousarray(cube), _wavelengths_nm(header), header


def write_envi(hdr_path: str | Path, cube: np.ndarray, wavelengths: np.ndarray | None = None,
               interleave: str = "bsq", dtype: Any = np.float32, byte_order: int = 0) -> Path:
    """Write a lines x samples x bands cube as ENVI (.hdr + .raw)."""
    hdr = Path(hdr_path)
    if hdr.suffix.lower() != ".hdr":
        hdr = hdr.with_suffix(".hdr")
    hdr.parent.mkdir(parents=True, exist_ok=True)
    cube = np.asarray(cube)
    if cube.ndim != 3:
        raise ValueError("cube must be lines x samples x bands")
    lines, samples, bands = cube.shape
    dt = np.dtype(dtype)
    if dt not in DTYPE_TO_ENVI:
        raise ValueError(f"dtype {dt} has no ENVI code")
    if interleave == "bsq":
        arranged = cube.transpose(2, 0, 1)
    elif interleave == "bil":
        arranged = cube.transpose(0, 2, 1)
    elif interleave == "bip":
        arranged = cube
    else:
        raise ValueError(f"unknown interleave {interleave!r}")
    out_dtype = dt.newbyteorder(">" if byte_order == 1 else "<")
    np.ascontiguousarray(arranged).astype(out_dtype).tofile(hdr.with_suffix(".raw"))
    text = [
        "ENVI",
        "description = {written by atlasfw}",
        f"samples = {samples}",
        f"lines = {lines}",
        f"bands = {bands}",
        "header offset = 0",
        "file type = ENVI Standard",
        f"data type = {DTYPE_TO_ENVI[dt]}",
        f"interleave = {interleave}",
        f"byte order = {byte_order}",
    ]
    if wavelengths is not None:
        text.append("wavelength units = Nanometers")
        text.append("wavelength = {" + ", ".join(f"{w:.2f}" for w in wavelengths) + "}")
    hdr.write_bytes(("\n".join(text) + "\n").encode("utf-8"))
    return hdr


# -- bands and indices -------------------------------------------------------
INDICES: dict[str, tuple[float, float]] = {
    # name: (a_nm, b_nm) for (a - b) / (a + b)
    "ndvi": (800.0, 670.0),   # vegetation vigour
    "ndwi": (560.0, 860.0),   # open water (McFeeters)
    "ndre": (790.0, 720.0),   # red-edge chlorophyll, less saturating than NDVI
}


def band_index(wavelengths: np.ndarray | None, nm: float, tolerance_nm: float = 25.0) -> int:
    if wavelengths is None or len(wavelengths) == 0:
        raise SensorError("cube has no wavelength calibration; cannot select bands by wavelength",
                          code="band_unavailable")
    idx = int(np.argmin(np.abs(np.asarray(wavelengths) - nm)))
    if abs(float(wavelengths[idx]) - nm) > tolerance_nm:
        raise SensorError(
            f"no band within {tolerance_nm:.0f} nm of {nm:.0f} nm (sensor covers "
            f"{float(np.min(wavelengths)):.0f}-{float(np.max(wavelengths)):.0f} nm)",
            code="band_unavailable")
    return idx


def normalized_difference(cube: np.ndarray, wavelengths: np.ndarray | None,
                          a_nm: float, b_nm: float) -> tuple[np.ndarray, dict[str, float]]:
    ia, ib = band_index(wavelengths, a_nm), band_index(wavelengths, b_nm)
    a = cube[:, :, ia].astype(np.float64)
    b = cube[:, :, ib].astype(np.float64)
    denom = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        nd = np.where(np.abs(denom) > 1e-9, (a - b) / denom, np.nan)
    used = {"a_nm": float(wavelengths[ia]), "b_nm": float(wavelengths[ib])}
    return nd, used


def spectral_index(cube: np.ndarray, wavelengths: np.ndarray | None,
                   index: str) -> tuple[np.ndarray, dict[str, float]]:
    """Named index (ndvi/ndwi/ndre) or generic 'nd:<a_nm>:<b_nm>'."""
    key = index.strip().lower()
    if key in INDICES:
        return normalized_difference(cube, wavelengths, *INDICES[key])
    if key.startswith("nd:"):
        try:
            _, a, b = key.split(":")
            return normalized_difference(cube, wavelengths, float(a), float(b))
        except ValueError as exc:
            raise SensorError(f"generic index must look like 'nd:800:670', got {index!r}",
                              code="bad_args") from exc
    raise SensorError(f"unknown index {index!r}; use one of {sorted(INDICES)} or 'nd:<a>:<b>'",
                      code="bad_args")


# -- spectral library ----------------------------------------------------------
def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _g(x: np.ndarray, mu: float, s: float) -> np.ndarray:
    return np.exp(-(((x - mu) / s) ** 2))


def _t(x: np.ndarray) -> np.ndarray:
    return np.clip((x - 400.0) / 600.0, 0.0, None)


# Synthetic, physically shaped reflectance curves (0..1). See module docstring.
BUILTIN_SPECTRA: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "vegetation": lambda l: (0.03 + 0.07 * _g(l, 550, 35) - 0.015 * _g(l, 670, 20)
                             + 0.47 * _sig((l - 715) / 12) * (1 - 0.08 * _g(l, 970, 25))),
    "dry_vegetation": lambda l: (0.05 + 0.12 * _g(l, 610, 50) - 0.03 * _g(l, 675, 18)
                                 + 0.22 * _sig((l - 712) / 20)),
    "soil": lambda l: 0.07 + 0.26 * _t(l) ** 0.8,
    "water": lambda l: 0.004 + 0.06 * np.exp(-(l - 400) / 140),
    "plastic": lambda l: 0.50 + 0.28 * _sig((l - 470) / 25) - 0.30 * _g(l, 930, 25),
    "painted_metal": lambda l: 0.05 + 0.10 * _g(l, 470, 45) + 0.02 * _t(l),
    "char": lambda l: 0.03 + 0.006 * _t(l),
    "fabric": lambda l: 0.08 + 0.50 * _sig((l - 610) / 18),
    "fur": lambda l: 0.03 + 0.34 * _t(l) ** 1.8,
}


def default_wavelengths(bands: int = 100, start_nm: float = 400.0, end_nm: float = 1000.0) -> np.ndarray:
    return np.linspace(start_nm, end_nm, int(bands))


def builtin_library(wavelengths: np.ndarray) -> dict[str, np.ndarray]:
    wl = np.asarray(wavelengths, dtype=np.float64)
    return {name: np.clip(fn(wl), 0.0, 1.0).astype(np.float32) for name, fn in BUILTIN_SPECTRA.items()}


def material_spectrum(name: str, wavelengths: np.ndarray) -> np.ndarray:
    fn = BUILTIN_SPECTRA.get(name, BUILTIN_SPECTRA["soil"])
    return np.clip(fn(np.asarray(wavelengths, dtype=np.float64)), 0.0, 1.0).astype(np.float32)


def load_library(path: str | Path, wavelengths: np.ndarray) -> dict[str, np.ndarray]:
    """Load a measured library and resample it onto the sensor's wavelengths.

    CSV:  header `wavelength_nm,<material>,<material>,...`, one row per wavelength.
    JSON: {"wavelengths": [...], "materials": {"<name>": [...], ...}}
    """
    p = Path(path)
    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        src_wl = np.asarray(raw["wavelengths"], dtype=np.float64)
        mats = {k: np.asarray(v, dtype=np.float64) for k, v in raw["materials"].items()}
    else:
        with p.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        if len(rows) < 3:
            raise SensorError(f"{p}: library needs a header and at least two rows", code="bad_config")
        names = [h.strip() for h in rows[0][1:]]
        data = np.array([[float(c) for c in r] for r in rows[1:] if r], dtype=np.float64)
        src_wl = data[:, 0]
        mats = {n: data[:, i + 1] for i, n in enumerate(names)}
    order = np.argsort(src_wl)
    wl = np.asarray(wavelengths, dtype=np.float64)
    return {k: np.interp(wl, src_wl[order], v[order]).astype(np.float32) for k, v in mats.items()}


def sam_classify(cube: np.ndarray, library: dict[str, np.ndarray],
                 max_angle_rad: float = 0.10) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Spectral Angle Mapper.

    Each pixel is assigned the library material with the smallest spectral
    angle, or -1 (unclassified) if even the best match exceeds `max_angle_rad`.
    SAM ignores overall brightness, so shading does not change the class.
    Returns (labels HxW int, angles HxW float, material names).
    """
    if not library:
        raise SensorError("spectral library is empty", code="bad_config")
    names = list(library)
    ref = np.stack([library[n] for n in names]).astype(np.float64)        # M x B
    if ref.shape[1] != cube.shape[2]:
        raise SensorError(f"library has {ref.shape[1]} bands, cube has {cube.shape[2]}",
                          code="bad_config")
    pix = cube.reshape(-1, cube.shape[2]).astype(np.float64)               # N x B
    pn = np.linalg.norm(pix, axis=1, keepdims=True)
    rn = np.linalg.norm(ref, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos = (pix @ ref.T) / (pn * rn.T)
    cos = np.clip(np.nan_to_num(cos, nan=-1.0), -1.0, 1.0)
    angles = np.arccos(cos)                                                # N x M
    best = np.argmin(angles, axis=1)
    best_angle = angles[np.arange(angles.shape[0]), best]
    labels = np.where(best_angle <= max_angle_rad, best, -1)
    h, w = cube.shape[:2]
    return labels.reshape(h, w), best_angle.reshape(h, w), names
