"""Minimal image I/O so a capture can be saved for the operator without OpenCV.

Saved images are the audit trail of what a sensor saw. They go to disk under
the run directory; only their path ever enters the agent's context.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def save_png(path: str | Path, image: np.ndarray) -> Path:
    """Write an 8-bit greyscale (HxW) or BGR (HxWx3) array as PNG.

    Uses OpenCV when present; otherwise a small pure-Python encoder.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    img = np.asarray(image)
    if img.dtype != np.uint8:
        raise ValueError("save_png expects uint8 data; normalise first")
    try:
        import cv2

        if cv2.imwrite(str(p), img):
            return p
    except ImportError:
        pass
    if img.ndim == 2:
        color_type, rows = 0, img
    elif img.ndim == 3 and img.shape[2] == 3:
        color_type, rows = 2, img[:, :, ::-1]  # BGR -> RGB
    else:
        raise ValueError(f"unsupported image shape {img.shape}")
    h, w = rows.shape[:2]
    raw = b"".join(b"\x00" + rows[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    p.write_bytes(png)
    return p


def normalise_u8(values: np.ndarray) -> np.ndarray:
    """Stretch any numeric array to 0..255 for viewing."""
    v = np.asarray(values, dtype=np.float64)
    lo, hi = np.nanmin(v), np.nanmax(v)
    if not np.isfinite(lo) or hi - lo < 1e-12:
        return np.zeros(v.shape, dtype=np.uint8)
    return np.clip((v - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def load_image(path: str | Path, unchanged: bool = False) -> np.ndarray:
    """Read an image file. `.npy` needs nothing; other formats need OpenCV."""
    p = Path(path)
    if p.suffix.lower() == ".npy":
        return np.load(p, allow_pickle=False)
    try:
        import cv2
    except ImportError as exc:
        from .device import SensorError

        raise SensorError(
            f"reading {p.suffix} files needs OpenCV (pip install opencv-python-headless); "
            "or supply .npy frames", code="dependency_missing") from exc
    flag = cv2.IMREAD_UNCHANGED if unchanged else cv2.IMREAD_COLOR
    img = cv2.imread(str(p), flag)
    if img is None:
        from .device import SensorError

        raise SensorError(f"could not decode image {p}", code="bad_frame")
    return img
