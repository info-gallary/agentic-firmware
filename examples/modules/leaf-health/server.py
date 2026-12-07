"""leaf-health -- example: your own model on the drone's camera, in ~30 lines.

Replace `vegetation_index` with your model (ONNX, PyTorch, anything). The SDK
binds the module to every RGB camera the firmware detects, captures frames
for you (simulated in sim mode, the real camera on hardware), stamps replies
with device id / simulated / latency, and writes the manifest:

    python server.py --manifest        # once, after changing tools
    cp -r . <your atlasfw folder>/modules/leaf-health
    atlasfw plan                       # see it bind
"""
from __future__ import annotations

import numpy as np

from atlasfw.sdk import Module

mod = Module(
    "leaf-health", requires=["rgb-camera"], binds="rgb-camera",
    description="Estimates how much of the camera view is healthy vegetation (excess-green index).",
    model={"name": "excess-green index (classical)", "format": "builtin", "license": "Apache-2.0"},
)


def vegetation_index(bgr: np.ndarray) -> tuple[float, float]:
    """Excess green ExG = 2g - r - b on chromaticity-normalised pixels."""
    img = bgr.astype(np.float32) + 1.0
    total = img.sum(axis=2)
    b, g, r = img[..., 0] / total, img[..., 1] / total, img[..., 2] / total
    exg = 2 * g - r - b
    return float(exg.mean()), float((exg > 0.1).mean())


@mod.tool()
def assess_vegetation(save: bool = False) -> dict:
    """Capture a frame and report the fraction of the view that is green vegetation
    and the mean excess-green index (higher = greener)."""
    frame = mod.capture()
    mean_exg, fraction = vegetation_index(frame.image)
    out = {"vegetation_fraction": round(fraction, 3), "mean_exg": round(mean_exg, 4),
           "frame_id": frame.frame_id}
    if save:
        out["saved_path"] = mod.save_image(frame.image, frame.frame_id)
    return out


if __name__ == "__main__":
    mod.run()
