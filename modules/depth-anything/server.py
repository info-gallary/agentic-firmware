"""depth-anything -- monocular relative depth on an RGB camera (Depth Anything V2 Small).

Registry adapter: not attached at boot; the agent or operator enables it
(`model_enable("depth-anything-v2")`). Needs `pip install "atlas-firmware[hf]"`.
The output is RELATIVE depth. It orders regions near to far; it is not metres,
and the module never pretends otherwise.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if (_REPO / "atlasfw").is_dir() and str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from atlasfw.sdk import Module, ModuleError  # noqa: E402

HF_ID = os.environ.get("ATLASFW_HF_MODEL") or "depth-anything/Depth-Anything-V2-Small-hf"
mod = Module(
    "depth-anything", requires=["rgb-camera"], binds="rgb-camera", auto_attach=False,
    description="Relative depth from one RGB frame: which parts of the view are nearest.",
    model={"name": "Depth Anything V2 Small", "format": "hf",
           "source": "depth-anything/Depth-Anything-V2-Small-hf", "license": "Apache-2.0"},
)
_pipe = None


def _load():
    global _pipe
    if _pipe is None:
        try:
            import torch
            from transformers import pipeline

            _pipe = pipeline("depth-estimation", model=HF_ID, device=0 if torch.cuda.is_available() else -1)
        except Exception as exc:
            raise ModuleError(f"cannot load {HF_ID}: {type(exc).__name__}: {exc}. Install "
                              "'atlas-firmware[hf]' and download the weights, or set ATLASFW_HF_MODEL to a "
                              "local directory", code="model_unavailable") from exc
    return _pipe


@mod.tool()
def estimate_depth() -> dict:
    """Relative nearness over a 3x3 grid of the current view (0 = farthest, 1 = nearest).
    This is an ordering, not a distance in metres."""
    import numpy as np
    from PIL import Image

    pipe = _load()
    frame = mod.capture()
    depth = np.asarray(pipe(Image.fromarray(frame.image[:, :, ::-1].copy()))["predicted_depth"],
                       dtype="float32").squeeze()
    lo, hi = float(depth.min()), float(depth.max())
    near = (depth - lo) / (hi - lo) if hi > lo else depth * 0
    h, w = near.shape
    rows, cols = ("top", "middle", "bottom"), ("left", "centre", "right")
    grid = {f"{r}_{c}": round(float(near[h * i // 3:h * (i + 1) // 3, w * j // 3:w * (j + 1) // 3].mean()), 3)
            for i, r in enumerate(rows) for j, c in enumerate(cols)}
    return {"nearness": grid, "nearest_region": max(grid, key=grid.get), "units": "relative, not metres",
            "frame_id": frame.frame_id, "model": HF_ID, "simulated": frame.simulated}


if __name__ == "__main__":
    mod.run()
