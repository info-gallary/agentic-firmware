"""rgb-detector -- an RGB camera paired with an object detector, as one MCP module.

Bound per device: the binder starts one instance for each detected
`rgb-camera` and tells it which one through ATLASFW_DEVICE. The detector is
configurable (ATLASFW_DETECTOR / ATLASFW_MODEL_PATH, see
atlasfw/sensors/detectors.py); the default is classical colour segmentation,
which needs no model file.

Replies carry structured findings and frame metadata only. Pixels never enter
the agent's context; `capture_frame` can save an image under the run directory
for the operator, and only its path is returned.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if (_REPO / "atlasfw").is_dir() and str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from atlasfw.mcp_compat import make_server, serve_stdio  # noqa: E402
from atlasfw.sensors.detectors import ColorDetector, Detector, build_detector  # noqa: E402
from atlasfw.sensors.imageio import save_png  # noqa: E402
from atlasfw.sensors.service import SensorService  # noqa: E402

# Reused by `atlasfw attach model` for zero-code detector modules, which run
# this same server under their own name.
MODULE_NAME = os.environ.get("ATLASFW_MODULE_NAME") or "rgb-detector"
service = SensorService(MODULE_NAME, kind="rgb", sim_kind="rgb-camera")
_detector: Detector | None = None

mcp = make_server(
    MODULE_NAME,
    instructions=(
        "Visible-light camera with an object detector. capture_frame takes a picture "
        "(metadata only); detect_objects returns labelled boxes. Box centres are given "
        "as center_offset in [-1, 1]: +x right, +y down in the image; for a downward "
        "camera the image top faces the vehicle's heading. Check `simulated` in every "
        "reply before treating a finding as real."
    ),
)


def _get_detector() -> Detector:
    global _detector
    if _detector is None:
        _detector = build_detector()
    return _detector


def _reset() -> None:
    """Forget cached device and detector (tests, re-configuration)."""
    global _detector
    service.reset()
    _detector = None


@service.guarded
def capture_frame(save: bool = True) -> dict:
    """Capture one frame from this module's camera. Returns frame metadata (id,
    resolution, time) and, if `save` is true, the path of an image saved for the
    operator. Never returns pixels."""
    frame = service.capture()
    out = service.base(frame)
    if save:
        path = service.context().frames_dir() / f"{frame.frame_id}.png"
        out["saved_path"] = str(save_png(path, frame.image))
    return out


@service.guarded
def detect_objects(classes: list[str] | None = None, min_confidence: float = 0.25) -> dict:
    """Capture a fresh frame and detect objects in it. `classes` optionally
    restricts the labels returned (for the colour detector these are colour
    names such as "orange"; for a YOLO model, its class names such as "person").
    Each detection has label, confidence, normalised box and center_offset."""
    detector = _get_detector()
    frame = service.capture()
    started = time.perf_counter()
    detections = detector.detect(frame.image, classes=classes, min_confidence=float(min_confidence))
    out = service.base(frame)
    out.update(detector.describe())
    out["inference_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
    out["detections"] = [d.to_dict() for d in detections]
    out["count"] = len(detections)
    check = out.get("frame_check") or {}
    if check.get("usable") is False:
        out["warning"] = ("this frame cannot show that something is absent: "
                          + "; ".join(check.get("issues") or []))
    if isinstance(detector, ColorDetector):
        _, unknown = detector.resolve_classes(classes)
        if unknown:
            out["unrecognised_classes"] = unknown
            out["note"] = ("the colour detector only knows colour names "
                           "(red, orange, yellow, green, blue, purple, white, black)")
    return out


mcp.tool()(capture_frame)
mcp.tool()(detect_objects)


if __name__ == "__main__":
    serve_stdio(mcp)
