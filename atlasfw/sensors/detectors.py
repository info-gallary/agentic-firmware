"""Object detectors for RGB frames -- the "model" half of rgb-detector.

Backends, chosen by ATLASFW_DETECTOR (default: inferred from ATLASFW_MODEL_PATH):

  color        Classical HSV colour segmentation. A real algorithm with no model
               file: finds blobs of named colours (orange landing markers, hi-vis
               clothing). Its `confidence` is the blob's fill ratio within its
               bounding box -- a shape score, NOT a calibrated probability.
  onnx         A YOLO-family ONNX export run with onnxruntime. Handles the
               YOLOv8/11 (1, 4+nc, N), YOLOv5 (1, N, 5+nc) and end-to-end
               (1, N, 6) output layouts. Class names come from the model's
               metadata or ATLASFW_MODEL_NAMES (txt one-per-line, json or yaml).
  ultralytics  The `ultralytics` package with a local .pt file. Note its AGPL-3.0
               licence before distributing a product that bundles it.

An unavailable backend raises DetectorUnavailable (code `model_unavailable`).
Nothing here ever returns a detection it did not compute.
"""
from __future__ import annotations

import ast
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .components import center_offset, component_stats, label
from .device import SensorError


class DetectorUnavailable(SensorError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="model_unavailable")


@dataclass
class Detection:
    label: str
    confidence: float
    box_norm: list[float]        # x1, y1, x2, y2 in 0..1
    center_offset: list[float]   # see components.center_offset
    area_px: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "box_norm": [round(float(v), 4) for v in self.box_norm],
            "center_offset": self.center_offset,
            "area_px": int(self.area_px),
        }


class Detector:
    name = "abstract"
    model = ""
    confidence_kind = "probability"

    def detect(self, image: np.ndarray, classes: list[str] | None = None,
               min_confidence: float = 0.25) -> list[Detection]:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        return {"detector": self.name, "model": self.model, "confidence_kind": self.confidence_kind}


# -- colour segmentation --------------------------------------------------------
# OpenCV HSV convention: H 0..180, S and V 0..255.
COLOR_RANGES: dict[str, dict[str, Any]] = {
    "red": {"h": [(0, 7), (170, 180)], "s_min": 110, "v_min": 70},
    "orange": {"h": [(8, 21)], "s_min": 110, "v_min": 90},
    "yellow": {"h": [(22, 34)], "s_min": 110, "v_min": 90},
    "green": {"h": [(35, 85)], "s_min": 110, "v_min": 50},
    "blue": {"h": [(95, 130)], "s_min": 110, "v_min": 50},
    "purple": {"h": [(131, 165)], "s_min": 90, "v_min": 50},
    "white": {"s_max": 40, "v_min": 200},
    "black": {"s_max": 80, "v_max": 50},
}
DEFAULT_COLORS = ("red", "orange", "yellow", "green", "blue", "purple", "white")


def bgr_to_hsv(image: np.ndarray) -> np.ndarray:
    try:
        import cv2

        return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    except ImportError:
        pass
    img = image.astype(np.float32)
    b, g, r = img[..., 0], img[..., 1], img[..., 2]
    v = img.max(axis=2)
    mn = img.min(axis=2)
    delta = v - mn
    s = np.where(v > 0, delta / np.maximum(v, 1e-6) * 255.0, 0.0)
    safe = np.maximum(delta, 1e-6)
    h = np.where(v == r, 60.0 * (g - b) / safe,
                 np.where(v == g, 120.0 + 60.0 * (b - r) / safe, 240.0 + 60.0 * (r - g) / safe))
    h = np.where(delta > 0, np.mod(h, 360.0), 0.0) / 2.0
    return np.stack([np.round(h), np.round(s), np.round(v)], axis=2).astype(np.uint8)


def color_mask(hsv: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    mask = np.ones(h.shape, dtype=bool)
    if "h" in spec:
        hm = np.zeros(h.shape, dtype=bool)
        for lo, hi in spec["h"]:
            hm |= (h >= lo) & (h <= hi)
        mask &= hm
    if "s_min" in spec:
        mask &= s >= spec["s_min"]
    if "s_max" in spec:
        mask &= s <= spec["s_max"]
    if "v_min" in spec:
        mask &= v >= spec["v_min"]
    if "v_max" in spec:
        mask &= v <= spec["v_max"]
    return mask


class ColorDetector(Detector):
    name = "color"
    model = "builtin hsv colour segmentation"
    confidence_kind = "segmentation_fill_ratio"

    def __init__(self, min_area_px: int = 12, max_area_frac: float = 0.25) -> None:
        self.min_area_px = int(min_area_px)
        # A colour region covering a large share of the frame is background
        # (ground, sky, a field), not an object. Without this cap the pale
        # ground plane of a Gazebo world was reported as one "white" object
        # at every waypoint of a live PX4 run.
        self.max_area_frac = float(max_area_frac)

    def resolve_classes(self, classes: list[str] | None) -> tuple[list[str], list[str]]:
        """Map requested classes to colour names; return (colours, unrecognised)."""
        if not classes:
            return list(DEFAULT_COLORS), []
        colours, unknown = [], []
        for c in classes:
            key = str(c).strip().lower()
            hit = next((name for name in COLOR_RANGES if name in key), None)
            if hit is None:
                unknown.append(str(c))
            elif hit not in colours:
                colours.append(hit)
        return colours, unknown

    def detect(self, image: np.ndarray, classes: list[str] | None = None,
               min_confidence: float = 0.25) -> list[Detection]:
        colours, _ = self.resolve_classes(classes)
        hsv = bgr_to_hsv(image)
        h, w = image.shape[:2]
        out: list[Detection] = []
        for name in colours:
            labels, n = label(color_mask(hsv, COLOR_RANGES[name]))
            for rec in component_stats(labels, n):
                if rec["area_px"] < self.min_area_px or rec["area_px"] > self.max_area_frac * h * w:
                    continue
                x0, y0, x1, y1 = rec["bbox_px"]
                fill = rec["area_px"] / float((x1 - x0 + 1) * (y1 - y0 + 1))
                if fill < min_confidence:
                    continue
                cx, cy = rec["centroid_px"]
                out.append(Detection(
                    label=name, confidence=fill,
                    box_norm=[x0 / w, y0 / h, (x1 + 1) / w, (y1 + 1) / h],
                    center_offset=center_offset(cx, cy, w, h), area_px=rec["area_px"]))
        out.sort(key=lambda d: -d.area_px)
        return out


# -- YOLO via onnxruntime -------------------------------------------------------
def load_names(path: str | os.PathLike | None) -> list[str] | None:
    if not path:
        return None
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        raw = json.loads(text)
    elif p.suffix.lower() in (".yaml", ".yml"):
        import yaml

        raw = yaml.safe_load(text)
        raw = raw.get("names", raw) if isinstance(raw, dict) else raw
    else:
        return [ln.strip() for ln in text.splitlines() if ln.strip()]
    if isinstance(raw, dict):
        return [str(raw[k]) for k in sorted(raw, key=lambda k: int(k))]
    return [str(x) for x in raw]


def letterbox(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize keeping aspect ratio, pad to `size` (h, w) with grey 114."""
    th, tw = size
    h, w = image.shape[:2]
    scale = min(th / h, tw / w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    try:
        import cv2

        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        ys = (np.arange(nh) / scale).astype(int).clip(0, h - 1)
        xs = (np.arange(nw) / scale).astype(int).clip(0, w - 1)
        resized = image[ys][:, xs]
    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    top, left = (th - nh) // 2, (tw - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, scale, (left, top)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> list[int]:
    """Greedy non-maximum suppression. boxes: N x 4 (x1, y1, x2, y2)."""
    order = np.argsort(-scores)
    keep: list[int] = []
    areas = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


def decode_yolo(output: np.ndarray, num_classes: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw YOLO output -> (boxes xyxy in network pixels, scores, class ids)."""
    out = np.asarray(output, dtype=np.float32)
    if out.ndim == 3:
        out = out[0]
    if out.ndim != 2:
        raise SensorError(f"unexpected YOLO output shape {output.shape}", code="model_error")
    rows, cols = out.shape
    # End-to-end exports (NMS inside the model): N x 6 = x1, y1, x2, y2, score, class.
    if cols == 6 and (num_classes is None or num_classes + 4 != 6):
        return out[:, :4], out[:, 4], out[:, 5].astype(int)
    # Channels-first YOLOv8/11: (4 + nc) x N. Transpose to N x (4 + nc).
    if num_classes is not None and rows == 4 + num_classes:
        out = out.T
    elif num_classes is None and rows < cols:
        out = out.T
    nc_v8 = out.shape[1] - 4
    if num_classes is not None and out.shape[1] == 5 + num_classes:
        # YOLOv5: cx, cy, w, h, objectness, class scores.
        cls_scores = out[:, 5:] * out[:, 4:5]
    else:
        if num_classes is not None and nc_v8 != num_classes:
            raise SensorError(f"output has {nc_v8} class columns but {num_classes} names",
                              code="model_error")
        cls_scores = out[:, 4:]
    cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    cls = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(len(cls)), cls]
    return boxes, scores, cls


class OnnxDetector(Detector):
    name = "onnx"

    def __init__(self, model_path: str, names_path: str | None = None,
                 iou_threshold: float = 0.45, infer_device: str | None = None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise DetectorUnavailable(
                "the onnx detector needs onnxruntime: pip install 'atlas-firmware[vision]'") from exc
        if not Path(model_path).is_file():
            raise DetectorUnavailable(f"ATLASFW_MODEL_PATH {model_path!r} does not exist")
        wanted = (("CPUExecutionProvider",) if (infer_device or "").lower() == "cpu"
                  else ("CUDAExecutionProvider", "CPUExecutionProvider"))
        providers = [p for p in wanted if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.model = Path(model_path).name
        self.iou_threshold = iou_threshold
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = list(inp.shape)
        self.size = (int(shape[2]) if isinstance(shape[2], int) else 640,
                     int(shape[3]) if isinstance(shape[3], int) else 640)
        self.names = load_names(names_path) or self._metadata_names()

    def _metadata_names(self) -> list[str] | None:
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        raw = meta.get("names")
        if not raw:
            return None
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return None
        if isinstance(parsed, dict):
            return [str(parsed[k]) for k in sorted(parsed)]
        return [str(x) for x in parsed]

    def detect(self, image: np.ndarray, classes: list[str] | None = None,
               min_confidence: float = 0.25) -> list[Detection]:
        h, w = image.shape[:2]
        boxed, scale, (padx, pady) = letterbox(image, self.size)
        blob = boxed[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        output = self.session.run(None, {self.input_name: np.ascontiguousarray(blob)})[0]
        boxes, scores, cls = decode_yolo(output, len(self.names) if self.names else None)
        keep_mask = scores >= min_confidence
        boxes, scores, cls = boxes[keep_mask], scores[keep_mask], cls[keep_mask]
        wanted = {c.strip().lower() for c in classes} if classes else None
        out: list[Detection] = []
        for c in np.unique(cls):
            idx = np.flatnonzero(cls == c)
            name = self.names[c] if self.names and 0 <= c < len(self.names) else f"class_{int(c)}"
            if wanted and name.lower() not in wanted:
                continue
            for k in nms(boxes[idx], scores[idx], self.iou_threshold):
                x1, y1, x2, y2 = boxes[idx][k]
                x1, x2 = (np.clip([(x1 - padx) / scale, (x2 - padx) / scale], 0, w))
                y1, y2 = (np.clip([(y1 - pady) / scale, (y2 - pady) / scale], 0, h))
                out.append(Detection(
                    label=name, confidence=float(scores[idx][k]),
                    box_norm=[x1 / w, y1 / h, x2 / w, y2 / h],
                    center_offset=center_offset((x1 + x2) / 2, (y1 + y2) / 2, w, h),
                    area_px=int((x2 - x1) * (y2 - y1))))
        out.sort(key=lambda d: -d.confidence)
        return out


class UltralyticsDetector(Detector):
    name = "ultralytics"

    def __init__(self, model_path: str, infer_device: str | None = None) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise DetectorUnavailable("the ultralytics detector needs `pip install ultralytics` "
                                      "(AGPL-3.0)") from exc
        if not Path(model_path).is_file():
            # Never auto-download weights: the firmware must work offline, and
            # a silent download is a supply-chain and licensing decision.
            raise DetectorUnavailable(f"ATLASFW_MODEL_PATH {model_path!r} does not exist; "
                                      "weights are never downloaded automatically")
        self._model = YOLO(model_path)
        self.model = Path(model_path).name
        # None lets Ultralytics choose (a GPU if one is visible); "cpu" keeps
        # inference off a GPU that another job is using.
        self._device = infer_device or None

    def detect(self, image: np.ndarray, classes: list[str] | None = None,
               min_confidence: float = 0.25) -> list[Detection]:
        h, w = image.shape[:2]
        result = self._model.predict(image, conf=min_confidence, verbose=False, device=self._device)[0]
        names = result.names
        wanted = {c.strip().lower() for c in classes} if classes else None
        out = []
        for xyxyn, conf, c in zip(result.boxes.xyxyn.tolist(), result.boxes.conf.tolist(),
                                  result.boxes.cls.tolist()):
            name = str(names.get(int(c), int(c)) if isinstance(names, dict) else names[int(c)])
            if wanted and name.lower() not in wanted:
                continue
            x1, y1, x2, y2 = xyxyn
            out.append(Detection(name, conf, [x1, y1, x2, y2],
                                 center_offset((x1 + x2) / 2 * w, (y1 + y2) / 2 * h, w, h),
                                 int((x2 - x1) * w * (y2 - y1) * h)))
        out.sort(key=lambda d: -d.confidence)
        return out


def build_detector(env: Mapping[str, str] | None = None) -> Detector:
    """Construct the configured detector. Raises DetectorUnavailable."""
    env = os.environ if env is None else env
    model_path = (env.get("ATLASFW_MODEL_PATH") or "").strip()
    choice = (env.get("ATLASFW_DETECTOR") or "").strip().lower()
    if not choice:
        if model_path.lower().endswith(".onnx"):
            choice = "onnx"
        elif model_path.lower().endswith(".pt"):
            choice = "ultralytics"
        else:
            choice = "color"
    if choice == "color":
        return ColorDetector(min_area_px=int(env.get("ATLASFW_COLOR_MIN_AREA_PX", "12")),
                             max_area_frac=float(env.get("ATLASFW_COLOR_MAX_AREA_FRAC", "0.25")))
    if choice in ("onnx", "ultralytics") and not model_path:
        raise DetectorUnavailable(
            f"ATLASFW_DETECTOR={choice} needs ATLASFW_MODEL_PATH pointing at a local model file")
    # ATLASFW_INFER_DEVICE: "cpu", "cuda:0", ... (default: the library's choice).
    infer_device = (env.get("ATLASFW_INFER_DEVICE") or "").strip() or None
    if choice == "onnx":
        return OnnxDetector(model_path, env.get("ATLASFW_MODEL_NAMES") or None, infer_device=infer_device)
    if choice == "ultralytics":
        return UltralyticsDetector(model_path, infer_device=infer_device)
    raise DetectorUnavailable(f"unknown ATLASFW_DETECTOR={choice!r}; use color, onnx or ultralytics")
