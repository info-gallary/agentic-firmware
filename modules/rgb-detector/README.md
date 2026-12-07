# rgb-detector

A visible-light camera paired with an object detector, as one MCP module.
The binder starts one instance per detected `rgb-camera` (`binds: rgb-camera`).

## Tools

| tool | returns |
|---|---|
| `capture_frame(save=True)` | frame id, resolution, time; with `save`, the path of a PNG under `$ATLASFW_RUN_DIR/frames`. Never pixels. |
| `detect_objects(classes=None, min_confidence=0.25)` | `detections`: `label`, `confidence`, `box_norm` (x1, y1, x2, y2 in 0..1), `center_offset` (x, y in -1..1; +x right, +y down), `area_px` |

Every reply carries `device_id` and `simulated`.

## Detector

| `ATLASFW_DETECTOR` | needs | notes |
|---|---|---|
| `color` (default) | nothing | HSV colour segmentation; classes are colour names (`orange`, `blue`, ...). `confidence` is the blob's fill ratio in its box, **not** a probability. |
| `onnx` | `onnxruntime`, `ATLASFW_MODEL_PATH=*.onnx` | YOLOv5/v8/11 and end-to-end exports; names from model metadata or `ATLASFW_MODEL_NAMES` |
| `ultralytics` | `ultralytics`, `ATLASFW_MODEL_PATH=*.pt` | AGPL-3.0. Weights are never downloaded automatically. |

The `color` backend ignores regions smaller than `ATLASFW_COLOR_MIN_AREA_PX`
(default 12) or larger than `ATLASFW_COLOR_MAX_AREA_FRAC` of the frame (default
0.25): a region that big is ground, sky or a field, not an object. It finds
coloured markers; it does not recognise people or vehicles. Use an `onnx`
model for that.

With `ATLASFW_MODEL_PATH` set and no `ATLASFW_DETECTOR`, the backend is picked
from the file extension. A configured but unavailable backend returns
`ok: false, code: model_unavailable`, never invented detections.

## Status

* **Simulation:** tested. Renders the scenario from the vehicle pose (built-in
  simulator) or reads a Gazebo camera topic (`gz_topic` address; needs the
  gz-transport Python bindings, not covered by unit tests).
* **Real hardware:** reads any camera OpenCV can open (`opencv_index`, `v4l2`,
  `stream_url` addresses) or recorded frames (`image_dir`). Not yet validated
  on a flying vehicle.

## Tests

`python -m pytest modules/rgb-detector -q`. These run in-process with no other
module alive, plus one real MCP stdio round-trip.
