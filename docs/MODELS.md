# Attaching your own model

Any model becomes part of the firmware by becoming an **MCP module**: one
`manifest.json` that says what hardware it needs, and one `server.py` that
exposes tools. Once the module is in a module directory, the binder attaches
it whenever its hardware is present, and the agent sees its tools on the next
run. No agent code changes.

## The one-command routes

```bash
atlasfw attach model ./yolo11n.onnx                  # object detector on every RGB camera: no code
atlasfw attach model ./leafnet.onnx --task classify  # scaffold; you fill in infer()
atlasfw attach mcp segmenter --url http://gpu-box:8000/mcp       # a model served elsewhere
atlasfw attach mcp ocr --command "python ocr_server.py" --requires rgb-camera
atlasfw attach import ~/.cursor/mcp.json             # every MCP server you already use
atlasfw plan                                         # see what binds to which hardware
```

`attach model --task detect` reuses the built-in detector server with your
weights and *replaces* the colour detector on the same camera (manifest
`replaces`), so two modules never fight over one device. `attach mcp` starts
the server once to discover its real tools. Modules land in `./modules` next
to your `atlasfw.yaml` (or the first `modules.paths` entry).

To write your own tools in Python, the SDK is the shortest path: see
[SDK.md](SDK.md). The rest of this page covers the manual routes.

## The manual routes

There are three, from least to most work:

1. **Configure a shipped module.** For example, give `rgb-detector` a YOLO model.
2. **Scaffold a new module** around your model (ONNX, PyTorch, Hugging Face, anything).
3. **Attach a remote MCP server.** The model runs elsewhere (a GPU workstation,
   a cloud endpoint) and the vehicle reaches it over HTTP.

## 1. Configure a shipped module

`rgb-detector` runs any YOLO-family ONNX export:

```bash
# export once, on a workstation (Ultralytics shown; any YOLO ONNX works)
yolo export model=yolo11n.pt format=onnx imgsz=640

# on the vehicle, in the module's environment (config: modules.rgb-detector.env)
ATLASFW_MODEL_PATH=/opt/models/yolo11n.onnx
ATLASFW_INFER_DEVICE=cpu        # optional: cpu, cuda:0, ... (default: the library's choice)
ATLASFW_MODEL_NAMES=/opt/models/coco.txt   # optional; Ultralytics exports embed names
```

Supported output layouts: YOLOv8/11 `(1, 4+nc, N)`, YOLOv5 `(1, N, 5+nc)`,
and end-to-end `(1, N, 6)`. With CUDA available, onnxruntime-gpu uses it
automatically.

`thermal-hotspot` and `hyperspectral` take a measured spectral library
(`ATLASFW_SPECTRAL_LIBRARY`) and thermal calibration
(`ATLASFW_THERMAL_GAIN`, `ATLASFW_THERMAL_OFFSET_C`). See their READMEs.

## 2. Scaffold a module around your model

```bash
atlasfw new-module crack-finder --binds rgb-camera --format onnx
# or from Python:
python -c "from atlasfw.scaffold import new_module; new_module('crack-finder', 'modules', binds='rgb-camera')"
```

This creates:

```
modules/crack-finder/
  manifest.json       hardware_required: [rgb-camera], binds: rgb-camera, tools: [predict]
  server.py           MCP server with a `predict` tool and two functions for you to fill
  README.md
  tests/test_module.py
  model/              put the weights here (or set ATLASFW_MODEL_PATH)
```

Options:

| option | values | meaning |
|---|---|---|
| `--kind` | `perception` (default), `model`, `utility` | `model` suits models with no sensor of their own, such as a planner or a classifier over data the agent passes in |
| `--binds` | `rgb-camera`, `thermal-camera`, `hyperspectral-camera`, `depth-camera`, `multispectral-camera`, `radiometric-thermal` | one module instance per such device; `predict` captures a fresh frame from it for you |
| `--requires` | capability strings | further hardware the module needs (e.g. `accelerator-cuda`) |
| `--format` | `onnx`, `torch`, `hf`, `custom` | which loader stub `load_model()` starts from |

Then fill in two functions in `server.py`:

```python
def load_model():
    ...  # called once: return an onnxruntime session, a torch module, a HF pipeline...

def infer(model, frame, inputs) -> dict:
    ...  # frame.image is a numpy array (rgb HxWx3 BGR, thermal HxW, cube HxWxB)
    return {"label": "crack", "score": 0.93}   # structured data only
```

Rules the firmware relies on:

* **Return structured data, never pixels or tensors.** The agent's context
  must stay small and auditable. Save images to `$ATLASFW_RUN_DIR` and return
  the path if an operator needs them.
* **Do not invent results.** If the model is missing or fails, raise
  `SensorError(..., code="model_unavailable")` (or another stable code). The
  module answers `ok: false` and the agent can act on it.
* **Report `simulated` honestly.** `predict` does this for you through
  `SensorService`.
* **Perception, model and utility modules never actuate.** Anything that moves
  hardware must be an `actuator` module that screens every command through
  the safety kernel. That needs a design review, so it is not scaffolded.
* **Modules never call other modules.** If your model needs vehicle
  telemetry, the agent passes it in through `inputs`.

Run the generated tests (`python -m pytest modules/crack-finder -q`), then
`atlasfw plan` to confirm the module binds when its hardware is present.

## 3. Attach a remote model over HTTP

A large model may not fit on the companion computer. Serve it as an MCP server
anywhere reachable, using any MCP SDK with the streamable-HTTP transport, and
give the firmware a manifest with an `http` entrypoint:

```json
{
  "name": "vlm-inspector",
  "kind": "model",
  "version": "1.0.0",
  "description": "Vision-language inspection model served from the ground station GPU.",
  "hardware_required": [],
  "tools": ["describe_scene"],
  "sim_compatible": true,
  "real_hw_compatible": true,
  "entrypoint": {
    "type": "http",
    "url": "http://192.168.1.20:8000/mcp",
    "headers": {"Authorization": "Bearer <token>"}
  }
}
```

Put it in a module directory (`modules/vlm-inspector/manifest.json`; no
`server.py` needed). The binder attaches it like any other module. Notes:

* Images cannot be passed through the agent. A remote model that needs camera
  frames should get them through its own channel (e.g. a video stream it
  subscribes to), not from another module.
* Prefer a link that keeps working when the vehicle is out of range of the
  server, or make sure the mission does not depend on the model being reachable.
* Header values are masked when manifests are printed, but they are stored in
  plain text on disk. Protect the file.

## Licences

The module code you write is yours. **Model weights carry their own
licences.** Record them in the manifest's `model.license` and the module
README. Common cases:

* Ultralytics YOLO weights and the `ultralytics` package are AGPL-3.0, with a
  commercial licence available from Ultralytics.
* Many Hugging Face models are Apache-2.0 or MIT. Others are non-commercial
  (CC-BY-NC) or gated, so check the model card.
* Datasets used for fine-tuning can add conditions of their own.

Atlas Firmware never downloads weights automatically. A vehicle should run
only the models you put on it.
