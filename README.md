# Atlas Firmware

**Agentic firmware for PX4 drones and rovers.** Plug in your hardware, attach
your models, connect any LLM, and give the vehicle a task in plain language.
It works out what is connected, takes off (or drives off), plans, searches,
inspects, decides, comes home and reports.

```bash
atlasfw run "Search 150 m around the point 60 m north of home for people and fires, \
estimate each one's GPS position, confirm it from 15 m, then come home and report" \
    --provider anthropic --max-usd 3
```

> **Simulation by default.** Vehicle control runs in the built-in simulator or
> PX4 SITL unless you switch real-vehicle control on twice (config and
> `--real-vehicle`). On a real PX4 drone or rover the firmware then checks
> PX4's failsafes before every arm, asks you to type `yes` before arming,
> taking off or driving off, and stops commanding the moment a pilot takes
> over on the remote control. Tested in PX4 simulation (SIH quadrotor, Gazebo
> rover); not yet run on a real airframe. See [SAFETY.md](https://github.com/info-gallary/agentic-firmware/blob/main/SAFETY.md).

![Concept: one agent switching between RGB, lidar, thermal and hyperspectral sensors](https://github.com/info-gallary/agentic-firmware/raw/main/docs/media/concept.gif)

*Concept animation ([full video](https://github.com/info-gallary/agentic-firmware/blob/main/docs/media/concept.mp4)). It shows where the project is
going. The detections, confidences and millisecond figures on screen are animated, not measurements.
What ships today is listed below; measured numbers are in [benchmarks/](https://github.com/info-gallary/agentic-firmware/blob/main/benchmarks/README.md).*

| In the concept | In this release |
|---|---|
| Five layers: sense/act, compute, perceive, reason, verify | `atlasfw stack` prints them for your machine |
| Hot-swapped sensors: RGB, lidar, thermal, hyperspectral | all four in the simulator; on hardware, RGB and thermal over USB, others through files or your own module |
| The agent attaches sensors and enables models itself | `sense_attach`, `sense_detach`, `model_enable`, `model_disable`, `registry_list` |
| Model registry matched to the live sensor | yes; each model is marked built-in, adapter or external, and only the first two can be enabled |
| Depth Anything V2, Grounding DINO | adapters (`pip install "atlas-firmware[hf]"`) |
| DINOv2, SAM 2, PointPillars, KISS-ICP, RandLA-Net, SpectralFormer, HybridSN | listed as external: bring them with the SDK |
| An agent with memory | `remember` / `recall` across missions |
| Hard rules gate every action | safety kernel in each vehicle module |
| "A human decides" | `requires_approval` actions and `approval.require` patterns; unattended means no |
| Runs on real vehicles | PX4 quadrotors and rovers, opt-in and safeguarded (pre-arm failsafe check, typed approvals, pilot takeover); exercised in PX4 simulation, not yet on real hardware |

## How it works

```text
 your task ─▶ DETECT ──────▶ BIND ─────────▶ AGENT (any LLM) ─▶ tools ─▶ PX4 · sensors · your hardware
              what is        a module for     plans, acts,       │
              connected?     each device      checks, reports    └─ every movement passes a safety
                                                                    kernel the model cannot change
```

It runs on the **companion computer** (Raspberry Pi 5, Jetson, any Linux
board) beside a PX4 flight controller. PX4 stays the flight firmware and owns
every failsafe; if Atlas Firmware stops, PX4 keeps flying.

## Try it in two minutes (no hardware, no API key)

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install atlas-firmware

atlasfw detect --no-mavlink      # the simulated drone and cameras, plus your GPU
atlasfw plan --no-mavlink        # which modules bind to them, and why the rest don't
atlasfw stack --no-mavlink       # the five layers here, and the models that fit the sensors
atlasfw demo --no-mavlink        # scripted survey: take off, search, find the fire, land
```

From source: `git clone https://github.com/info-gallary/agentic-firmware` and `pip install -e ".[dev]"`.

Then with a model (cloud or local):

```bash
export ANTHROPIC_API_KEY=...               # or OPENAI_API_KEY, GEMINI_API_KEY, ... (atlasfw providers)
atlasfw init                                          # writes an annotated atlasfw.yaml
atlasfw chat --provider anthropic --max-usd 3
atlasfw chat --sim-vehicle rover --provider ollama --model qwen3:4b      # free, local
```

Paid providers refuse to send anything until you set `--max-usd` or
`--max-calls`. More tasks to try: [examples/TASKS.md](https://github.com/info-gallary/agentic-firmware/blob/main/examples/TASKS.md).

## Attach your model

```bash
atlasfw attach model ./yolo11n.onnx                    # object detector on every RGB camera, no code
atlasfw attach model ./leafnet.onnx --task classify    # scaffold; you fill in infer()
atlasfw attach mcp segmenter --url http://gpu-box:8000/mcp       # a model served elsewhere
atlasfw attach import ~/.cursor/mcp.json               # every MCP server you already use
atlasfw plan                                           # see it bind
```

Or write tools in Python with the SDK; the manifest is generated for you:

```python
from atlasfw.sdk import Module

mod = Module("leaf-health", requires=["rgb-camera"], binds="rgb-camera")

@mod.tool()
def assess_vegetation() -> dict:
    """Fraction of the view that is healthy vegetation."""
    frame = mod.capture()                     # the bound camera, simulated or real
    return {"vegetation_fraction": my_model(frame.image)}

if __name__ == "__main__":
    mod.run()
```

Guides: [docs/MODELS.md](https://github.com/info-gallary/agentic-firmware/blob/main/docs/MODELS.md) · [docs/SDK.md](https://github.com/info-gallary/agentic-firmware/blob/main/docs/SDK.md).

## Control your own hardware

A payload release, sprayer, winch or gripper becomes an agent tool with
safety screening built in:

```python
mod = Module("payload-drop", kind="actuator", requires=["multirotor"])

# bounds are checked before your code runs, and a person must say yes every time
@mod.action(verb="advancing", bounds={"count": (1, 2)}, requires_approval=True)
def release(count: int = 1) -> dict: ...

@mod.action(verb="deescalating")                            # never refused
def lock() -> dict: ...
```

See [examples/modules/payload-drop](https://github.com/info-gallary/agentic-firmware/blob/main/examples/modules/payload-drop/server.py).

## Real sensors, simulated vehicle

Plug in a webcam or a USB thermal camera and the agent works on live frames
while its decisions fly a simulated vehicle:

```bash
atlasfw detect -c examples/configs/real-camera.yaml       # found without opening it
atlasfw demo --real-camera --model-path yolo11n.pt --infer-device cpu
```

Replies from a live camera say `simulated: false`, and the agent is told the
vehicle is not real. A camera that is covered or blocked often still sends
frames; `frame_check` flags frozen or blank pictures, so "detected nothing" is
not mistaken for "nothing there". Details and limits:
[docs/REAL_HARDWARE.md](https://github.com/info-gallary/agentic-firmware/blob/main/docs/REAL_HARDWARE.md).

## Real drones and rovers

```bash
atlasfw preflight -c examples/configs/real-vehicle.yaml --real-vehicle   # reads PX4, never arms
atlasfw run -c examples/configs/real-vehicle.yaml --real-vehicle --provider ollama --model qwen3:4b \
    "Take off to 3 m, hold 10 seconds, land."
```

Companion computer, telemetry radio or USB on the bench. The firmware never
sets a PX4 parameter: it reads the geofence, remote-control-loss, link-loss,
battery and kill-switch settings and refuses to arm until they are on and
PX4's fence contains the agent's envelope. First runs with propellers off.
Wiring, parameters and procedure:
[docs/REAL_HARDWARE.md](https://github.com/info-gallary/agentic-firmware/blob/main/docs/REAL_HARDWARE.md#real-flight-and-driving-px4-drones-and-rovers).

## Drone or rover, detected automatically

| source | finds | confidence |
|---|---|---|
| MAVLink (listen-only) | vehicle class and autopilot from HEARTBEAT; GNSS, IMU, compass, baro, flow, rangefinder from SYS_STATUS; MAVLink cameras, gimbals | confirmed |
| USB / V4L2, Windows Plug and Play | thermal (FLIR Lepton/Boson, Seek, any Y16 camera), depth (RealSense, OAK), RGB, Pi CSI cameras | confirmed / inferred |
| Gazebo (publishers only) | simulated cameras, depth, lidar | confirmed (simulated) |
| your config | anything that cannot identify itself, e.g. a GigE hyperspectral imager | declared |
| compute | CUDA GPUs, Jetson | confirmed |

A quadrotor binds `px4-multicopter`; a rover binds `px4-rover`. Same agent,
same models, no configuration change. The agent is told how each device was
identified. Details: [docs/HARDWARE.md](https://github.com/info-gallary/agentic-firmware/blob/main/docs/HARDWARE.md).

## Built for complex tasks

- **Planning**: the agent keeps a checklist (`update_plan`) and revises it as it goes.
- **Exact navigation math** (`mission-tools`): offsets, distance and bearing,
  lawnmower, orbit and expanding-square search patterns, and projecting a
  camera detection to a GPS coordinate. The model never computes coordinates
  in its head.
- **Long missions**: old tool results are trimmed from context automatically;
  the full record stays in the run log.
- **Sensor switching**: the agent brings up the sensor that answers the
  question and enables registry models on it. It can never attach or detach
  vehicle control, or load anything the registry does not ship.
- **Memory**: notes with coordinates that outlive a mission (`remember`, `recall`).
- **Safe endings**: if the agent stops, runs out of budget or errors while
  airborne, the firmware returns the vehicle home itself. If the vehicle
  module's process dies it is restarted first; if that fails the run says
  `VEHICLE STATE UNKNOWN` rather than nothing.

## Shipped modules

| module | needs | tools |
|---|---|---|
| `px4-multicopter` | multirotor (PX4 or simulator) | `get_telemetry` `arm` `takeoff` `goto` `hold` `land` `rtl` |
| `px4-rover` | ground rover (PX4 or simulator) | `get_telemetry` `arm` `drive_to` `stop` `rtl` |
| `rgb-detector` | each RGB camera | `capture_frame` `detect_objects` |
| `thermal-hotspot` | each thermal camera | `capture_thermal` `find_hotspots` |
| `hyperspectral` | each hyperspectral imager | `capture_cube` `spectral_index` `classify_materials` |
| `lidar-obstacles` | each lidar | `scan_clearance` `find_obstacles` |
| `depth-anything` | RGB camera, enabled on request | `estimate_depth` (relative, not metres) |
| `grounding-dino` | RGB camera, enabled on request | `detect_prompted` |
| `mission-tools` | nothing | `offset_position` `distance_bearing` `survey_pattern` `image_point_to_ground` |

## LLM providers

Native Anthropic, plus OpenAI-compatible adapters for OpenAI, Google Gemini,
xAI, Mistral, DeepSeek, Groq, Together, OpenRouter, Fireworks, Cerebras, and
local Ollama, LM Studio and vLLM, or any custom endpoint:
[docs/PROVIDERS.md](https://github.com/info-gallary/agentic-firmware/blob/main/docs/PROVIDERS.md).

## With PX4 SITL + Gazebo

```bash
cd ~/PX4-Autopilot && HEADLESS=1 make px4_sitl gz_x500_mono_cam     # or gz_rover_differential
atlasfw run "..." -c examples/configs/px4-sitl.yaml --provider openai --model <model> --max-calls 80
```

The vehicle module talks MAVSDK to PX4 exactly as it would to a real vehicle
(`pip install -e ".[px4]"`). Deploying on a companion computer:
[docs/DEPLOY.md](https://github.com/info-gallary/agentic-firmware/blob/main/docs/DEPLOY.md).

## Project layout

```text
atlasfw/
  detect/      MAVLink, USB/V4L2, Gazebo, compute detectors → hardware inventory
  runtime/     binder (inventory × manifests → modules) and the MCP module pool
  agent/       the tool-calling loop, plan tool, context trimming, system prompt
  providers/   LLM adapters, spend budget, scripted provider for tests
  vehicle/     kinematic simulator, MAVSDK backend, kernel-mediated vehicle service
  sensors/     frame sources, thermal, hyperspectral (ENVI), detectors
  sdk.py       write modules (models, tools, your hardware) in a few lines
  attach.py    `atlasfw attach`: models and MCP servers without code
  safety.py    the safety kernel
modules/       shipped modules
examples/      configs, scenario worlds, envelopes, tasks, example modules
docs/          architecture, hardware, models, SDK, providers, deployment
```

## Contributing and tests

```bash
python -m pytest            # offline: no simulator, no network, no keys
```

`benchmarks/` reproduces the published measurements.
See [CONTRIBUTING.md](https://github.com/info-gallary/agentic-firmware/blob/main/CONTRIBUTING.md) and [docs/ARCHITECTURE.md](https://github.com/info-gallary/agentic-firmware/blob/main/docs/ARCHITECTURE.md).

## Licence

Apache-2.0. Models you attach keep their own licences.
