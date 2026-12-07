# Real hardware

What runs on real hardware in this release, what does not, and how to use the
part that does.

| | real sensors | real vehicle | status |
|---|---|---|---|
| **Real sensors, simulated vehicle** | read live | built-in simulator or PX4 SITL | works |
| **Bench test** (`mode: hardware`) | read live | detected over MAVLink, never commanded | works |
| **Real flight** | read live | commanded | **not in this release** (see [SAFETY.md](../SAFETY.md)) |

## Real sensors, simulated vehicle

A webcam, a USB thermal core or a CSI camera is detected and read live, and the
agent's decisions move a simulated vehicle. This is the full agentic loop on
real sensor data, with nothing real able to move:

```
real camera ──> detection (query only) ──> binder ──> rgb-detector module ──┐
                                                       (live frames, YOLO)   │ structured
                                                                             │ findings,
operator task ──> agent (any LLM) ──> tool calls ──────────────────────────> │ never pixels
                                          │
                                          └──> px4-multicopter ──> safety kernel ──> simulated vehicle
```

```bash
atlasfw detect -c examples/configs/real-camera.yaml          # is the camera found?
atlasfw demo --real-camera                                   # scripted, no API key
atlasfw demo --real-camera --model-path yolo11n.pt --infer-device cpu
atlasfw run -c examples/configs/real-camera.yaml --provider ollama --model qwen3:4b \
    "Take off to 10 m only if the camera shows no person on the pad, fly 30 m north, \
     come back, and land on the pad only if it is clear."
```

What changes when a sensor is real:

- **Detection.** Linux reads sysfs and V4L2; Windows asks Plug and Play
  (`win:<vid>:<pid>` devices). Neither opens the camera, so its LED stays off
  until a module uses it. Face sign-in (near-infrared) cameras are listed as
  `nir-camera` and no colour model binds to them.
- **`simulated: false`.** Every reply from a live camera says so, even though
  the firmware is in sim mode. The system prompt names the real devices, says the
  vehicle is simulated, and tells the agent not to map the camera's detections to
  simulated positions: the camera is not on the simulated vehicle.
- **`frame_check`.** A covered, shuttered or blocked camera often still delivers
  frames: the same frame repeated, or an almost uniform one. Detection on such a
  frame finds nothing, and that must not be read as "nothing is there". Each
  live RGB reply carries `frame_check: {usable, issues, grey_mean, grey_std}`;
  when `usable` is false the reply also has a `warning`.
- **Inference device.** `ATLASFW_INFER_DEVICE=cpu` (in `modules.env`) keeps the
  detector off a GPU another job is using.

### The scripted pad-watch demo

`atlasfw demo --real-camera` is a fixed rule, not an AI, so the same task can
be compared with a language model's run. The camera watches the launch pad:

- take off only when the camera shows the pad clear of `--watch-for`
  (default `person`; with the colour detector use a colour, e.g. `red`);
- "cannot tell" is not "clear": a camera error, a simulated camera, a detector
  that cannot recognise the label, or an unusable frame keeps the vehicle on
  the ground;
- before landing back, look again. While the pad is occupied, hold away from
  it; after `--checks` looks without a clear pad, land where the vehicle is.

On a laptop whose camera privacy shutter was closed, the camera kept delivering
one grey frame. Before `frame_check` existed, YOLO found no person in it and
the demo took off. Now:

```
outcome: aborted   stop: task_complete   steps: 3   tool calls: 2   refused by kernel: 0
Stayed on the ground: the camera is not giving a usable picture (frozen: byte-identical
to the previous frame (a live sensor always shows some noise); nearly uniform (grey std
5.8): lens covered, privacy shutter closed, or no signal). ...
```

The same task given to a small language model shows why that rule lives in
code. In one run, `qwen3:4b` on a CPU (5 to 11 minutes per turn) faced the
same blind camera. It armed before looking, received `count: 0` with
`frame_check.usable: false` and the warning, and took off anyway (the vehicle
was simulated). The system prompt tells the model to treat such a frame as
unknown; this model did not. Instructions to the model are guidance, not a
safety mechanism ([SAFETY.md](../SAFETY.md)).

## Bench test with a real flight controller

`examples/configs/hardware-bench.yaml` puts the firmware in `mode: hardware`:
detection and perception run, and no actuating module attaches. The MAVLink
detector only listens. Point it at a `mavlink-router` UDP endpoint, or at
`serial:///dev/ttyACM0:57600` with `pyserial`, to confirm the firmware reads
your vehicle class, autopilot and onboard sensors correctly.

## Real flight

Not in this release. Four independent gates keep vehicle commands inside
simulation ([SAFETY.md](../SAFETY.md)), and lifting them is planned as a reviewed
code change, not a flag. At minimum it needs PX4 failsafes the firmware
verifies before arming, an RC override that always wins, a hardware kill
switch, a tethered or caged first-flight procedure, and compliance with local
aviation rules.
