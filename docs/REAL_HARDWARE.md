# Real hardware

What runs on real hardware, what it takes, and what has and has not been tested.

| | real sensors | real vehicle | status |
|---|---|---|---|
| **Real sensors, simulated vehicle** | read live | built-in simulator or PX4 SITL | works |
| **Bench test** (`mode: hardware`) | read live | detected over MAVLink, never commanded | works |
| **Real flight / driving** (`actuation.real_vehicle` + `--real-vehicle`) | read live | PX4 quadrotor or rover, commanded through the safeguards | tested in PX4 simulation (SIH quadrotor, Gazebo rover); **not yet on a real airframe** |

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

## Real flight and driving: PX4 drones and rovers

The same agent, the same tools and the same safety kernel command a real PX4
quadrotor or rover. It is off unless you switch it on twice (a config setting
and a command-line flag) and it is surrounded by checks that a simulated
vehicle does not need. [SAFETY.md](../SAFETY.md) lists them; this section is
the how-to.

```
operator ──"yes"──┐                              remote control (always wins)
                  v                                       │
task ──> agent ──> approval gate ──> px4-multicopter / px4-rover ──> PX4 ──> motors
                  (arm, takeoff,      pre-arm check (reads PX4's       ^
                   drive_to)          failsafes), safety kernel,       │
                                      pilot-takeover latch       PX4's own fence,
                                                                 RC/link/battery failsafes
```

### Connecting

| wiring | `vehicle.mavlink` | notes |
|---|---|---|
| **Companion computer on the vehicle** (Raspberry Pi, Jetson) | `udpin://0.0.0.0:14540` behind `mavlink-router`, or `serial:///dev/ttyAMA0:921600` direct to TELEM2 | recommended. `mavlink-router` lets QGroundControl share the link. Set PX4's `MAV_1_CONFIG`/baud for the port you wire. |
| **Laptop + telemetry radio** (SiK, 433/915 MHz) | `serial://COM5:57600` (Windows), `serial:///dev/ttyUSB0:57600` (Linux) | works; radio links drop, and the pre-arm check requires PX4's link-loss action to be on for exactly that case. One program can open the port, so close QGroundControl or put `mavlink-router` in front. |
| **Laptop + USB cable** (bench) | `serial://COM3:115200`, `serial:///dev/ttyACM0:115200` | for `detect`, `preflight` and bench checks. PX4 itself refuses to arm while USB is connected ("Flying with USB is not safe", `CBRK_USB_CHK`); the firmware does not ask you to change that. |

Serial needs `pip install pyserial`; vehicle control needs `pip install "atlas-firmware[px4]"`.

### Set PX4 up (in QGroundControl), then check it

The firmware never changes a parameter. Set these yourself; `atlasfw preflight`
reads them back. Values are an example for the `first-flight` envelope
(radius 20 m, ceiling 5 m); the rules are in [SAFETY.md](../SAFETY.md).

| parameter | example | why |
|---|---|---|
| `GF_ACTION` | 3 (Return) | PX4 acts on a fence breach, whatever the agent does |
| `GF_MAX_HOR_DIST` | 30 | PX4's fence contains the envelope's 20 m |
| `GF_MAX_VER_DIST` | 10 | above the envelope's 5 m ceiling (multirotor) |
| `NAV_RCL_ACT` | 2 (Return) | losing the remote control triggers a failsafe |
| `NAV_DLL_ACT` | 2 (Return) | losing this computer's link triggers a failsafe (PX4 default: off) |
| `COM_RCL_EXCEPT`, `COM_DLL_EXCEPT` | 0 | ... also in auto modes, where the firmware flies |
| `COM_LOW_BAT_ACT` | 3 (Return, then land) | PX4 default only warns |
| `RC_MAP_KILL_SW` | your switch's channel | a kill switch exists |
| `COM_RC_IN_MODE` | 0 (RC only); PX4's default 3 also passes | a pilot can always take over |

```bash
pip install "atlas-firmware[px4]" pyserial
atlasfw detect    -c examples/configs/real-vehicle.yaml                  # PX4 seen? listen-only
atlasfw preflight -c examples/configs/real-vehicle.yaml --real-vehicle   # reads, never arms
```

`preflight` prints one line per check and `READY` or `NOT READY`. The same
check runs again inside the vehicle module before every arm.

### First runs

1. **Propellers off** (rover: wheels off the ground). Remote control on, kill
   switch tested, battery charged.
2. `atlasfw run -c examples/configs/real-vehicle.yaml --real-vehicle --provider ollama --model qwen3:4b "Take off to 3 m, hold 10 seconds, land."`
   The banner names the config and envelope. Each `arm` and `takeoff` asks you
   to type `yes`; anything else refuses. Watch the motors spin up and down.
3. While the firmware is commanding, flip the remote control to Position mode.
   The next tool reply says `denied_by: pilot_override` and telemetry says
   `control: pilot`; the firmware sends nothing more this run.
4. Armed on the bench, propellers still off, cut the firmware's link (unplug
   the radio, or stop the companion's router) with QGroundControl closed, since
   PX4 counts any ground station as the link. PX4 should report a link-loss
   failsafe. That is PX4's job, not the firmware's; this checks it is set up.
5. Only then: a tethered or netted hover, in an open space where you are
   allowed to fly, then short missions inside the `first-flight` envelope.
   Widen the envelope (and PX4's fence with it) step by step.

For a rover, `drive_to` asks every time because each one starts the rover from
rest. `stop`, `hold` and `rtl` never ask.

### What has been tested

Not yet on a real airframe. `benchmarks/real_vehicle_sih.py` runs the
real-vehicle path against PX4 v1.18 (beta) simulations with the firmware in
`mode: hardware`, so detection, the binder, the pre-arm check, the approvals
and the takeover latch all behave as they would with a real vehicle. A second
MAVLink client plays the pilot, streaming joystick input as QGroundControl
does. Results are in `benchmarks/results/real_vehicle_sih.json`:

| stage | vehicle | result |
|---|---|---|
| pre-arm check on PX4 SITL's defaults | SIH quadrotor | NOT READY: fence off, link-loss action off, no kill switch, MAVLink-only pilot input |
| after the operator sets the parameters (PX4 shell, standing in for QGroundControl) | SIH quadrotor | READY |
| arm, take off to 10 m, fly 30 m north; pilot switches to Position mode; agent asks to land | SIH quadrotor | approvals asked for arm and takeoff; flew 31 m at 10 m; after the switch `land` refused with `pilot_override`, telemetry `control: pilot`, and the firmware's own end-of-run Return was refused too |
| operator answers no to arming | SIH quadrotor | PX4 never armed; the vehicle module never received the command |
| arm, drive 20 m north, return | Gazebo differential rover | approvals asked for arm and drive_to; drove 18.7 m out, returned |
| pilot switches to Position mode 4 s into a 60 m drive | Gazebo differential rover | `drive_to` ended with `pilot_override` at 6.2 m; `rtl` refused afterwards; telemetry `control: pilot` |

Two findings from these runs changed the code. PX4's SITL startup sets
`COM_RC_IN_MODE` to 1 (MAVLink only), which the check rightly refuses: on a
real vehicle that setting would lock the remote control out. And PX4's SIH
Ackermann rover froze right after arming (PX4 logged "SIH lockstep: timed out
waiting for actuator_outputs_sim", twice in two tries); the firmware reported
the arm as successful anyway, because it did not insist on telemetry
confirming it. It now fails with `arm_unconfirmed` unless telemetry reports
the vehicle armed within 10 s. The rover results above therefore come from
PX4's Gazebo rover instead.

What simulation cannot show: real radios dropping out, GPS multipath, RC
transmitters and kill switches (SIH has none; `RC_MAP_KILL_SW` was mapped only
so the check could pass), wind, or a real airframe's behaviour.
