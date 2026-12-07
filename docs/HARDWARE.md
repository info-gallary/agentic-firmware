# Hardware detection

`atlasfw detect` answers two questions: what is attached, and how sure we are.

```
$ atlasfw detect
DETECTORS
  mavlink   ran       9 found  udpin://0.0.0.0:14540: 1 component(s), 112 frames
  gazebo    ran       1 found  world(s): default; 1 sensor stream(s)
  usb       ran       1 found  1 imaging device(s)
  ...
DEVICES
  mavlink:1:1
      PX4 quadrotor
      capabilities: px4-flight-controller, multirotor    confidence: confirmed
      - HEARTBEAT x9 from sys 1 comp 1: type=2 (quadrotor), autopilot=12 (PX4)
  v4l2:/dev/video0
      FLIR Lepton on PureThermal board
      capabilities: thermal-camera, radiometric-thermal    confidence: confirmed
      - USB 1e4e:0100 'PureThermal'
      - VID:PID matches known device 'FLIR Lepton on PureThermal board'
```

## Confidence levels

| level | meaning | examples |
|---|---|---|
| confirmed | the device identified itself at protocol level | MAVLink HEARTBEAT type, known USB VID:PID, Gazebo message type |
| inferred | a heuristic matched | V4L2 name contains "thermal"; Y16 pixel format; MAVLink camera of unknown spectrum |
| declared | written in the config, not verified | a GigE hyperspectral imager behind a vendor SDK |

The agent receives the confidence of every device, and is told that
`declared` means unverified.

## Detectors

**MAVLink** (`atlasfw/detect/mavlink.py`). Listens, never transmits, for
`detect.mavlink_listen_s` seconds on `vehicle.mavlink`. It reads:

- `HEARTBEAT`: vehicle class (quad/hexa/octo/heli → `multirotor`, rover →
  `ground-rover`, fixed-wing, VTOL, boat, sub), autopilot (PX4, ArduPilot),
  camera components (comp id 100–105 or `MAV_TYPE_CAMERA`), gimbals.
- `SYS_STATUS`: onboard sensors present and healthy: IMU, magnetometer,
  barometer, airspeed, GNSS, optical flow, vision position, rangefinder,
  proximity, battery monitor. A sensor reported present but unhealthy is still
  listed, labelled `(unhealthy)`.
- `GLOBAL_POSITION_INT`: the vehicle's position, so you can check it is the
  vehicle you think it is.

The decoder is self-contained (no pymavlink) and checks every frame's CRC.
On a real vehicle the flight-controller serial port is normally owned by
`mavlink-router`; point detection at one of its UDP endpoints, or use
`serial:///dev/ttyACM0:57600` (needs `pyserial`).

**USB / V4L2** (`atlasfw/detect/usb.py`, Linux). Reads sysfs and queries each
video node with the `VIDIOC_QUERYCAP` / `VIDIOC_ENUM_FMT` ioctls (query only,
no streaming). Classifies by known VID:PID, then pixel format (`Y16` →
radiometric thermal, `Z16` → depth), then name keywords, else RGB. Also lists
Raspberry Pi CSI cameras via `rpicam-hello --list-cameras`. On Windows/macOS,
set `detect.opencv_probe: true` to probe camera indices (it lights webcam
LEDs, so it is off by default).

**Gazebo** (`atlasfw/detect/gazebo.py`, sim mode). Lists gz-transport topics
and classifies sensor streams by message type and sensor name.

**Compute** (`atlasfw/detect/compute.py`). CUDA GPUs via `nvidia-smi`, Jetson
modules, and the board model from the device tree. Model modules can require
`accelerator-cuda`.

**Simulator** (sim mode). The built-in kinematic vehicle (when no PX4 answers)
and the sensors listed in `sim.sensors`.

## Adding a device the detector does not know

If you are sure of its USB IDs, add them so it is `confirmed`:

```yaml
detect:
  usb_ids:
    "abcd:1234": {label: "My LWIR core", capabilities: [thermal-camera, radiometric-thermal]}
```

If it cannot identify itself, declare it:

```yaml
hardware:
  - id: hsi0
    label: Specim IQ
    capabilities: [hyperspectral-camera]
    address: {envi_dir: /data/hsi}      # how the module should reach it
```

Please contribute IDs you have verified on real hardware. Do not guess:
a wrong entry would "confirm" hardware that is not there.
