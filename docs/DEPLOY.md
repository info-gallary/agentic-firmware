# Deploying on a companion computer

> By default the firmware **actuates simulated vehicles only**: in `hardware`
> mode it detects hardware and runs perception, and vehicle modules do not
> attach. Commanding a real PX4 vehicle is opt-in (`actuation.real_vehicle:
> true` and `--real-vehicle`) and goes through a pre-arm failsafe check, typed
> approvals and pilot takeover. See [SAFETY.md](../SAFETY.md) and
> [REAL_HARDWARE.md](REAL_HARDWARE.md#real-flight-and-driving-px4-drones-and-rovers).

## Hardware

| part | tested / typical |
|---|---|
| flight controller | any PX4 board (Pixhawk 6C/6X, Cube Orange, ...) |
| companion | Raspberry Pi 5 (8 GB), NVIDIA Jetson Orin Nano/NX, any Linux SBC with Python 3.10+ |
| link | flight-controller TELEM2 → companion UART (or USB) |
| cameras | USB/UVC (RGB, FLIR Lepton on PureThermal, Boson, Seek, RealSense, OAK), Pi CSI |

PX4 parameters for TELEM2 on a companion (PX4 v1.14+): `MAV_1_CONFIG =
TELEM 2`, `MAV_1_MODE = Onboard`, `SER_TEL2_BAUD = 921600`. Check the PX4
companion-computer guide for your board.

## Install

```bash
sudo apt install -y python3-venv git
git clone <repo-url> atlas-firmware && cd atlas-firmware
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[px4,vision]"
atlasfw init                                   # writes atlasfw.yaml
```

## Share the flight controller link (mavlink-router)

Only one process can own the serial port. `mavlink-router` fans it out:

```ini
# /etc/mavlink-router/main.conf
[UartEndpoint fc]
Device = /dev/ttyAMA0
Baud = 921600

[UdpEndpoint atlasfw]
Mode = Normal
Address = 127.0.0.1
Port = 14540

[UdpEndpoint gcs]
Mode = Normal
Address = <ground station IP>
Port = 14550
```

Then in `atlasfw.yaml`: `mode: hardware` and `vehicle.mavlink:
udpin://0.0.0.0:14540`.

```bash
atlasfw detect          # flight controller, cameras, GPU, with evidence
atlasfw plan            # which perception modules bind
```

## Run as a service

```ini
# /etc/systemd/system/atlasfw.service
[Unit]
Description=Atlas Firmware
After=network-online.target mavlink-router.service

[Service]
User=pi
WorkingDirectory=/home/pi/atlas-firmware
EnvironmentFile=/home/pi/atlas-firmware/.env      # provider keys; chmod 600
ExecStart=/home/pi/atlas-firmware/.venv/bin/atlasfw chat -c atlasfw.yaml --provider ollama --model qwen3
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

For unattended use you will usually drive the firmware from your own
program instead (`atlasfw.firmware.Firmware`), since `chat` reads tasks from
a terminal.

## Docker

```bash
docker build -t atlasfw .
docker run --rm -it --network host atlasfw demo --no-mavlink          # offline demo
docker run --rm -it --network host -v $PWD/runs:/app/runs \
    -e ANTHROPIC_API_KEY atlasfw chat -c examples/configs/drone-sim.yaml --provider anthropic --max-usd 2
```

Cameras: add `--device /dev/video0`. `--network host` lets detection hear
MAVLink on UDP 14540.

## Models on the companion

- Pi 5: ONNX models with `onnxruntime` (CPU); YOLO11n at 320-640 px is practical.
- Jetson: `onnxruntime-gpu` or TensorRT exports; the compute detector reports
  `accelerator-jetson` so GPU-only modules can require it.
- Large models: run them on a ground workstation and attach over HTTP
  (`atlasfw attach mcp NAME --url http://host:port/mcp`).
- A local LLM (Ollama) on a Jetson Orin works for simple tasks; complex
  multi-step tasks go better with a frontier model over a data link.
