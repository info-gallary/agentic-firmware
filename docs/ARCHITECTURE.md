# Architecture

Atlas Firmware runs on a vehicle's **companion computer** (Raspberry Pi 5,
Jetson Orin, any Linux x86/ARM board) next to a **PX4** flight controller.
PX4 stays the flight firmware: it owns attitude control, estimation and every
failsafe (geofence, battery, link loss). Atlas Firmware is the layer above it
that decides *what to do*. That split is deliberate. If this process dies,
the vehicle is still flown by PX4 and its failsafes still act.

```
 operator task ("survey the field and report hotspots")
        │
        ▼
 ┌──────────────── atlasfw (companion computer) ─────────────────┐
 │ 1 DETECT    MAVLink · USB/V4L2 · Gazebo · declared · compute   │
 │             → HardwareInventory (devices + capabilities)       │
 │ 2 BIND      manifests whose hardware_required ⊆ capabilities   │
 │             → one MCP module per device it binds to            │
 │ 3 AGENT     any LLM provider; sees only the bound tools        │
 └────────┬───────────────────┬──────────────────┬───────────────┘
          │ MCP (stdio/http)  │                  │
   ┌──────▼──────┐    ┌───────▼───────┐   ┌──────▼────────┐
   │px4-multicop.│    │thermal-hotspot│   │ your-model    │
   │ safety      │    │ camera+model  │   │ (ONNX/HF/...) │
   │ kernel ► MAVSDK  └───────────────┘   └───────────────┘
   └──────┬──────┘
          │ MAVLink
     PX4 flight controller  (failsafes live here, never in atlasfw)
```

## Layers and rules

1. **Agent layer** (`atlasfw/agent`, `atlasfw/providers`). Calls MCP tools.
   Never sees MAVLink, raw frames, or model weights.
2. **Module layer** (`modules/*`). One MCP server + one `manifest.json` per
   capability. Modules never call each other; all coordination goes through
   the agent. Perception modules return structured JSON, never pixels.
3. **Hardware layer**. PX4 (SITL or real), cameras, sensors, the simulated
   world. Hidden behind modules.

Actuating modules screen every command through the **safety kernel**
(`atlasfw/safety.py`), constructed inside the module's own process from an
envelope file the agent cannot name, read or modify. De-escalation (`hold`,
`land`, `rtl`, `stop`) is never refused.

## 1. Detection (`atlasfw/detect`)

Each detector returns a `DetectorReport` of `Device` records
(`atlasfw/inventory.py`). Detectors:

| detector | how | confidence |
|---|---|---|
| `mavlink` | passive listen; HEARTBEAT (vehicle type, autopilot, camera/gimbal components), SYS_STATUS sensor bitmask. Never transmits. | confirmed |
| `usb` | Linux sysfs: `/sys/class/video4linux`, `/sys/bus/usb/devices`; known VID:PID table; V4L2 pixel formats (Y16 ⇒ radiometric thermal, Z16 ⇒ depth). Windows: Plug and Play query (WMI). Neither opens a camera. | confirmed / inferred |
| `gazebo` | `gz topic -l` + message types for sensor topics | confirmed (simulated) |
| `sim` | sensors the built-in simulator provides (`sim.sensors` in config) | confirmed (simulated) |
| `declared` | `hardware:` list in config, for devices with no self-identification | declared |
| `compute` | `nvidia-smi` / Jetson release file | confirmed |

Capability strings are listed in `atlasfw/inventory.py::CAPABILITIES`.

## 2. Binding (`atlasfw/runtime/binder.py`)

For every discovered manifest with `auto_attach: true`:

* attach if `hardware_required ⊆ inventory.capabilities` (and one of
  `hardware_any_of`, if given);
* if the manifest has `binds: <capability>`, create **one instance per device**
  providing it (`thermal-hotspot`, `thermal-hotspot-2`, ...), each told which
  device it owns;
* in `hardware` mode, **actuating modules are never attached** in this release
  (see `SAFETY.md`); perception modules may read real sensors;
* in `sim` mode, modules with `sim_compatible: false` are skipped.

Every skip carries a reason, shown by `atlasfw plan`.

### Environment a module receives

| variable | meaning |
|---|---|
| `ATLASFW_MODE` | `sim` or `hardware` |
| `ATLASFW_DEVICE` | JSON of the bound `Device` (`{}` if the module binds no device) |
| `ATLASFW_INVENTORY` | JSON of the full inventory summary |
| `ATLASFW_RUN_DIR` | directory for this run's logs and saved artefacts |
| `ATLASFW_RUN_ID` | run identifier, for correlating logs |
| `ATLASFW_SIM_WORLD` | scenario file (sim mode) |
| `ATLASFW_SIM_POSE` | pose file the simulated vehicle writes (sim mode) |
| `ATLASFW_ENVELOPE` | safety envelope path (actuating modules only) |
| module-specific | from manifest `entrypoint.env` and config `modules.<name>.env` |

## 3. Modules

```
modules/<name>/
  manifest.json      what it is, what hardware it needs, how to start it
  server.py          MCP server: mcp = atlasfw.mcp_compat.make_server(...)
  README.md          tools, sim vs real-hardware status, model licence
  tests/test_*.py    runs with no other module process alive
```

Tool return convention: always a JSON object with `ok: bool`. Failures:
`{"ok": false, "code": "<stable_code>", "error": "<message>"}`. A safety
refusal additionally carries `"denied_by": "safety_kernel"`.

Shipped modules:

| module | binds | tools |
|---|---|---|
| `px4-multicopter` | `px4-flight-controller` + `multirotor` | `get_telemetry`, `arm`, `takeoff`, `goto`, `hold`, `land`, `rtl` |
| `px4-rover` | `px4-flight-controller` + `ground-rover` | `get_telemetry`, `arm`, `drive_to`, `stop`, `rtl` |
| `rgb-detector` | each `rgb-camera` | `capture_frame`, `detect_objects` |
| `thermal-hotspot` | each `thermal-camera` | `capture_thermal`, `find_hotspots` |
| `hyperspectral` | each `hyperspectral-camera` | `capture_cube`, `spectral_index`, `classify_materials` |
| `mission-tools` | nothing | `offset_position`, `distance_bearing`, `survey_pattern`, `image_point_to_ground` |

Any MCP server can be attached as a module, local (`stdio`) or remote
(`http`, e.g. a model served from a GPU workstation): `atlasfw attach mcp`
probes it for its tools and writes the manifest; `atlasfw attach import`
takes a Claude Desktop / Cursor / VS Code MCP config. `atlasfw attach model`
turns a YOLO file into a detector module with no code (it `replaces` the
built-in colour detector on the same camera). `atlasfw new-module`
scaffolds a model module from `templates/model-module`, and `atlasfw.sdk`
(docs/SDK.md) writes modules -- including your own hardware, as screened
actions -- in a few lines.

### Agent loop

Besides module tools the agent always has `update_plan` (a checklist it keeps
for multi-step tasks), `hardware_inventory` and `task_complete`. Past a
history budget, the oldest tool results are replaced by stubs (the run log
keeps everything). If a run ends without an honest `task_complete` while the
aircraft is airborne, the firmware issues `rtl` and logs it as its own action.

## 4. Providers (`atlasfw/providers`)

The agent talks to one interface:

```python
provider = build_provider("anthropic", model=None, budget=Budget(max_calls=50))
resp = await provider.chat(messages, tools=[ToolDef(name, description, parameters)])
resp.content, resp.tool_calls  # [ToolCall(id, name, arguments: dict)]
```

Neutral message format:

```python
{"role": "system", "content": str}
{"role": "user", "content": str}
{"role": "assistant", "content": str, "tool_calls": [{"id", "name", "arguments": dict}]}
{"role": "tool", "tool_call_id": str, "name": str, "content": str}
```

Adapters: native Anthropic Messages API, and OpenAI-compatible
chat-completions (OpenAI, Google Gemini, xAI, Mistral, DeepSeek, Groq,
Together, OpenRouter, Fireworks, Cerebras, Ollama, LM Studio, vLLM, any
custom endpoint). Metered providers refuse to send until a spend ceiling is
set explicitly (`--max-usd` / `--max-calls`); local ones never need one.

## 5. Simulation

Two tiers, never mixed in a report:

* **kinematic** (built in): a point-mass multicopter or rover plus simulated
  sensors that render a scenario (`atlasfw/sim/world.py`) from the vehicle's
  pose. Runs anywhere Python runs, in milliseconds. A pipeline test, not a
  flight-dynamics claim.
* **PX4 SITL + Gazebo**: the real autopilot in a simulated world. The same
  modules connect over MAVSDK exactly as they would to a real vehicle.

## 6. Run-time control, approval, memory, recovery

**Model registry** (`atlasfw/registry.py`). Cards say which sensor a model
interprets and whether this package runs it: `builtin` (the algorithm ships
in a module), `adapter` (a shipped module wraps it; weights download on first
use) or `external` (a pointer; attach it yourself). Adapter modules have
`auto_attach: false`; the binder plans them separately (`plan.optional`).

**What the agent may change** (`atlasfw/agent/stack.py`): `registry_list`,
`sense_attach`, `sense_detach`, `model_enable`, `model_disable`. Only the
non-actuating modules the binder planned, plus registry adapters, are
reachable; names are looked up, never interpreted as paths or commands. A
camera that one process at a time can open (V4L2, OpenCV index, libcamera) is
handed over: enabling a model detaches the module holding it, and restores it
if the new one fails to start.

**Human approval** (`atlasfw/approval.py`): manifest `approval_required` and
config `approval.require` patterns; checked in the firmware process before the
call is sent; no terminal means no. De-escalating tools are exempt.

**Memory** (`atlasfw/memory.py`): JSONL notes with optional coordinates;
keyword and distance recall; returned labelled as past observations.

**Recovery.** If a run ends without an honest `task_complete` while airborne,
the firmware issues `rtl`. If the vehicle module does not answer, it is
restarted once; failing that, the result says `VEHICLE STATE UNKNOWN`. On
Linux the MAVSDK backend starts `mavsdk_server` itself with
`PR_SET_PDEATHSIG`, so a killed module cannot leave an orphan holding the
MAVLink port.
