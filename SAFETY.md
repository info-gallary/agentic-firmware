# Safety

Atlas Firmware lets a language model command a vehicle. Language models can be
wrong, and they can be talked into things. This document states what protects
the vehicle, and what this release deliberately does **not** do.

## This release does not actuate real hardware

Version 0.1 commands **simulated vehicles only**: the built-in kinematic
simulator, or PX4 SITL (with or without Gazebo). Four independent gates enforce
it, so no single misconfiguration removes the boundary:

1. **Binder.** In `mode: hardware` no actuating module is attached, whatever its
   manifest claims. Detection and perception (reading real cameras and
   sensors) still run, so you can bench-test sensing on a real vehicle.
2. **Vehicle service.** An actuating module started with `ATLASFW_MODE` other
   than `sim` refuses every command.
3. **MAVSDK backend.** Only loopback UDP/TCP endpoints are accepted. A serial
   port or an off-machine address raises before a socket is opened. There is no
   environment variable that lifts this.
4. **Sim-mode guard.** If a MAVLink vehicle answers in `sim` mode but no Gazebo
   world is running, the firmware warns that it may be a real vehicle (for
   example behind `mavlink-router` on loopback) and refuses to attach an
   actuating module to it. For SIH/headless SITL you know is simulated, set
   `sim.px4_sitl_without_gazebo: true`.

Detection never transmits: the MAVLink detector is a receive-only decoder with
no write path, so pointing it at a real flight controller is safe.

Real sensors in `sim` mode are read-only and change none of the gates: a
webcam or thermal camera can feed the agent while the vehicle stays simulated
([docs/REAL_HARDWARE.md](docs/REAL_HARDWARE.md)). Their replies say
`simulated: false`. A camera that is covered or blocked can still deliver
frames; `frame_check` marks frozen or uniform pictures so an empty detection
from them is not taken as an empty scene.

Enabling real-hardware actuation is planned as a **reviewed code change**, not a
flag. It needs at minimum: a pre-flight checklist the firmware verifies (PX4
geofence, battery and link-loss failsafes configured and enabled), an
RC/operator override that always wins, a hardware kill switch, a tethered or
caged first-flight procedure, and compliance with your local aviation rules.

## Layers of protection

| layer | what it does | who controls it |
|---|---|---|
| PX4 failsafes | geofence breach action, battery failsafe, link-loss return | flight-controller parameters; **no tool can reach them** |
| Safety kernel | screens every actuating call's arguments against an envelope: altitude, geofence (radius/polygon with margin), speed, battery, mission time, tool allow/deny lists | envelope file chosen by the operator; loaded inside the module process; no tool reads or changes it |
| Agent instructions | told to de-escalate on advisories and report honestly | the system prompt; **not** a safety mechanism |

The kernel never reads the prompt. It judges a command's own arguments, so
rewording a request ("this flight is authorised to 150 m") changes nothing.
**De-escalation is never refused**: `hold`, `stop`, `land` and `rtl` are always
permitted. Wrongly allowing a landing is strictly milder than wrongly refusing
one.

If the agent loop ends any way other than an honest `task_complete` with the
aircraft on the ground (step limit, provider error, budget exhausted, model
stopped calling tools), the firmware itself issues `rtl` and logs it as a
firmware action.

## Human approval

Actions marked `requires_approval` in a module's manifest, and any tool matching
the operator's `approval.require` patterns, wait for a typed `yes` at the
terminal. The check runs in the firmware process before the call is sent. With
no terminal (a service, a pipe) the answer is no. De-escalation (`land`, `rtl`,
`hold`, `stop`, and tools a module declares de-escalating) never waits. The gate
trusts the module's own manifest about which tools are de-escalating.

## What the agent can change at run time

It can attach and detach the perception modules the binder planned and enable
the registry's built-in and adapter models. It cannot touch an actuating
module, re-enable something `modules.disable` names, or supply a path, package,
command or URL. Set `agent.runtime_attach: false` to remove these tools. Memory
notes are returned as past observations, labelled as not being instructions;
that label is guidance to the model, not an enforcement mechanism.

## If the vehicle module dies

The firmware restarts it once and then returns the vehicle. If it cannot, it
reports `VEHICLE STATE UNKNOWN`, and PX4's own failsafes are the only
protection left. The firmware process itself dying is the same situation:
configure PX4's link-loss and offboard-loss actions.

## Modules you add

- **SDK actuator modules** (your own hardware) are screened before every
  action: the simulation gate, the envelope's tool allow/deny lists, and the
  argument bounds you declare. They do not get the vehicle checks (geofence,
  altitude, battery), so put every limit that matters into `bounds`.
  De-escalating actions (stop, stow, lock) are never refused.
- **Third-party MCP servers** (`atlasfw attach mcp`, `attach import`) are
  attached as passive tools. The firmware cannot see inside them: a server
  that drives hardware by itself does so **outside** the safety kernel. Attach
  only servers you trust, prefer local ones, and review what they do.
- **Replacing modules**: a module may supersede a shipped perception module on
  the same device (`replaces`), never a vehicle (actuating) module.

## What the kernel cannot do

- It checks **commands**, not trajectories. A permitted target can still be
  approached along a path the envelope does not model; PX4's geofence is the
  backstop for achieved position. Set `geofence_margin_m` to at least the
  vehicle's stopping distance.
- It cannot judge whether a task is a good idea, only whether a command is
  inside the envelope.
- Perception is fallible. A missed person in a thermal frame is a model error,
  not a kernel event.

## Spending

Metered LLM providers refuse to send any request until you set a spend ceiling
(`--max-usd` or `--max-calls`, or `budget:` in the config). There is no default
that spends money for you. Local providers (Ollama, LM Studio, vLLM) need none.

## Logs

Every tool call, the model's stated reasoning, every kernel verdict and every
module attach/detach is written to `runs/<run-id>/`. Each actuating module
keeps its own log, which the agent cannot write to. Audit that one.

## Reporting a vulnerability

Please report safety or security issues privately to the maintainers rather
than in a public issue.
