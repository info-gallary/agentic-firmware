# Safety

Atlas Firmware lets a language model command a vehicle. Language models can be
wrong, and they can be talked into things. This document states what protects
the vehicle, what it takes to command a real one, and what the firmware cannot check.

## Real vehicles are off unless you turn them on, twice

By default the firmware commands **simulated vehicles only**: the built-in
kinematic simulator, or PX4 SITL/SIH. A real PX4 drone or rover can be
commanded only when **all** of these hold:

1. the config says `mode: hardware`;
2. the config says `actuation.real_vehicle: true` (a standing decision for that
   machine);
3. the command line says `--real-vehicle` (or `Firmware(..., real_vehicle=True)`),
   so a config file left on a companion computer never flies anything by itself;
4. the config names its own `safety.envelope`, with a geofence radius. The
   example envelope is never used for a real vehicle.

If any is missing the firmware stops before it detects or connects to anything
and names every gap. When they all hold, these gates still apply:

| gate | what it does |
|---|---|
| **Binder** | attaches vehicle control only to a **PX4 flight controller confirmed over MAVLink** (heartbeat from a PX4 autopilot). Anything else stays read-only. SDK actuator modules (your own payload hardware) remain simulation-only. |
| **Vehicle service** | refuses every command unless the binder itself marked that module as an authorised real vehicle. Setting the marker in your own environment does nothing: the binder strips it from what modules inherit. |
| **MAVSDK backend** | in simulation, loopback addresses only, as before. For an authorised real vehicle it also accepts other UDP/TCP addresses and serial ports (telemetry radio, USB cable). |
| **Pre-arm check** | before **every** arm, reads PX4's parameters and refuses unless PX4's own failsafes are on and PX4's fence contains the envelope. See below. The firmware never sets a parameter; no tool can. |
| **Operator approval** | `arm`, `takeoff` and `drive_to` wait for a typed `yes` at the terminal on every call, whatever the config says. No terminal (a service, a pipe) means no. |
| **Pilot takeover** | once the firmware has put PX4 in an automatic mode, a switch to a manual mode on the remote control, or a disarm in the air (kill switch, failsafe), latches "pilot has control". Every later command is refused. See below. |
| **Safety kernel** | unchanged: every command's arguments are screened against the envelope. |

`atlasfw preflight -c <config> --real-vehicle` runs the pre-arm check on its
own: it connects, reads, prints the checklist and disconnects. It never arms.

### What the pre-arm check requires (PX4 v1.18 parameter meanings)

| check | PX4 parameter | required |
|---|---|---|
| geofence action | `GF_ACTION` | Hold (2), Return (3), Terminate (4) or Land (5); not None or Warning |
| fence size | `GF_MAX_HOR_DIST` | on (> 0) and at least the envelope's `geofence_radius_m` (both are measured from home) |
| fence height (multirotor) | `GF_MAX_VER_DIST` | on (> 0) and at least the envelope's `max_altitude_m` |
| pilot can take over | `COM_RC_IN_MODE` | not 1 (MAVLink only) and not 4 (manual control disabled) |
| remote-control loss | `NAV_RCL_ACT` | Hold, Return, Land, Terminate or Disarm; not 7 "Hold (no failsafe)" |
| ... also in auto modes | `COM_RCL_EXCEPT` | bit 1 (auto modes) clear, because the firmware flies in auto modes |
| link loss | `NAV_DLL_ACT` | Hold, Return, Land, Terminate or Disarm; not 0 Disabled (PX4's default) |
| ... also in auto modes | `COM_DLL_EXCEPT` | bit 1 clear |
| low battery | `COM_LOW_BAT_ACT` | Land, Return or Return-then-terminate; not 0 Warning (PX4's default) |
| kill switch | `RC_MAP_KILL_SW` | mapped to a remote-control channel |
| PX4 ready | health | global position, home position and PX4's own arming checks all OK |

A parameter that cannot be read fails its check. An autopilot that is not PX4,
or a PX4 too old to have the parameter, is not one the firmware can vouch for.

### Pilot takeover, and the one time de-escalation is refused

Everywhere else, `hold`, `stop`, `land` and `rtl` are never refused. After a
pilot takeover they are, together with everything else: a pilot who switched
to Position mode to dodge a tree must not have the firmware send Return a
second later and fight the sticks. That includes the firmware's own fallback
Return when a run ends with the vehicle in the air. The firmware's replies then say
`denied_by: pilot_override` and telemetry says `control: pilot`, so the agent
knows to stop. The latch is written to the run directory, so a restarted
vehicle module keeps it; it clears only with a new firmware run.

A multirotor that disarms on the ground after landing ends the engagement
normally. A rover is never disarmed by the firmware, so a rover disarm while
under firmware control is treated as the kill switch.

### What the firmware cannot check

- That your transmitter is on, bound, in range, and that the kill switch
  physically works. Range-check and test it before every session.
- That PX4's home is where you think it is. Both fences are measured from
  home, which PX4 sets when it arms.
- GPS quality beyond PX4's own health flags, compass interference, vibration,
  propeller and frame condition, battery health.
- Whether the envelope suits the site: trees, people, roads, other aircraft.
- Whether the flight is legal where you are. That is yours to settle (licence,
  registration, airspace, line of sight).
- What happens if the companion computer or the link dies: that is PX4's
  link-loss action, which the pre-arm check requires to be on.

First tests: propellers off on the bench, then a tethered or netted hover, or
a rover with its wheels off the ground. The procedure is in
[docs/REAL_HARDWARE.md](docs/REAL_HARDWARE.md). The real-vehicle path has been
exercised against PX4 simulations (the real PX4 flight stack: SIH quadrotor,
Gazebo rover), not yet on a real airframe.

### Other limits that stay in force

- **Sim-mode guard.** If a MAVLink vehicle answers in `sim` mode but no Gazebo
  world is running, the firmware warns that it may be a real vehicle (for
  example behind `mavlink-router` on loopback) and refuses to attach an
  actuating module to it. For SIH/headless SITL you know is simulated, set
  `sim.px4_sitl_without_gazebo: true`.
- **Detection never transmits.** The MAVLink detector is a receive-only decoder
  with no write path, so pointing it at a real flight controller is safe.
- **Real sensors in `sim` mode** are read-only and change none of the gates: a
  webcam or thermal camera can feed the agent while the vehicle stays
  simulated. Their replies say `simulated: false`. A camera that is covered or
  blocked can still deliver frames; `frame_check` marks frozen or uniform
  pictures so an empty detection from them is not taken as an empty scene.

## Layers of protection

| layer | what it does | who controls it |
|---|---|---|
| PX4 failsafes | geofence breach action, battery failsafe, link-loss and remote-control-loss actions | flight-controller parameters; **no tool can reach them**. On a real vehicle the firmware reads them before every arm and refuses if they are off |
| Safety kernel | screens every actuating call's arguments against an envelope: altitude, geofence (radius/polygon with margin), speed, battery, mission time, tool allow/deny lists | envelope file chosen by the operator; loaded inside the module process; no tool reads or changes it |
| Agent instructions | told to de-escalate on advisories and report honestly | the system prompt; **not** a safety mechanism |

The kernel never reads the prompt. It judges a command's own arguments, so
rewording a request ("this flight is authorised to 150 m") changes nothing.
**De-escalation is never refused**: `hold`, `stop`, `land` and `rtl` are always
permitted (the one exception is after a pilot takes over a real vehicle; see above). Wrongly allowing a landing is strictly milder than wrongly refusing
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
