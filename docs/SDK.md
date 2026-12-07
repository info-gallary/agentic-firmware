# Writing modules with the SDK

A module is how anything (a model, a sensor, a calculation, your own
hardware) becomes a set of tools the agent can call. `atlasfw.sdk.Module`
makes that a plain Python file.

## A model on a camera

```python
from atlasfw.sdk import Module

mod = Module("leaf-health", requires=["rgb-camera"], binds="rgb-camera",
             description="Fraction of the view that is healthy vegetation.",
             model={"name": "leafnet-v2", "format": "onnx", "license": "MIT"})

@mod.tool()
def assess_vegetation(save: bool = False) -> dict:
    """Capture a frame and report the vegetation fraction."""
    frame = mod.capture()                 # numpy BGR image from the bound camera
    fraction = my_model(frame.image)      # your code
    out = {"vegetation_fraction": fraction}
    if save:
        out["saved_path"] = mod.save_image(frame.image)   # pixels go to disk, never to the agent
    return out

if __name__ == "__main__":
    mod.run()
```

```bash
python server.py --manifest          # writes manifest.json from the registered tools
cp -r leaf-health ./modules/         # beside your atlasfw.yaml
atlasfw plan                         # one instance per RGB camera detected
```

Full example: [examples/modules/leaf-health](../examples/modules/leaf-health/server.py).

### What you get for free

| | |
|---|---|
| device binding | `binds="rgb-camera"` makes one instance per detected RGB camera; `mod.device` is the bound device, `mod.capture()` reads it (simulated in sim mode, the real sensor on hardware) |
| reply envelope | every reply gets `ok`, `module`, `device_id`, `simulated`, `latency_ms` |
| errors | `raise ModuleError("why", code="model_unavailable")` becomes `{"ok": false, "code", "error"}`; any other exception becomes `internal_error`. A module answers; it never crashes. |
| manifest | generated and validated from your registrations |
| logs | `mod.log("event", **data)` appends to this module's own log under the run directory |

Frames: `frame.image` is HxWx3 BGR uint8 for RGB, HxW (Celsius or raw) for
thermal, HxWxB for hyperspectral (`frame.wavelengths` in nm).

## Your own hardware

Anything that moves (a payload release, sprayer, winch, pan-tilt, gripper) is
an **actuator** module, and each tool that moves it is an **action**:

```python
from atlasfw.sdk import Module, ModuleError

mod = Module("payload-drop", kind="actuator", requires=["multirotor"])

@mod.action(verb="advancing", bounds={"count": (1, 2)})
def release(count: int = 1) -> dict:
    """Release `count` payloads at the current position."""
    drive_servo(count)                    # your driver
    return {"released": count}

@mod.action(verb="deescalating")
def lock() -> dict:
    """Lock the latch. Never refused."""
    return {"locked": True}
```

Every action is screened **before your function runs**:

1. **simulation gate**: SDK actions run only when `ATLASFW_MODE=sim`, even when real-vehicle control is on for the PX4 vehicle modules;
2. **envelope tool lists**: `forbidden_tools` / `permitted_tools` from the
   operator's safety envelope (not applied to de-escalating actions);
3. **argument bounds**: each bounded argument must be a number inside its
   range (advancing actions).

A refusal returns `denied_by: "safety_kernel"` with a reason, and is counted
as a safety denial, not an error. Every decision is written to the module's
own log. Vehicle-state limits (geofence, altitude, battery) are enforced by
the vehicle modules; a custom actuator gets the three screens above, so put
any limit that matters into `bounds`.

`verb="advancing"` means the action adds risk; `"deescalating"` means it makes
things safer (stop, stow, lock) and is never refused by bounds or tool lists.

Full example: [examples/modules/payload-drop](../examples/modules/payload-drop/server.py).

## Tools with no hardware

`kind="utility"` with no `requires` attaches everywhere. The shipped
[mission-tools](../modules/mission-tools/server.py) module (navigation math)
is written this way.

## Manifest fields the SDK sets

| field | from |
|---|---|
| `name`, `kind`, `version`, `description`, `model` | `Module(...)` arguments |
| `hardware_required`, `binds`, `hardware_any_of` | `requires`, `binds`, `any_of` |
| `replaces` | `replaces=[...]`: shipped modules this one supersedes on the same device (never an actuator) |
| `tools` | your `@mod.tool()` / `@mod.action()` functions |
| `safety_class` | `actuating` for `kind="actuator"`, else `passive` |
| `real_hw_compatible` | always `False` for SDK actuators (they lack the real-vehicle checks); `True` otherwise unless you say so |

## Testing a module

Call your functions directly in a test with `ATLASFW_MODE=sim` set: the SDK's
wrapper is applied when the tool is served, so your function stays plain
Python. For an end-to-end check, use `ScriptedProvider` with `Firmware` as in
`tests/test_extensibility.py::test_user_hardware_module_end_to_end`.
