# Contributing

Thank you for helping. A few rules keep the firmware trustworthy.

## Ground rules

1. **Modules never call other modules.** All coordination goes through the
   agent. A module that needs another module's data is two tools and an agent
   decision, not an import.
2. **Perception returns structured JSON, never pixels**, into agent context.
   Save frames to the run directory and return a path if they are needed.
3. **No tool may override a failsafe.** No `set_param`, no geofence or
   battery override, no way to read or change the safety envelope.
4. **Every actuating verb is screened by the kernel.** A new vehicle verb must
   be declared to `SafetyKernel(advancing=...)` or `deescalating=...`; an
   undeclared one is refused (fail closed), by design.
5. **Never fabricate detections.** If a model or sensor is unavailable, return
   `{"ok": false, "code": "model_unavailable", ...}`.
6. **Do not add a real-hardware command path** without a design review against
   [SAFETY.md](SAFETY.md).

## Adding hardware IDs

Only add USB VID:PID entries you have verified on the physical device
(`lsusb`). A wrong entry "confirms" hardware that is not there.

## Tests

```bash
python -m pytest
```

Tests must run offline: no simulator, no network, no API keys, no other
module's process alive. Use `ScriptedProvider` for agent behaviour and the
kinematic backend for vehicles.
