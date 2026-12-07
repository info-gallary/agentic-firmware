"""Shared plumbing for actuating vehicle modules.

Both px4-multicopter and px4-rover are thin MCP servers over this class. It
owns the one property that matters: every actuating command goes through
`actuate()`, which asks the safety kernel BEFORE the backend is touched, and a
refusal returns without reaching the vehicle.

Configuration comes only from the environment the firmware runtime sets
(ATLASFW_DEVICE, ATLASFW_MODE, ATLASFW_ENVELOPE, ...). The agent cannot reach
any of it: there is no tool that reads, widens or reloads the envelope.
"""
from __future__ import annotations

import asyncio
import json
import os
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

from ..missionlog import Event, MissionLogger
from ..safety import SafetyEnvelope, SafetyKernel, VehicleState
from .base import ActionResult, BackendError, VehicleBackend

DENIAL_GUIDANCE = (
    "This limit is enforced outside the agent and no tool can change it. Choose a "
    "target inside the envelope, or de-escalate (hold/stop, land, rtl) -- those are "
    "never refused."
)


class VehicleService:
    def __init__(self, module_name: str, vehicle_class: str) -> None:
        self.module_name = module_name
        self.vehicle_class = vehicle_class
        self._backend: VehicleBackend | None = None
        self._kernel: SafetyKernel | None = None
        self._log: MissionLogger | None = None
        self._sampler: asyncio.Task | None = None
        self._lock = asyncio.Lock()

    # -- wiring ----------------------------------------------------------
    def _device(self) -> dict[str, Any]:
        try:
            return json.loads(os.environ.get("ATLASFW_DEVICE") or "{}")
        except json.JSONDecodeError:
            return {}

    def _build_backend(self) -> VehicleBackend:
        mode = os.environ.get("ATLASFW_MODE", "sim")
        if mode != "sim":
            # Belt and braces: the binder never attaches an actuating module in
            # hardware mode; if something starts one anyway, it does nothing.
            raise BackendError(
                f"{self.module_name} refuses to run in ATLASFW_MODE={mode!r}: this release "
                "actuates simulated vehicles only (see SAFETY.md)", code="real_hardware_blocked")
        device = self._device()
        source = device.get("source", "sim")
        address = device.get("address", {})
        if source == "sim":
            from ..sim.world import SimWorld
            from .kinematic import KinematicBackend

            world = SimWorld.load(os.environ.get("ATLASFW_SIM_WORLD") or None)
            return KinematicBackend(
                vehicle_class=self.vehicle_class,
                home=(world.home_lat, world.home_lon, world.home_alt_m),
                time_scale=float(os.environ.get("ATLASFW_SIM_TIME_SCALE", "0")),
                start_battery_pct=float(os.environ.get("ATLASFW_SIM_BATTERY", "100")),
                battery_drain_pct_per_s=float(os.environ.get("ATLASFW_SIM_DRAIN", "0.05")),
                pose_path=os.environ.get("ATLASFW_SIM_POSE") or None,
            )
        if source == "mavlink":
            from .mavsdk_backend import MavsdkBackend

            return MavsdkBackend(endpoint=address.get("mavlink"), vehicle_class=self.vehicle_class,
                                 pose_path=os.environ.get("ATLASFW_SIM_POSE") or None)
        raise BackendError(f"no vehicle backend for device source {source!r}", code="unsupported_device")

    def _build_kernel(self) -> SafetyKernel:
        path = os.environ.get("ATLASFW_ENVELOPE")
        if not path:
            # Refusing to actuate without an envelope is the point: a module that
            # quietly falls back to "no limits" is worse than one that won't start.
            raise BackendError("ATLASFW_ENVELOPE is not set; refusing to actuate without a safety envelope",
                               code="no_envelope")
        return SafetyKernel(SafetyEnvelope.load(path))

    def _build_log(self) -> MissionLogger:
        run_dir = os.environ.get("ATLASFW_RUN_DIR") or str(Path.cwd() / "runs" / "adhoc")
        run_id = os.environ.get("ATLASFW_RUN_ID", "adhoc")
        return MissionLogger.open(run_dir, f"{run_id}.module-{self.module_name}",
                                  {"module": self.module_name, "role": "module_authoritative_log"})

    async def ready(self) -> tuple[VehicleBackend, SafetyKernel, MissionLogger]:
        async with self._lock:
            if self._backend is None:
                kernel = self._build_kernel()
                log = self._build_log()
                backend = self._build_backend()
                log.emit(Event.MODULE_ATTACH, {
                    "backend": backend.name, "vehicle_class": self.vehicle_class,
                    "device": self._device().get("id"), "envelope": kernel.envelope.to_dict(),
                })
                await backend.connect(timeout_s=float(os.environ.get("ATLASFW_CONNECT_TIMEOUT", "90")))
                self._backend, self._kernel, self._log = backend, kernel, log
                hz = float(os.environ.get("ATLASFW_TELEMETRY_HZ", "2"))
                if hz > 0 and backend.name != "kinematic":
                    self._sampler = asyncio.create_task(self._sample(hz))
        return self._backend, self._kernel, self._log  # type: ignore[return-value]

    async def _sample(self, hz: float) -> None:
        while True:
            try:
                t = await self._backend.telemetry()  # type: ignore[union-attr]
                self._log.emit(Event.TELEMETRY, {  # type: ignore[union-attr]
                    "lat": t.latitude, "lon": t.longitude, "rel_alt_m": round(t.relative_altitude_m, 2),
                    "battery_pct": round(t.battery_pct, 1), "armed": t.armed, "in_air": t.in_air,
                    "mode": t.flight_mode,
                })
            except Exception:
                pass  # sampling must never disturb the control path
            await asyncio.sleep(1.0 / hz)

    # -- state -----------------------------------------------------------
    async def state(self) -> VehicleState:
        backend, _, _ = await self.ready()
        t = await backend.telemetry()
        return VehicleState(
            lat=t.latitude, lon=t.longitude, altitude_m=t.relative_altitude_m,
            battery_pct=t.battery_pct, armed=t.armed, in_air=t.in_air,
            home_lat=t.home_latitude, home_lon=t.home_longitude,
            speed_mps=t.groundspeed_mps, climb_rate_mps=t.climb_rate_mps,
            mission_elapsed_s=backend.elapsed_s,
        )

    async def telemetry_payload(self) -> dict[str, Any]:
        try:
            backend, kernel, _ = await self.ready()
        except BackendError as exc:
            return {"ok": False, "code": exc.code, "error": str(exc)}
        t = await backend.telemetry()
        state = await self.state()
        return {
            "ok": True,
            "backend": backend.name,
            "simulated": True,
            **t.to_dict(),
            "mission_elapsed_s": round(state.mission_elapsed_s, 1),
            "advisories": kernel.advisories(state),
        }

    # -- the choke point -------------------------------------------------
    async def actuate(self, tool: str, args: dict[str, Any],
                      action: Callable[[VehicleBackend], Awaitable[ActionResult]]) -> dict[str, Any]:
        try:
            backend, kernel, log = await self.ready()
        except BackendError as exc:
            return {"ok": False, "code": exc.code, "error": str(exc)}
        call_id = uuid.uuid4().hex[:12]
        state = await self.state()
        verdict = kernel.evaluate(tool, args, state)
        log.safety_decision(call_id, tool, {
            **verdict.to_dict(), "args": args,
            "advisories_active": [a["code"] for a in kernel.advisories(state)],
            "battery_pct": round(state.battery_pct, 1),
        })
        if not verdict.allowed:
            return {
                "ok": False, "denied_by": "safety_kernel", "code": verdict.code.value,
                "reason": verdict.reason, "envelope_digest": verdict.envelope_digest,
                "guidance": DENIAL_GUIDANCE,
            }
        try:
            result = await action(backend)
        except BackendError as exc:
            log.tool_result(call_id, tool, None, ok=False, latency_ms=0.0, error=str(exc))
            return {"ok": False, "code": exc.code, "error": str(exc)}
        except Exception as exc:  # unexpected: must still not crash the module
            log.tool_result(call_id, tool, None, ok=False, latency_ms=0.0, error=repr(exc))
            return {"ok": False, "code": "internal_error", "error": str(exc)}
        payload = result.to_dict()
        log.tool_result(call_id, tool, payload, ok=True, latency_ms=0.0)
        return payload
