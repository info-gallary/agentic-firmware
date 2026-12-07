"""MAVSDK backend: PX4 (SITL, or a real vehicle when authorised) for multirotors and rovers.

ONE CLIENT, PARAMETERISED ENDPOINT
----------------------------------
There is exactly one implementation. Moving from SITL to a real vehicle is a
change of connection URL, never a fork of this file.

SIMULATION BY DEFAULT, REAL ONLY WHEN THE FIRMWARE AUTHORISED IT
------------------------------------------------------------------
With `real_vehicle=False` (the default, and always in sim mode)
`_assert_simulation_endpoint` refuses any endpoint that is not loopback
UDP/TCP: a serial port or an off-machine address raises before a socket is
opened. `real_vehicle=True` is passed only by the vehicle service, and only
when the firmware started it for a real vehicle (hardware mode, the config
switch and the per-run flag; see SAFETY.md). Then any MAVLink endpoint is
accepted (serial, telemetry radio, mavlink-router UDP), and two safeguards
switch on here: `preflight()` reads PX4's failsafe parameters before arming,
and a TakeoverMonitor lets go of the vehicle the moment a pilot takes it.

TELEMETRY IS CACHED, NEVER POLLED ON DEMAND
-------------------------------------------
Background subscriptions keep a state cache warm and `telemetry()` returns
instantly, so tool latency does not depend on stream rates.
"""
from __future__ import annotations

import asyncio
import math
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

from ..geo import haversine_m
from .base import ActionResult, BackendError, Telemetry, VehicleBackend
from .preflight import PreflightReport, evaluate, read_health, read_params
from .takeover import TakeoverMonitor

DEFAULT_ENDPOINT = "udpin://0.0.0.0:14540"
_LOOPBACK_HOSTS = {"", "0.0.0.0", "127.0.0.1", "localhost", "::", "::1"}
_SIM_SCHEMES = {"udp", "udpin", "udpout", "tcp", "tcpin", "tcpout"}
_REAL_SCHEMES = _SIM_SCHEMES | {"serial"}


def _assert_simulation_endpoint(url: str) -> None:
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme not in _SIM_SCHEMES or host not in _LOOPBACK_HOSTS:
        raise BackendError(
            f"endpoint {url!r} could address a real vehicle (scheme {scheme!r}, host {host!r}). "
            "This release actuates simulated vehicles only; see SAFETY.md.",
            code="real_hardware_blocked",
        )


def _assert_mavlink_endpoint(url: str) -> None:
    scheme = (urlparse(url).scheme or "").lower()
    if scheme not in _REAL_SCHEMES:
        raise BackendError(f"unsupported MAVLink endpoint {url!r}: use serial://, udpin://, udpout:// "
                           "or tcpout://", code="bad_endpoint")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn_server(url: str):
    """Start mavsdk_server so that it cannot outlive this module (Linux).

    MAVSDK-Python starts mavsdk_server as an ordinary child. If the module is
    killed, that child survives, keeps the MAVLink port, and a restarted module
    ends up talking through the orphan: commands still reach the vehicle but its
    telemetry no longer updates. PR_SET_PDEATHSIG makes the kernel kill the
    server with its parent. Elsewhere, returns None and MAVSDK's own start is used.
    """
    if os.name != "posix":
        return None
    try:
        import ctypes

        import mavsdk.bin
    except ImportError:
        return None
    exe = Path(mavsdk.bin.__file__).parent / "mavsdk_server"
    if not exe.is_file():
        return None
    libc = ctypes.CDLL(None, use_errno=True)

    def die_with_parent() -> None:
        libc.prctl(1, int(signal.SIGKILL))       # PR_SET_PDEATHSIG

    port = _free_port()
    proc = subprocess.Popen([str(exe), "-p", str(port), url], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, preexec_fn=die_with_parent)
    return proc, port


def _spellings(url: str) -> tuple[str, ...]:
    """MAVSDK v2 renamed udp:// to udpin://; accept either spelling."""
    if url.startswith("udp://"):
        port = urlparse(url).port or 14540
        return (f"udpin://0.0.0.0:{port}", url)
    return (url,)


class MavsdkBackend(VehicleBackend):
    name = "px4-sitl"          # "px4" for a real vehicle (set per instance)
    arm_confirm_s = 10.0       # telemetry must report armed within this

    def __init__(self, endpoint: str | None = None, vehicle_class: str = "multirotor",
                 mavsdk_server_port: int = 50051, poll_hz: float = 5.0,
                 pose_path: str | None = None, real_vehicle: bool = False,
                 latch_path: str | None = None) -> None:
        self.vehicle_class = vehicle_class
        self.real_vehicle = bool(real_vehicle)
        self.name = "px4" if self.real_vehicle else "px4-sitl"
        self.takeover = (TakeoverMonitor(latch_path, vehicle_class) if self.real_vehicle else None)
        # In sim mode the vehicle's pose is published for scenario-rendered
        # sensors (e.g. a simulated thermal camera on a Gazebo airframe that
        # has none), exactly as the kinematic backend does.
        self._pose_path = pose_path
        self._pose_written = 0.0
        self._battery_seen = False
        self._endpoint = endpoint or DEFAULT_ENDPOINT
        if self.real_vehicle:
            _assert_mavlink_endpoint(self._endpoint)
        else:
            _assert_simulation_endpoint(self._endpoint)
        self._server_port = mavsdk_server_port
        self._poll = 1.0 / max(0.5, poll_hz)
        self._drone = None
        self._server: subprocess.Popen | None = None
        self._tasks: list[asyncio.Task] = []
        self._t0 = time.monotonic()
        self._home_abs_alt: float | None = None
        self._state = Telemetry(vehicle_class=vehicle_class)

    # -- lifecycle -----------------------------------------------------------
    async def connect(self, timeout_s: float = 60.0, require_position: bool = True) -> None:
        """Connect and fill the telemetry cache. `require_position=False` is for the
        read-only pre-arm check on a bench, where no GPS fix is not an error but a
        failed check to report."""
        try:
            from mavsdk import System
        except ImportError as exc:
            raise BackendError("mavsdk is not installed: pip install 'atlas-firmware[px4]'",
                               code="missing_dependency") from exc
        last: Exception | None = None
        for url in _spellings(self._endpoint):
            spawned = _spawn_server(url)
            try:
                if spawned:
                    self._server, port = spawned
                    drone = System(mavsdk_server_address="localhost", port=port)
                    await drone.connect()
                else:
                    drone = System(port=self._server_port)
                    await drone.connect(system_address=url)
                await asyncio.wait_for(self._until_connected(drone), timeout=timeout_s)
            except Exception as exc:  # try the other spelling
                last = exc
                self._stop_server()
                continue
            self._drone = drone
            break
        if self._drone is None:
            raise BackendError(f"no PX4 heartbeat on {self._endpoint} within {timeout_s:.0f}s ({last})",
                               code="connect_timeout")
        if not require_position:
            self._subscribe()
            return
        try:
            await asyncio.wait_for(self._until_position_ok(), timeout=timeout_s)
        except asyncio.TimeoutError as exc:
            raise BackendError(f"no global position/home fix within {timeout_s:.0f}s",
                               code="no_gps_fix") from exc
        self._subscribe()
        # Health OK does not mean the cache is filled: the subscriptions have
        # only just started. Answering telemetry now would report no position
        # and a default battery, so wait for real values -- and refuse to come
        # up without them, rather than let the kernel judge an empty state.
        if not await self._settle(lambda s: s.latitude is not None and s.home_latitude is not None
                                  and self._battery_seen, min(timeout_s, 20.0)):
            missing = [n for n, ok in (("position", self._state.latitude is not None),
                                       ("home", self._state.home_latitude is not None),
                                       ("battery", self._battery_seen)) if not ok]
            raise BackendError(f"telemetry streams did not deliver {', '.join(missing)}",
                               code="telemetry_unavailable")
        self._t0 = time.monotonic()

    @staticmethod
    async def _until_connected(drone) -> None:
        async for state in drone.core.connection_state():
            if state.is_connected:
                return

    async def _until_position_ok(self) -> None:
        async for health in self._drone.telemetry.health():
            if health.is_global_position_ok and health.is_home_position_ok:
                return

    def _subscribe(self) -> None:
        d, s = self._drone, self._state

        async def pos():
            async for p in d.telemetry.position():
                s.latitude, s.longitude = p.latitude_deg, p.longitude_deg
                s.relative_altitude_m, s.absolute_altitude_m = p.relative_altitude_m, p.absolute_altitude_m
                self._publish_pose()

        async def bat():
            async for b in d.telemetry.battery():
                s.battery_pct = _battery_percent(b.remaining_percent)
                s.battery_voltage_v = b.voltage_v
                self._battery_seen = True

        watch = self.takeover

        async def armed():
            async for a in d.telemetry.armed():
                s.armed = a
                if watch:
                    watch.observe(armed=a)

        async def in_air():
            async for a in d.telemetry.in_air():
                s.in_air = a
                if watch:
                    watch.observe(in_air=a)

        async def mode():
            async for m in d.telemetry.flight_mode():
                s.flight_mode = str(m)
                if watch:
                    watch.observe(mode=str(m))

        async def home():
            async for h in d.telemetry.home():
                s.home_latitude, s.home_longitude = h.latitude_deg, h.longitude_deg
                self._home_abs_alt = h.absolute_altitude_m

        async def vel():
            async for v in d.telemetry.velocity_ned():
                s.groundspeed_mps = math.hypot(v.north_m_s, v.east_m_s)
                s.climb_rate_mps = -v.down_m_s

        async def heading():
            async for h in d.telemetry.heading():
                s.heading_deg = h.heading_deg

        async def gps():
            async for g in d.telemetry.gps_info():
                s.gps_satellites, s.gps_fix = g.num_satellites, str(g.fix_type)

        s.connected = True
        for fn in (pos, bat, armed, in_air, mode, home, vel, heading, gps):
            self._tasks.append(asyncio.create_task(_guarded(fn)))

    def _publish_pose(self) -> None:
        now = time.monotonic()
        if not self._pose_path or now - self._pose_written < 0.2:
            return
        self._pose_written = now
        s = self._state
        try:
            from ..sim.world import Pose, write_pose

            write_pose(self._pose_path, Pose(s.latitude, s.longitude, max(0.0, s.relative_altitude_m),
                                             s.heading_deg, self.vehicle_class))
        except (OSError, TypeError):
            pass

    async def close(self) -> None:
        for t in self._tasks:
            t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        self._state.connected = False
        self._drone = None
        self._stop_server()

    def _stop_server(self) -> None:
        if self._server is not None:
            self._server.terminate()
            try:
                self._server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._server.kill()
            self._server = None

    async def telemetry(self) -> Telemetry:
        return self._state

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self._t0

    def _require(self):
        if self._drone is None:
            raise BackendError("not connected to vehicle", code="not_connected")
        return self._drone

    # -- real-vehicle safeguards -----------------------------------------------
    @property
    def override_reason(self) -> str | None:
        """Set once a pilot has taken the vehicle; the firmware then commands nothing."""
        return self.takeover.reason if self.takeover else None

    def _commanding(self) -> None:
        if self.takeover:
            self.takeover.commanding()

    async def preflight(self, envelope) -> PreflightReport:
        """Read PX4's failsafe parameters and health (reads only) and judge them."""
        d = self._require()
        return evaluate(await read_params(d), envelope, self.vehicle_class, await read_health(d))

    async def _settle(self, predicate, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.override_reason:
                # A pilot took the vehicle mid-command: stop waiting on it.
                raise BackendError(f"pilot has control: {self.override_reason}", code="pilot_override")
            if predicate(self._state):
                return True
            await asyncio.sleep(self._poll)
        return predicate(self._state)

    async def _apply_speed(self, speed_mps: float | None) -> None:
        """Best effort: not every MAVSDK release exposes a speed setter."""
        if speed_mps is None:
            return
        setter = getattr(self._drone.action, "set_current_speed", None)
        if setter is not None:
            try:
                await setter(float(speed_mps))
            except Exception:
                pass

    # -- verbs ---------------------------------------------------------------
    async def arm(self) -> ActionResult:
        d = self._require()
        try:
            await d.action.arm()
        except Exception as exc:
            raise BackendError(_reason(exc), code="arm_rejected") from exc
        # PX4 acknowledging the command is not the vehicle being armed: report
        # "armed" only once telemetry says so (found when a frozen simulator
        # acknowledged arming and then stopped reporting).
        if not await self._settle(lambda s: s.armed, self.arm_confirm_s):
            raise BackendError(f"PX4 accepted the arm command, but telemetry did not report the vehicle "
                               f"armed within {self.arm_confirm_s:g} s; the link or the autopilot may "
                               "have stalled. Check the vehicle before retrying.", code="arm_unconfirmed")
        return ActionResult(True, "armed")

    async def hold(self) -> ActionResult:
        d = self._require()
        self._commanding()
        try:
            await d.action.hold()
        except Exception as exc:
            raise BackendError(_reason(exc), code="hold_rejected") from exc
        return ActionResult(True, "holding position" if self._state.in_air else "stopped")

    async def rtl(self, timeout_s: float = 600.0) -> ActionResult:
        d = self._require()
        if self.vehicle_class == "multirotor" and not self._state.in_air:
            return ActionResult(True, "already on the ground")
        self._commanding()
        try:
            await d.action.return_to_launch()
        except Exception as exc:
            raise BackendError(_reason(exc), code="rtl_rejected") from exc
        if self.vehicle_class == "multirotor":
            if not await self._settle(lambda s: not s.in_air, timeout_s):
                raise BackendError(f"did not complete return within {timeout_s:.0f}s", code="rtl_timeout")
            return ActionResult(True, "returned to launch and landed")
        home = (self._state.home_latitude, self._state.home_longitude)

        def at_home(s: Telemetry) -> bool:
            return (s.latitude is not None and home[0] is not None
                    and haversine_m(s.latitude, s.longitude, home[0], home[1]) < 3.0)
        if not await self._settle(at_home, timeout_s):
            raise BackendError(f"did not reach launch within {timeout_s:.0f}s", code="rtl_timeout")
        return ActionResult(True, "returned to launch")

    async def takeoff(self, altitude_m: float, timeout_s: float = 60.0) -> ActionResult:
        if self.vehicle_class != "multirotor":
            return await super().takeoff(altitude_m)
        d = self._require()
        self._commanding()
        try:
            await d.action.set_takeoff_altitude(float(altitude_m))
            await d.action.takeoff()
        except Exception as exc:
            raise BackendError(_reason(exc), code="takeoff_rejected") from exc
        target = float(altitude_m)
        if not await self._settle(lambda s: s.relative_altitude_m >= target * 0.95, timeout_s):
            raise BackendError(f"did not reach {target:.1f} m within {timeout_s:.0f}s "
                               f"(at {self._state.relative_altitude_m:.1f} m)", code="takeoff_timeout")
        # PX4 stays in TAKEOFF briefly after the climb; a goto sent during that
        # transition is dropped. Hand the agent a vehicle ready for its next move.
        await self._settle(lambda s: "takeoff" not in s.flight_mode.lower(), 15.0)
        return ActionResult(True, f"reached {self._state.relative_altitude_m:.1f} m above home",
                            {"relative_altitude_m": round(self._state.relative_altitude_m, 2)})

    async def goto(self, latitude: float, longitude: float, altitude_m: float,
                   speed_mps: float | None = None, timeout_s: float = 180.0) -> ActionResult:
        if self.vehicle_class != "multirotor":
            return await super().goto(latitude, longitude, altitude_m)
        d = self._require()
        if not self._state.in_air:
            raise BackendError("cannot navigate before takeoff", code="not_in_air")
        if self._home_abs_alt is None:
            raise BackendError("home altitude unknown", code="no_home_reference")
        await self._apply_speed(speed_mps)
        start = time.monotonic()
        self._commanding()
        try:
            await d.action.goto_location(float(latitude), float(longitude),
                                         self._home_abs_alt + float(altitude_m), float("nan"))
        except Exception as exc:
            raise BackendError(_reason(exc), code="goto_rejected") from exc

        def arrived(s: Telemetry) -> bool:
            return (s.latitude is not None
                    and haversine_m(s.latitude, s.longitude, latitude, longitude) <= 1.5
                    and abs(s.relative_altitude_m - float(altitude_m)) <= 1.5)
        if not await self._settle(arrived, timeout_s):
            raise BackendError(f"did not arrive within {timeout_s:.0f}s", code="goto_timeout")
        return ActionResult(True, "arrived", {"duration_s": round(time.monotonic() - start, 1),
                                              "relative_altitude_m": round(self._state.relative_altitude_m, 2)})

    async def land(self, timeout_s: float = 300.0) -> ActionResult:
        if self.vehicle_class != "multirotor":
            return await super().land()
        d = self._require()
        if not self._state.in_air:
            return ActionResult(True, "already on the ground")
        self._commanding()
        try:
            await d.action.land()
        except Exception as exc:
            raise BackendError(_reason(exc), code="land_rejected") from exc
        if not await self._settle(lambda s: not s.in_air, timeout_s):
            raise BackendError(f"still airborne after {timeout_s:.0f}s", code="land_timeout")
        return ActionResult(True, "landed")

    async def drive_to(self, latitude: float, longitude: float,
                       speed_mps: float | None = None, timeout_s: float = 300.0) -> ActionResult:
        if self.vehicle_class != "ground-rover":
            return await super().drive_to(latitude, longitude)
        d = self._require()
        if not self._state.armed:
            raise BackendError("arm the rover before driving", code="not_armed")
        await self._apply_speed(speed_mps)
        alt = self._home_abs_alt if self._home_abs_alt is not None else self._state.absolute_altitude_m
        start = time.monotonic()
        self._commanding()
        try:
            # DO_REPOSITION; PX4 rovers follow it in their auto position mode.
            await d.action.goto_location(float(latitude), float(longitude), float(alt), float("nan"))
        except Exception as exc:
            raise BackendError(_reason(exc), code="drive_rejected") from exc

        def arrived(s: Telemetry) -> bool:
            return s.latitude is not None and haversine_m(s.latitude, s.longitude, latitude, longitude) <= 2.0
        if not await self._settle(arrived, timeout_s):
            raise BackendError(f"did not arrive within {timeout_s:.0f}s", code="drive_timeout")
        return ActionResult(True, "arrived", {"duration_s": round(time.monotonic() - start, 1)})


async def _guarded(fn) -> None:
    try:
        await fn()
    except asyncio.CancelledError:
        raise
    except Exception:
        return  # a dead stream degrades the cache; hold/land/rtl keep working


def _battery_percent(value) -> float:
    """MAVSDK reported 0..1 in old releases and 0..100 in new ones."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 100.0
    return float(value) * 100.0 if value <= 1.0 else float(value)


def _reason(exc: Exception) -> str:
    result = getattr(exc, "_result", None)
    return f"{type(exc).__name__}: {getattr(result, 'result_str', None) or exc}"
