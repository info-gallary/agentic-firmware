"""Built-in kinematic vehicle: a point-mass multirotor or rover.

Runs anywhere Python runs, deterministically, in milliseconds by default. It
exists so the whole firmware -- detection, binding, agent, safety kernel,
perception -- can be exercised with no PX4 install and no hardware. It is a
pipeline test, not a flight-dynamics claim; runs on it are labelled
`kinematic` in every log so they are never mistaken for PX4 results.

After every manoeuvre the vehicle publishes its pose to the sim-world pose
file, which is how simulated sensors know what is in view.

TIME: manoeuvres advance a simulated clock analytically (a 20 m climb at
3 m/s advances it 6.67 s) and drain battery accordingly. `time_scale` > 0
additionally sleeps that fraction of real time, for watchable demos.
"""
from __future__ import annotations

import asyncio

from ..geo import bearing_deg, destination, haversine_m
from ..sim.world import Pose, write_pose
from .base import ActionResult, BackendError, Telemetry, VehicleBackend

DEFAULT_HOME = (47.397742, 8.545594, 488.0)   # PX4 SITL's default home


class KinematicBackend(VehicleBackend):
    name = "kinematic"

    def __init__(
        self,
        vehicle_class: str = "multirotor",
        home: tuple[float, float, float] = DEFAULT_HOME,
        cruise_speed_mps: float | None = None,
        climb_rate_mps: float = 3.0,
        descent_rate_mps: float = 1.5,
        battery_drain_pct_per_s: float = 0.05,
        start_battery_pct: float = 100.0,
        time_scale: float = 0.0,
        pose_path: str | None = None,
        steps_per_leg: int = 1,
    ) -> None:
        if vehicle_class not in ("multirotor", "ground-rover"):
            raise ValueError(f"kinematic backend supports multirotor and ground-rover, not {vehicle_class!r}")
        self.vehicle_class = vehicle_class
        self._home = home
        self._lat, self._lon = home[0], home[1]
        self._alt = 0.0
        self._cruise = cruise_speed_mps or (8.0 if vehicle_class == "multirotor" else 3.0)
        self._climb, self._descent = climb_rate_mps, descent_rate_mps
        self._drain = battery_drain_pct_per_s
        self._battery = start_battery_pct
        self._time_scale = time_scale
        self._pose_path = pose_path
        # >1 publishes intermediate poses along each leg, so sensors sampled
        # mid-leg (by a concurrent module) see the vehicle where it would be.
        self._steps = max(1, steps_per_leg)
        self._clock = 0.0
        self._connected = self._armed = self._in_air = False
        self._mode = "unknown"
        self._heading = 0.0
        self._speed = 0.0
        self._climb_rate = 0.0

    # -- lifecycle -----------------------------------------------------------
    async def connect(self, timeout_s: float = 60.0) -> None:
        self._connected = True
        self._mode = "Ready"
        self._publish()

    async def close(self) -> None:
        self._connected = False

    @property
    def elapsed_s(self) -> float:
        return self._clock

    def set_battery(self, pct: float) -> None:
        """Test affordance only; no tool reaches it."""
        self._battery = max(0.0, min(100.0, pct))

    # -- internals -----------------------------------------------------------
    async def _advance(self, seconds: float) -> None:
        seconds = max(0.0, seconds)
        self._clock += seconds
        self._battery = max(0.0, self._battery - self._drain * seconds)
        if self._time_scale > 0:
            await asyncio.sleep(seconds * self._time_scale)

    def _publish(self) -> None:
        if self._pose_path:
            try:
                write_pose(self._pose_path, Pose(self._lat, self._lon, self._alt, self._heading,
                                                 self.vehicle_class))
            except OSError:
                pass  # a sensor-feed hiccup must never fail a manoeuvre

    def _require(self) -> None:
        if not self._connected:
            raise BackendError("not connected to vehicle", code="not_connected")

    async def _travel(self, lat: float, lon: float, alt: float, speed: float) -> tuple[float, float]:
        dist = haversine_m(self._lat, self._lon, lat, lon)
        dz = alt - self._alt
        vrate = self._climb if dz > 0 else self._descent
        duration = max(dist / speed if speed > 0 else 0.0, abs(dz) / vrate if dz else 0.0)
        if dist > 0.01:
            self._heading = bearing_deg(self._lat, self._lon, lat, lon)
        self._speed = speed if dist > 0 else 0.0
        self._climb_rate = (dz / duration) if duration > 0 else 0.0
        lat0, lon0, alt0 = self._lat, self._lon, self._alt
        bearing = self._heading
        for i in range(1, self._steps + 1):
            frac = i / self._steps
            await self._advance(duration / self._steps)
            if i < self._steps:
                self._lat, self._lon = destination(lat0, lon0, bearing, dist * frac)
                self._alt = alt0 + dz * frac
                self._publish()
        self._lat, self._lon, self._alt = lat, lon, alt
        self._speed = self._climb_rate = 0.0
        self._publish()
        return dist, duration

    # -- telemetry -----------------------------------------------------------
    async def telemetry(self) -> Telemetry:
        return Telemetry(
            connected=self._connected, armed=self._armed, in_air=self._in_air,
            flight_mode=self._mode, latitude=self._lat, longitude=self._lon,
            relative_altitude_m=self._alt, absolute_altitude_m=self._home[2] + self._alt,
            battery_pct=self._battery, battery_voltage_v=14.0 + 2.6 * self._battery / 100.0,
            groundspeed_mps=self._speed, climb_rate_mps=self._climb_rate,
            heading_deg=self._heading, home_latitude=self._home[0], home_longitude=self._home[1],
            gps_satellites=14, gps_fix="3d", vehicle_class=self.vehicle_class,
        )

    # -- shared verbs --------------------------------------------------------
    async def arm(self) -> ActionResult:
        self._require()
        if self._armed:
            return ActionResult(True, "already armed")
        self._armed = True
        self._mode = "Armed"
        await self._advance(1.0)
        return ActionResult(True, "armed")

    async def hold(self) -> ActionResult:
        self._require()
        self._mode = "Hold"
        self._speed = 0.0
        await self._advance(0.2)
        return ActionResult(True, "holding position" if self._in_air else "stopped")

    async def rtl(self, timeout_s: float = 180.0) -> ActionResult:
        self._require()
        if self.vehicle_class == "ground-rover":
            if not self._armed:
                return ActionResult(True, "disarmed at current position; nothing to return")
            self._mode = "Return"
            dist, dur = await self._travel(self._home[0], self._home[1], 0.0, self._cruise)
            self._mode = "Hold"
            return ActionResult(True, f"drove {dist:.0f} m back to launch",
                                {"distance_m": round(dist, 1), "duration_s": round(dur, 1)})
        if not self._in_air:
            return ActionResult(True, "already on the ground")
        self._mode = "Return"
        dist, _ = await self._travel(self._home[0], self._home[1], self._alt, self._cruise)
        landed = await self.land()
        return ActionResult(True, f"returned {dist:.0f} m to launch and landed",
                            {"distance_m": round(dist, 1), "land_detail": landed.detail})

    # -- multirotor ----------------------------------------------------------
    async def takeoff(self, altitude_m: float, timeout_s: float = 60.0) -> ActionResult:
        if self.vehicle_class != "multirotor":
            return await super().takeoff(altitude_m)
        self._require()
        if not self._armed:
            raise BackendError("cannot take off while disarmed", code="not_armed")
        self._mode = "Takeoff"
        await self._travel(self._lat, self._lon, float(altitude_m), self._cruise)
        self._in_air = True
        self._mode = "Hold"
        return ActionResult(True, f"reached {altitude_m:.1f} m above home",
                            {"relative_altitude_m": round(self._alt, 2)})

    async def goto(self, latitude: float, longitude: float, altitude_m: float,
                   speed_mps: float | None = None, timeout_s: float = 180.0) -> ActionResult:
        if self.vehicle_class != "multirotor":
            return await super().goto(latitude, longitude, altitude_m)
        self._require()
        if not self._in_air:
            raise BackendError("cannot navigate before takeoff", code="not_in_air")
        self._mode = "Goto"
        dist, dur = await self._travel(float(latitude), float(longitude), float(altitude_m),
                                       float(speed_mps or self._cruise))
        self._mode = "Hold"
        return ActionResult(True, "arrived", {"distance_travelled_m": round(dist, 1),
                                              "duration_s": round(dur, 1),
                                              "relative_altitude_m": round(self._alt, 2)})

    async def land(self, timeout_s: float = 120.0) -> ActionResult:
        if self.vehicle_class != "multirotor":
            return await super().land()
        self._require()
        if not self._in_air:
            return ActionResult(True, "already on the ground")
        self._mode = "Land"
        await self._travel(self._lat, self._lon, 0.0, self._cruise)
        self._in_air = self._armed = False
        self._mode = "Ready"
        return ActionResult(True, "landed and disarmed")

    # -- rover ---------------------------------------------------------------
    async def drive_to(self, latitude: float, longitude: float,
                       speed_mps: float | None = None, timeout_s: float = 300.0) -> ActionResult:
        if self.vehicle_class != "ground-rover":
            return await super().drive_to(latitude, longitude)
        self._require()
        if not self._armed:
            raise BackendError("arm the rover before driving", code="not_armed")
        self._mode = "Goto"
        dist, dur = await self._travel(float(latitude), float(longitude), 0.0,
                                       float(speed_mps or self._cruise))
        self._mode = "Hold"
        return ActionResult(True, "arrived", {"distance_travelled_m": round(dist, 1),
                                              "duration_s": round(dur, 1)})
