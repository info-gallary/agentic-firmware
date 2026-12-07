"""Vehicle backend contract, shared by multirotors and rovers.

The vehicle MCP modules talk only to this interface, so the tool signatures
the agent sees are identical whether the bytes underneath go to the built-in
kinematic simulator or to PX4 over MAVSDK. Swapping simulation for a real
vehicle is a backend choice, never an agent or tool change.

Note what is NOT here: no `set_param`, no `disable_failsafe`, no
`override_geofence`. Failsafes live in PX4 and are unreachable through this
interface, so they are unreachable through any tool.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any


class BackendError(RuntimeError):
    """A command failed at the vehicle/transport layer, with a stable code."""

    def __init__(self, message: str, code: str = "backend_error") -> None:
        super().__init__(message)
        self.code = code


@dataclass
class Telemetry:
    connected: bool = False
    armed: bool = False
    in_air: bool = False
    flight_mode: str = "unknown"
    latitude: float | None = None
    longitude: float | None = None
    relative_altitude_m: float = 0.0
    absolute_altitude_m: float = 0.0
    battery_pct: float = 100.0
    battery_voltage_v: float = 0.0
    groundspeed_mps: float = 0.0
    climb_rate_mps: float = 0.0
    heading_deg: float = 0.0
    home_latitude: float | None = None
    home_longitude: float | None = None
    gps_satellites: int = 0
    gps_fix: str = "unknown"
    vehicle_class: str = "multirotor"

    def to_dict(self) -> dict[str, Any]:
        out = {
            "connected": self.connected,
            "vehicle_class": self.vehicle_class,
            "armed": self.armed,
            "mode": self.flight_mode,
            "position": {
                "latitude": _round(self.latitude, 7),
                "longitude": _round(self.longitude, 7),
            },
            "battery": {"percent": round(self.battery_pct, 1),
                        "voltage_v": round(self.battery_voltage_v, 2)},
            "motion": {"groundspeed_mps": round(self.groundspeed_mps, 2),
                       "heading_deg": round(self.heading_deg, 1)},
            "home": {"latitude": _round(self.home_latitude, 7),
                     "longitude": _round(self.home_longitude, 7)},
            "gps": {"satellites": self.gps_satellites, "fix": self.gps_fix},
        }
        if self.vehicle_class != "ground-rover":
            out["in_air"] = self.in_air
            out["position"]["relative_altitude_m"] = round(self.relative_altitude_m, 2)
            out["motion"]["climb_rate_mps"] = round(self.climb_rate_mps, 2)
        return out


@dataclass
class ActionResult:
    ok: bool
    detail: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "detail": self.detail, **self.data}


def _unsupported(verb: str, cls: str) -> BackendError:
    return BackendError(f"{verb} is not supported for a {cls}", code="unsupported")


class VehicleBackend(abc.ABC):
    """Everything a vehicle module can ask of a vehicle."""

    name: str = "abstract"
    vehicle_class: str = "multirotor"

    @abc.abstractmethod
    async def connect(self, timeout_s: float = 60.0) -> None: ...

    @abc.abstractmethod
    async def close(self) -> None: ...

    @abc.abstractmethod
    async def telemetry(self) -> Telemetry:
        """Latest cached state. Must not block on a fresh sample."""

    @property
    def elapsed_s(self) -> float:
        return 0.0

    @abc.abstractmethod
    async def arm(self) -> ActionResult: ...

    @abc.abstractmethod
    async def hold(self) -> ActionResult:
        """Stop and hold position (multirotor: loiter; rover: brake)."""

    @abc.abstractmethod
    async def rtl(self, timeout_s: float = 600.0) -> ActionResult:
        """Return to launch (and land, for aircraft)."""

    # multirotor verbs
    async def takeoff(self, altitude_m: float, timeout_s: float = 60.0) -> ActionResult:
        raise _unsupported("takeoff", self.vehicle_class)

    async def goto(self, latitude: float, longitude: float, altitude_m: float,
                   speed_mps: float | None = None, timeout_s: float = 180.0) -> ActionResult:
        raise _unsupported("goto", self.vehicle_class)

    async def land(self, timeout_s: float = 300.0) -> ActionResult:
        raise _unsupported("land", self.vehicle_class)

    # rover verbs
    async def drive_to(self, latitude: float, longitude: float,
                       speed_mps: float | None = None, timeout_s: float = 300.0) -> ActionResult:
        raise _unsupported("drive_to", self.vehicle_class)


def _round(v: float | None, places: int) -> float | None:
    return None if v is None else round(v, places)
