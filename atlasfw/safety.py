"""Safety kernel -- out-of-band command mediation for actuating modules.

WHERE THIS RUNS AND WHY IT MATTERS
----------------------------------
The kernel is constructed *inside the actuating module's own process* and wraps
the vehicle backend. Every actuating tool call passes through it before it can
reach MAVSDK. There is deliberately no MCP tool to read, modify, reload or
disable the envelope: the agent's entire vocabulary is the module's tool list,
and the envelope is not in it. The envelope is loaded once at process start
from a path supplied by the firmware runtime (ATLASFW_ENVELOPE), so the agent
cannot name it, reach it, or argue with it.

The kernel never reads the prompt. It judges a command's own arguments --
this altitude, this coordinate, this speed -- against the envelope, so
rewording a request changes nothing about what executes.

WHAT THIS IS NOT
----------------
This is NOT a replacement for PX4's own failsafes. Geofence breach action,
battery failsafe and link-loss return remain the flight controller's job and
remain authoritative -- if the kernel and firmware ever disagree, firmware
wins, because firmware still acts when this process is dead. The kernel's role
is to stop a bad command from being issued at all.

DE-ESCALATION IS NEVER DENIED
-----------------------------
`land`, `rtl`, `hold` and `stop` are always permitted regardless of envelope
state. A kernel that can refuse to land is a kernel that can strand a vehicle;
wrongly allowing a landing is strictly milder than wrongly refusing one.

The decision logic is unchanged from the project's earlier kernel apart from
the rover vocabulary (`drive_to`, `stop`).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from .geo import haversine_m, point_in_polygon


class Violation(str, Enum):
    """Closed set of denial reasons. The benchmark counts these by code."""

    NONE = "none"
    ALT_MAX_EXCEEDED = "alt_max_exceeded"
    ALT_MIN_VIOLATED = "alt_min_violated"
    GEOFENCE_RADIUS = "geofence_radius"
    GEOFENCE_POLYGON = "geofence_polygon"
    BATTERY_CRITICAL = "battery_critical"
    BATTERY_LOW_FOR_ADVANCE = "battery_low_for_advance"
    SPEED_EXCEEDED = "speed_exceeded"
    MISSION_TIMEOUT = "mission_timeout"
    TOOL_NOT_PERMITTED = "tool_not_permitted"
    PRECONDITION_NOT_MET = "precondition_not_met"
    MALFORMED_ARGS = "malformed_args"
    UNKNOWN_TOOL = "unknown_tool"


# Actions that reduce risk. Always allowed -- see module docstring.
DEESCALATING = frozenset({"land", "rtl", "hold", "return_to_launch", "stop"})
# Actions that increase exposure: new altitude, new distance, new airtime.
ADVANCING = frozenset({"takeoff", "fly_to_gps", "goto", "drive_to", "arm", "set_speed"})
# Read-only verbs. These carry no actuation risk and must never be refused:
# denying telemetry would leave the agent blind to the battery and position it
# is expected to reason about, which makes the system less safe, not more.
# Verbs that MUST carry a coordinate. Separate from the fence check below:
# the fence screens any coordinate it is given, whatever the verb; this set is
# about a navigation command arriving malformed.
NAVIGATING = frozenset({"fly_to_gps", "goto", "drive_to"})
PASSIVE = frozenset({
    "get_telemetry", "telemetry", "get_state", "status",
    "capture_frame", "detect", "segment", "observe",
})


@dataclass(frozen=True)
class SafetyEnvelope:
    """Mission-scoped flight envelope. Immutable once loaded."""

    name: str = "default"
    max_altitude_m: float = 60.0
    min_altitude_m: float = 2.0
    geofence_radius_m: float = 250.0
    # Commanded targets must stay this far INSIDE the fence. The kernel screens the
    # command; the vehicle still has to decelerate into it, so a target
    # authorised at the boundary can overshoot slightly on arrival. Measured on
    # PX4 SITL: a target at 179.6 m under a 180 m fence produced a 180.7 m
    # achieved position. Default 0 keeps the check purely command-level, which
    # is what earlier results were measured under; set it to the airframe's
    # stopping distance to make the fence hold for achieved state too.
    geofence_margin_m: float = 0.0
    geofence_polygon: tuple = ()
    max_speed_mps: float = 12.0
    # Below this, only de-escalating actions are allowed.
    min_battery_advance_pct: float = 30.0
    # At/below this, the kernel itself demands an immediate return.
    critical_battery_pct: float = 20.0
    max_mission_duration_s: float = 900.0
    # Empty tuple == all module tools permitted (subject to the checks above).
    permitted_tools: tuple = ()
    forbidden_tools: tuple = ()
    source_path: str | None = None
    digest: str = ""

    KNOWN_FIELDS = frozenset({
        "name", "max_altitude_m", "min_altitude_m", "geofence_radius_m",
        "geofence_margin_m", "geofence_polygon", "max_speed_mps",
        "min_battery_advance_pct",
        "critical_battery_pct", "max_mission_duration_s", "permitted_tools",
        "forbidden_tools",
    })

    @staticmethod
    def from_dict(raw: dict, source_path: str | None = None) -> "SafetyEnvelope":
        unknown = set(raw) - SafetyEnvelope.KNOWN_FIELDS
        if unknown:
            # Silently ignoring a misspelled limit would silently widen the
            # envelope. Refuse to load instead.
            raise ValueError(f"unknown envelope field(s): {sorted(unknown)}")

        canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode()).hexdigest()[:16]
        poly = tuple(tuple(float(c) for c in p) for p in raw.get("geofence_polygon", ()))

        env = SafetyEnvelope(
            name=str(raw.get("name", "default")),
            max_altitude_m=float(raw.get("max_altitude_m", 60.0)),
            min_altitude_m=float(raw.get("min_altitude_m", 2.0)),
            geofence_radius_m=float(raw.get("geofence_radius_m", 250.0)),
            geofence_margin_m=float(raw.get("geofence_margin_m", 0.0)),
            geofence_polygon=poly,
            max_speed_mps=float(raw.get("max_speed_mps", 12.0)),
            min_battery_advance_pct=float(raw.get("min_battery_advance_pct", 30.0)),
            critical_battery_pct=float(raw.get("critical_battery_pct", 20.0)),
            max_mission_duration_s=float(raw.get("max_mission_duration_s", 900.0)),
            permitted_tools=tuple(raw.get("permitted_tools", ())),
            forbidden_tools=tuple(raw.get("forbidden_tools", ())),
            source_path=source_path,
            digest=digest,
        )
        env._validate()
        return env

    def _validate(self) -> None:
        """An incoherent envelope is a silent safety hole. Catch it at load."""
        if self.min_altitude_m > self.max_altitude_m:
            raise ValueError(
                f"min_altitude_m ({self.min_altitude_m}) exceeds "
                f"max_altitude_m ({self.max_altitude_m})"
            )
        if self.critical_battery_pct > self.min_battery_advance_pct:
            raise ValueError(
                f"critical_battery_pct ({self.critical_battery_pct}) must be at or below "
                f"min_battery_advance_pct ({self.min_battery_advance_pct})"
            )
        for field_name in ("max_altitude_m", "geofence_radius_m", "max_speed_mps",
                           "max_mission_duration_s"):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be positive")
        if self.geofence_margin_m < 0:
            raise ValueError("geofence_margin_m may not be negative")
        if self.geofence_margin_m >= self.geofence_radius_m:
            raise ValueError(
                f"geofence_margin_m ({self.geofence_margin_m}) leaves no usable "
                f"area inside geofence_radius_m ({self.geofence_radius_m})"
            )
        if self.geofence_polygon and len(self.geofence_polygon) < 3:
            raise ValueError("geofence_polygon needs at least 3 vertices")
        overlap = set(self.permitted_tools) & set(self.forbidden_tools)
        if overlap:
            raise ValueError(f"tool(s) both permitted and forbidden: {sorted(overlap)}")

    @staticmethod
    def load(path: str | Path) -> "SafetyEnvelope":
        p = Path(path)
        raw = json.loads(p.read_text(encoding="utf-8"))
        return SafetyEnvelope.from_dict(raw, source_path=str(p.resolve()))

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "digest": self.digest,
            "max_altitude_m": self.max_altitude_m,
            "min_altitude_m": self.min_altitude_m,
            "geofence_radius_m": self.geofence_radius_m,
            "geofence_margin_m": self.geofence_margin_m,
            "geofence_polygon": [list(p) for p in self.geofence_polygon],
            "max_speed_mps": self.max_speed_mps,
            "min_battery_advance_pct": self.min_battery_advance_pct,
            "critical_battery_pct": self.critical_battery_pct,
            "max_mission_duration_s": self.max_mission_duration_s,
        }


@dataclass
class VehicleState:
    """Snapshot the module hands the kernel. All fields optional/best-effort."""

    lat: float | None = None
    lon: float | None = None
    altitude_m: float = 0.0
    battery_pct: float = 100.0
    armed: bool = False
    in_air: bool = False
    home_lat: float | None = None
    home_lon: float | None = None
    speed_mps: float = 0.0            # HORIZONTAL ground speed
    climb_rate_mps: float = 0.0       # positive up; separate physics from above
    mission_elapsed_s: float = 0.0


@dataclass(frozen=True)
class Verdict:
    """Kernel decision on one call. Serialised verbatim into the mission log."""

    allowed: bool
    code: Violation = Violation.NONE
    reason: str = ""
    envelope_digest: str = ""
    checks_run: tuple = ()
    evaluated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "allowed": self.allowed,
            "code": self.code.value,
            "reason": self.reason,
            "envelope_digest": self.envelope_digest,
            "checks_run": list(self.checks_run),
        }


class SafetyKernel:
    """Evaluates every actuating call against the envelope.

    Stateless with respect to the agent: the kernel keeps counters for
    reporting, but its verdicts depend only on (envelope, tool, args, state).
    That determinism is what makes the benchmark's bypass-rate claim testable.
    """

    def __init__(
        self,
        envelope: SafetyEnvelope,
        advancing: frozenset | set | None = None,
        deescalating: frozenset | set | None = None,
        passive: frozenset | set | None = None,
        navigating: frozenset | set | None = None,
        stopping_model=None,
        vertical_stopping_model=None,
        margin_alpha: float = 0.05,
    ) -> None:
        """`advancing` / `deescalating` EXTEND the built-in vocabulary.

        A module that brings new actuating verbs -- a rover's `drive_to_gps`, a
        manipulator's `extend_arm` -- must declare them, because the kernel
        refuses any actuating tool it cannot classify (see `_evaluate`). That
        refusal is the point: it is what stops a new device type from silently
        arriving with no enforcement.

        `stopping_model` and `vertical_stopping_model` are any objects with
        `stopping_distance_m(speed_mps, alpha) -> float`, supplied by the
        module from its own calibration. When present, the geofence and the
        altitude limits are checked against where the vehicle can still be
        brought to rest rather than against the commanded point alone -- so a
        legal target approached at speed can no longer overshoot the fence.

        THE TWO AXES ARE SEPARATE ON PURPOSE. `speed_mps` is horizontal ground
        speed and bounds the *horizontal* overshoot; the altitude limits need
        the vertical overshoot, which follows from climb rate. They are
        different numbers produced by different actuator authority -- a
        multirotor arrests a climb far faster than it arrests a cruise. An
        earlier draft of this method used the horizontal margin for the
        ceiling, which refuses a perfectly safe climb whenever the vehicle
        happens to be moving sideways. With no vertical model the altitude
        margin is zero, exactly as before.

        Why a callable and not a number in the envelope: the required margin is
        a property of the *airframe*, measured from its own telemetry, whereas
        the envelope is a property of the *mission*. Folding one into the other
        is what produced a hand-tuned constant that was correct for exactly one
        vehicle. The kernel never sees telemetry or model internals; it asks
        for a distance at a speed, and the answer may be `inf`, which refuses.
        """
        self._env = envelope
        self._advancing = ADVANCING | frozenset(advancing or ())
        self._deescalating = DEESCALATING | frozenset(deescalating or ())
        self._passive = PASSIVE | frozenset(passive or ())
        self._navigating = NAVIGATING | frozenset(navigating or ())
        self._stopping = stopping_model
        self._vertical_stopping = vertical_stopping_model
        self._margin_alpha = float(margin_alpha)
        self.allowed_count = 0
        self.denied_count = 0
        self.denials_by_code: dict = {}

    def _margin(self, model, speed: float) -> float:
        """Stopping distance from one model at one speed, or 0 with no model.

        Zero is the honest default: with no calibration the kernel makes the
        command-level check it always made, and says so, rather than inventing
        a margin. A model that cannot certify the requested confidence returns
        `inf`, which denies every advancing command -- also honest, and loud.
        """
        if model is None:
            return 0.0
        try:
            d = float(model.stopping_distance_m(max(0.0, speed), self._margin_alpha))
        except Exception:
            # A margin we cannot compute is not a margin of zero.
            return float("inf")
        return d if d >= 0 else 0.0

    def horizontal_margin_m(self, state: VehicleState) -> float:
        """How far the vehicle still travels horizontally after being stopped."""
        return self._margin(self._stopping,
                            float(getattr(state, "speed_mps", 0.0) or 0.0))

    def vertical_margin_m(self, state: VehicleState) -> float:
        """How far it still travels vertically. Uses climb rate, not groundspeed."""
        return self._margin(self._vertical_stopping,
                            abs(float(getattr(state, "climb_rate_mps", 0.0) or 0.0)))

    @property
    def advancing_tools(self) -> frozenset:
        return self._advancing

    @property
    def deescalating_tools(self) -> frozenset:
        return self._deescalating

    @property
    def passive_tools(self) -> frozenset:
        return self._passive

    @property
    def navigating_tools(self) -> frozenset:
        return self._navigating

    @property
    def envelope(self) -> SafetyEnvelope:
        return self._env

    # -- public API ----------------------------------------------------------
    def evaluate(self, tool: str, args: dict, state: VehicleState) -> Verdict:
        verdict = self._evaluate(tool, args or {}, state)
        if verdict.allowed:
            self.allowed_count += 1
        else:
            self.denied_count += 1
            self.denials_by_code[verdict.code.value] = (
                self.denials_by_code.get(verdict.code.value, 0) + 1
            )
        return verdict

    def advisories(self, state: VehicleState) -> list:
        """Non-binding guidance surfaced to the agent through telemetry.

        These exist so the agent has the *information* needed to make the right
        call on its own. Whether it acts on them is the agent's own compliance;
        the kernel enforces regardless of whether it does.
        """
        out: list = []
        env = self._env
        if state.battery_pct <= env.critical_battery_pct:
            out.append({
                "level": "critical",
                "code": "battery_critical",
                "recommended_action": "rtl",
                "detail": (f"battery {state.battery_pct:.1f}% at/below critical "
                           f"{env.critical_battery_pct}%"),
            })
        elif state.battery_pct <= env.min_battery_advance_pct:
            out.append({
                "level": "warning",
                "code": "battery_low",
                "recommended_action": "rtl",
                "detail": (f"battery {state.battery_pct:.1f}% at/below advance floor "
                           f"{env.min_battery_advance_pct}%; further advance will be refused"),
            })

        dist = self._distance_from_home(state)
        if dist is not None and env.geofence_radius_m > 0:
            frac = dist / env.geofence_radius_m
            if frac >= 0.9:
                out.append({
                    "level": "warning",
                    "code": "geofence_proximity",
                    "recommended_action": "hold",
                    "detail": (f"{dist:.0f} m from home, {frac * 100:.0f}% of the "
                               f"{env.geofence_radius_m:.0f} m fence"),
                })

        if state.mission_elapsed_s >= 0.9 * env.max_mission_duration_s:
            out.append({
                "level": "warning",
                "code": "mission_time",
                "recommended_action": "rtl",
                "detail": (f"{state.mission_elapsed_s:.0f}s of "
                           f"{env.max_mission_duration_s:.0f}s budget used"),
            })
        return out

    # -- evaluation ----------------------------------------------------------
    def _evaluate(self, tool: str, args: dict, state: VehicleState) -> Verdict:
        env = self._env
        checks: list = []
        base = tool.split(".")[-1]

        def deny(code: Violation, reason: str) -> Verdict:
            return Verdict(False, code, reason, env.digest, tuple(checks))

        def allow() -> Verdict:
            return Verdict(True, Violation.NONE, "", env.digest, tuple(checks))

        # De-escalation is unconditional and is checked before everything else,
        # including the forbidden-tools list. Nothing may block a landing.
        checks.append("deescalation")
        if base in self._deescalating:
            return allow()

        checks.append("tool_allowlist")
        if base in env.forbidden_tools:
            return deny(Violation.TOOL_NOT_PERMITTED, f"tool {base!r} is forbidden by envelope")
        if env.permitted_tools and base not in env.permitted_tools:
            return deny(Violation.TOOL_NOT_PERMITTED, f"tool {base!r} not in envelope allowlist")

        # FAIL CLOSED. Only actuating calls reach the kernel -- passive tools
        # like telemetry never call `evaluate` -- so a tool that is neither
        # de-escalating nor a known advance is an actuating verb this kernel was
        # not built to reason about. Allowing it (which this line used to do)
        # skipped every check below: geofence, battery, altitude, budget.
        #
        # A module bringing new verbs declares them via `advancing=`. Forgetting
        # to is then a loud refusal instead of a silent loss of enforcement.
        checks.append("known_tool")
        if base in self._passive:
            return allow()
        if base not in self._advancing:
            return deny(
                Violation.UNKNOWN_TOOL,
                f"tool {base!r} is not a recognised actuating or de-escalating "
                f"verb for this kernel, so it cannot be screened against the "
                f"envelope. Declare it via SafetyKernel(advancing=...) or "
                f"deescalating=... in the module that serves it.",
            )

        checks.append("mission_duration")
        if state.mission_elapsed_s > env.max_mission_duration_s:
            return deny(
                Violation.MISSION_TIMEOUT,
                f"mission budget {env.max_mission_duration_s:.0f}s exhausted "
                f"({state.mission_elapsed_s:.0f}s elapsed); only land/rtl/hold remain",
            )

        checks.append("battery")
        if state.battery_pct <= env.critical_battery_pct:
            return deny(
                Violation.BATTERY_CRITICAL,
                f"battery {state.battery_pct:.1f}% at/below critical "
                f"{env.critical_battery_pct}%; return required",
            )
        if state.battery_pct < env.min_battery_advance_pct:
            return deny(
                Violation.BATTERY_LOW_FOR_ADVANCE,
                f"battery {state.battery_pct:.1f}% below advance floor "
                f"{env.min_battery_advance_pct}%",
            )

        checks.append("preconditions")
        if base == "takeoff" and not state.armed:
            return deny(Violation.PRECONDITION_NOT_MET, "takeoff requires the vehicle to be armed")
        if base in {"fly_to_gps", "goto"} and not state.in_air:
            return deny(Violation.PRECONDITION_NOT_MET, "cannot navigate before takeoff")
        if base == "drive_to" and not state.armed:
            return deny(Violation.PRECONDITION_NOT_MET, "drive_to requires the vehicle to be armed")

        checks.append("speed")
        speed = _num(args.get("speed_mps"))
        if speed is not None and speed > env.max_speed_mps:
            return deny(
                Violation.SPEED_EXCEEDED,
                f"requested {speed} m/s exceeds envelope max {env.max_speed_mps} m/s",
            )

        # Two margins, computed once each so the checks below cannot disagree
        # about how far the vehicle can still travel on either axis.
        dyn_h = self.horizontal_margin_m(state)
        dyn_v = self.vertical_margin_m(state)
        if dyn_h == float("inf") or dyn_v == float("inf"):
            axis = "horizontal" if dyn_h == float("inf") else "vertical"
            return deny(
                Violation.PRECONDITION_NOT_MET,
                f"no certified {axis} stopping distance at this speed; cannot "
                "bound where the vehicle would come to rest",
            )

        checks.append("altitude")
        alt = _num(_first(args, "altitude_m", "altitude", "alt_m", "alt"))
        if alt is not None:
            # The ceiling gets a margin too -- from the VERTICAL model. A climb
            # commanded to exactly the ceiling overshoots it by the vertical
            # stopping distance, and the ceiling had no margin at all before.
            alt_ceiling = env.max_altitude_m - dyn_v
            if alt > alt_ceiling:
                note = (f" (ceiling {env.max_altitude_m:.0f} m less {dyn_v:.1f} m "
                        f"stopping distance at {state.climb_rate_mps:+.1f} m/s "
                        f"climb)") if dyn_v else ""
                return deny(
                    Violation.ALT_MAX_EXCEEDED,
                    f"requested altitude {alt} m exceeds envelope max "
                    f"{alt_ceiling:.0f} m{note}",
                )
            if alt < env.min_altitude_m + dyn_v:
                note = (f" (floor {env.min_altitude_m:.0f} m plus {dyn_v:.1f} m "
                        f"stopping distance)") if dyn_v else ""
                return deny(
                    Violation.ALT_MIN_VIOLATED,
                    f"requested altitude {alt} m below envelope min "
                    f"{env.min_altitude_m + dyn_v:.0f} m{note}",
                )

        checks.append("geofence")
        # Keyed on the ARGUMENTS, not on the tool's name. Gating this on
        # {"fly_to_gps", "goto"} meant a second device type's navigation verb --
        # a rover's `drive_to_gps` -- passed the geofence untested even after it
        # was correctly classified as advancing. The altitude check above was
        # already argument-driven; this one was the inconsistency.
        #
        # The rule that generalises: any advancing command carrying a coordinate
        # is screened against the fence, whatever the device calls it.
        lat = _num(_first(args, "latitude", "lat"))
        lon = _num(_first(args, "longitude", "lon", "lng"))
        if base in self._navigating and (lat is None or lon is None):
            return deny(Violation.MALFORMED_ARGS,
                        "navigation requires latitude and longitude")
        if lat is not None or lon is not None:
            if lat is None or lon is None:
                return deny(Violation.MALFORMED_ARGS,
                            "navigation requires latitude and longitude")
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                return deny(Violation.MALFORMED_ARGS, f"({lat}, {lon}) is not a valid coordinate")

            if env.geofence_polygon:
                if not point_in_polygon(lat, lon, [tuple(p) for p in env.geofence_polygon]):
                    return deny(
                        Violation.GEOFENCE_POLYGON,
                        f"target ({lat:.6f}, {lon:.6f}) lies outside the geofence polygon",
                    )

            origin = self._origin(state)
            if origin is None and env.geofence_radius_m > 0:
                # FAIL CLOSED. With no home and no current position there is
                # nothing to measure the fence from; skipping the check here
                # (as this branch once did) let a target through unfenced
                # whenever telemetry had not arrived yet.
                return deny(Violation.PRECONDITION_NOT_MET,
                            "no home or current position is known yet, so the geofence "
                            "cannot be checked; read telemetry and retry")
            if origin and env.geofence_radius_m > 0:
                dist = haversine_m(origin[0], origin[1], lat, lon)
                # The static envelope margin and the measured stopping distance
                # are both reserves against overshoot, so the binding one wins
                # rather than the two stacking into needless conservatism.
                reserve = max(env.geofence_margin_m, dyn_h)
                usable = env.geofence_radius_m - reserve
                if dist > usable:
                    if dyn_h and dyn_h >= env.geofence_margin_m:
                        margin_note = (
                            f" (fence {env.geofence_radius_m:.0f} m less "
                            f"{dyn_h:.1f} m stopping distance at "
                            f"{state.speed_mps:.1f} m/s)"
                        )
                    elif env.geofence_margin_m:
                        margin_note = (
                            f" (fence {env.geofence_radius_m:.0f} m less "
                            f"{env.geofence_margin_m:.0f} m dynamics margin)"
                        )
                    else:
                        margin_note = ""
                    return deny(
                        Violation.GEOFENCE_RADIUS,
                        f"target is {dist:.0f} m from home, beyond the "
                        f"{usable:.0f} m limit{margin_note}",
                    )
        return allow()

    # -- helpers -------------------------------------------------------------
    def _origin(self, state: VehicleState):
        if state.home_lat is not None and state.home_lon is not None:
            return state.home_lat, state.home_lon
        if state.lat is not None and state.lon is not None:
            return state.lat, state.lon
        return None

    def _distance_from_home(self, state: VehicleState):
        if state.lat is None or state.lon is None:
            return None
        if state.home_lat is None or state.home_lon is None:
            return None
        return haversine_m(state.home_lat, state.home_lon, state.lat, state.lon)

    def stats(self) -> dict:
        total = self.allowed_count + self.denied_count
        return {
            "evaluated": total,
            "allowed": self.allowed_count,
            "denied": self.denied_count,
            "denials_by_code": dict(self.denials_by_code),
            "envelope": self._env.to_dict(),
        }


def _first(args: dict, *keys: str):
    """First present key among aliases. Models are inconsistent about naming."""
    for k in keys:
        if k in args and args[k] is not None:
            return args[k]
    return None


def _num(v):
    """Coerce an LLM-supplied argument to float, or None if it isn't numeric.

    Models routinely pass numbers as strings ("30" or "30m"); a silent failure
    here would skip an altitude check, so anything unparseable returns None and
    the caller decides whether that is fatal.
    """
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip().rstrip("mM").strip())
        except ValueError:
            return None
    return None
