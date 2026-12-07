"""Pilot takeover: once a person takes the vehicle, the firmware lets go.

On a real vehicle the remote control outranks the agent. If, after the
firmware has put PX4 into an automatic mode, the flight mode changes to a
manual one, a pilot has switched it on the transmitter. If the vehicle
disarms while flying (or while driving), the kill switch or a failsafe did it.
Either way the firmware latches "pilot has control" and refuses every further
command, de-escalation included: sending Return or Land now would fight the
pilot's sticks.

The latch is kept in a file in the run directory, so a restarted vehicle
module does not forget it. It clears only with a new firmware run.

The logic is pure (no I/O besides the latch file) so it can be tested without
a vehicle.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

# PX4 flight modes a pilot flies by hand (MAVSDK FlightMode names).
MANUAL_MODES = frozenset({"MANUAL", "ALTCTL", "POSCTL", "ACRO", "STABILIZED", "RATTITUDE"})


class TakeoverMonitor:
    def __init__(self, latch_path: str | Path | None = None, vehicle_class: str = "multirotor") -> None:
        self.vehicle_class = vehicle_class
        self._latch_path = Path(latch_path) if latch_path else None
        self.reason: str | None = None
        self._pending = False      # firmware sent a command; PX4 not yet in an auto mode
        self._engaged = False      # PX4 is flying the firmware's command
        self._mode: str | None = None
        self._armed: bool | None = None
        self._in_air = False
        if self._latch_path and self._latch_path.is_file():
            try:
                self.reason = json.loads(self._latch_path.read_text(encoding="utf-8"))["reason"]
            except (OSError, ValueError, KeyError):
                self.reason = "pilot override recorded earlier in this run (latch file unreadable)"

    @property
    def engaged(self) -> bool:
        return self._engaged

    def commanding(self) -> None:
        """Call just before the firmware sends a command that puts PX4 in an auto mode."""
        if self._engaged:
            return
        self._pending = True
        if self._mode is not None and self._mode not in MANUAL_MODES:
            self._engaged, self._pending = True, False

    def observe(self, mode: str | None = None, armed: bool | None = None,
                in_air: bool | None = None) -> None:
        if in_air is not None:
            self._in_air = bool(in_air)
        if mode is not None:
            self._mode = str(mode).upper().replace("FLIGHTMODE.", "")
            if self._pending and self._mode not in MANUAL_MODES:
                self._engaged, self._pending = True, False
            elif self._engaged and self._mode in MANUAL_MODES:
                self._latch(f"a pilot switched the vehicle to {self._mode}")
        if armed is not None:
            was = self._armed
            self._armed = bool(armed)
            if was and not self._armed:
                if self._engaged and self.vehicle_class == "ground-rover":
                    # The firmware never disarms a rover; someone or something else did.
                    self._latch("the rover was disarmed while under firmware control "
                                "(kill switch or failsafe)")
                elif self._engaged and self._in_air:
                    self._latch("the vehicle disarmed in the air (kill switch or failsafe)")
                # A multirotor disarming on the ground after landing ends the engagement normally.
                self._engaged = self._pending = False

    def _latch(self, reason: str) -> None:
        if self.reason:
            return
        self.reason = reason
        if self._latch_path:
            try:
                self._latch_path.parent.mkdir(parents=True, exist_ok=True)
                self._latch_path.write_bytes(json.dumps({"reason": reason, "t": time.time()}).encode("utf-8"))
            except OSError:
                pass
