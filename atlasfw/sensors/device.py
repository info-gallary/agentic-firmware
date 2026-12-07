"""The sensor-side view of the binding contract (docs/ARCHITECTURE.md).

The binder starts each perception module with environment variables saying
which device it owns and what mode the firmware is in. This file turns them
into one object, so module code never parses environment strings itself.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from atlasfw.inventory import Device


class SensorError(RuntimeError):
    """A failure with a stable machine-readable code for the tool reply."""

    def __init__(self, message: str, code: str = "sensor_error") -> None:
        super().__init__(message)
        self.code = code


@dataclass
class SensorContext:
    mode: str                     # sim | hardware
    device: Device | None
    run_dir: Path
    run_id: str
    world_path: str | None
    pose_path: str | None

    @property
    def device_id(self) -> str:
        return self.device.id if self.device else "unbound"

    @property
    def simulated(self) -> bool:
        """True whenever what this module reports is not live real-world sensing.

        A real camera stays real in sim mode: there the vehicle is simulated,
        but a webcam or a USB thermal core still looks at the real world, and
        calling its frames simulated would make the agent discount them.
        """
        if self.device is not None and self.device.is_live_sensor:
            return False
        if self.mode == "sim":
            return True
        if self.device is None:
            return False
        return bool(self.device.simulated or "sim" in self.device.address
                    or "gz_topic" in self.device.address)

    @property
    def details(self) -> dict[str, Any]:
        return dict(self.device.details) if self.device else {}

    def frames_dir(self) -> Path:
        d = self.run_dir / "frames"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def describe(self) -> dict[str, Any]:
        return {"device_id": self.device_id, "simulated": self.simulated, "mode": self.mode}

    @staticmethod
    def from_env(sim_kind: str, env: Mapping[str, str] | None = None) -> "SensorContext":
        """Build from ATLASFW_* variables.

        With no bound device in sim mode, the module gets a simulated device of
        its own kind -- convenient for running one module by hand. In hardware
        mode a missing device is an error: a module must never quietly fall back
        to simulated data when the operator expects a real sensor.
        """
        env = os.environ if env is None else env
        mode = (env.get("ATLASFW_MODE") or "sim").strip().lower()
        if mode not in ("sim", "hardware"):
            raise SensorError(f"ATLASFW_MODE must be 'sim' or 'hardware', got {mode!r}",
                              code="bad_config")
        raw = (env.get("ATLASFW_DEVICE") or "").strip()
        device: Device | None = None
        if raw and raw != "{}":
            try:
                device = Device.from_dict(json.loads(raw))
            except (ValueError, KeyError, TypeError) as exc:
                raise SensorError(f"ATLASFW_DEVICE is not a valid device record: {exc}",
                                  code="bad_device") from exc
        if device is None:
            if mode == "hardware":
                raise SensorError(
                    "this module was started in hardware mode without a bound device "
                    "(ATLASFW_DEVICE); refusing to fall back to simulated data",
                    code="no_device")
            device = Device(
                id=f"sim:{sim_kind}", kind="camera", label=f"simulated {sim_kind} sensor",
                capabilities=[], source="sim", confidence="confirmed",
                evidence=["no device bound; module-local simulated sensor"],
                address={"sim": sim_kind}, simulated=True,
            )
        run_dir = Path(env.get("ATLASFW_RUN_DIR")
                       or Path(tempfile.gettempdir()) / "atlasfw-runs" / "adhoc")
        return SensorContext(
            mode=mode,
            device=device,
            run_dir=run_dir,
            run_id=env.get("ATLASFW_RUN_ID") or "adhoc",
            world_path=env.get("ATLASFW_SIM_WORLD") or None,
            pose_path=env.get("ATLASFW_SIM_POSE") or None,
        )
