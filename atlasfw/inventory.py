"""The hardware inventory: what is physically attached, and how we know.

Every detector (MAVLink, USB/V4L2, Gazebo, the operator's own declarations)
produces `Device` records. The inventory merges them and exposes one thing the
rest of the system keys off: a set of CAPABILITY strings. A module manifest
lists the capabilities it needs in `hardware_required`; the binder attaches the
module when the inventory provides them. That is the whole plug-and-play
mechanism -- plug in a thermal camera, `thermal-camera` appears, and every
module that needs one becomes attachable.

CONFIDENCE IS PART OF THE RECORD
--------------------------------
"Detected" means three different things and the agent is told which:

  confirmed  the device identified itself at protocol level -- a MAVLink
             HEARTBEAT carrying its type, a USB VID:PID in the known-device
             table, a Gazebo topic whose message type is an image.
  inferred   a heuristic matched -- a V4L2 name containing "thermal", or a
             16-bit greyscale pixel format that thermal cores typically use.
  declared   the operator wrote it in the config. Nothing verified it; some
             sensors (a hyperspectral imager on GigE behind a vendor SDK) have
             no portable self-identification, so this is a legitimate source,
             but it must never be presented as a confirmation.

Each device also carries `evidence`: the human-readable reasons behind its
classification, so an operator can audit why the firmware believes a sensor is
there before trusting a mission to it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

CONFIDENCE_ORDER = {"declared": 0, "inferred": 1, "confirmed": 2}

# The capability vocabulary. Manifests may use strings outside it -- the binder
# matches strings, it does not police them -- but these are the ones the
# shipped detectors emit, so a module that wants to bind automatically should
# use them.
CAPABILITIES: dict[str, str] = {
    # flight controller / vehicle class
    "px4-flight-controller": "A PX4 autopilot reachable over MAVLink",
    "ardupilot-flight-controller": "An ArduPilot autopilot reachable over MAVLink",
    "multirotor": "Vehicle is a multicopter (quad/hexa/octo/tri/coax/heli)",
    "fixed-wing": "Vehicle is a fixed-wing aircraft",
    "vtol": "Vehicle is a VTOL aircraft",
    "ground-rover": "Vehicle is a ground rover",
    "surface-boat": "Vehicle is a surface vessel",
    "submarine": "Vehicle is an underwater vehicle",
    "kinematic-sim": "Built-in kinematic simulator standing in for an autopilot",
    # navigation sensors (from the autopilot's own SYS_STATUS report)
    "gnss": "Satellite positioning",
    "imu": "Gyroscope and accelerometer",
    "magnetometer": "Compass",
    "barometer": "Barometric altitude",
    "airspeed": "Differential-pressure airspeed sensor",
    "optical-flow": "Optical-flow velocity sensor",
    "rangefinder": "Distance sensor (laser/sonar)",
    "proximity": "Obstacle proximity sensing",
    "vision-position": "External/visual position estimate",
    # payload sensors
    "rgb-camera": "Visible-light camera",
    "thermal-camera": "Thermal (LWIR) camera",
    "radiometric-thermal": "Thermal camera with per-pixel temperature",
    "depth-camera": "Depth / stereo camera",
    "nir-camera": "Near-infrared camera (e.g. a face sign-in camera)",
    "hyperspectral-camera": "Hyperspectral imager (many narrow bands)",
    "multispectral-camera": "Multispectral imager (a few broad bands)",
    "lidar": "Scanning lidar",
    "gimbal": "Camera gimbal",
    # compute available to model modules
    "accelerator-cuda": "NVIDIA GPU usable by CUDA",
    "accelerator-jetson": "NVIDIA Jetson module",
}

DEVICE_KINDS = ("vehicle", "sensor", "camera", "gimbal", "compute")
# Addresses that reach a live physical sensor. A device read through one of
# these (and not flagged simulated) is real sensing in every mode, including
# sim mode, where the vehicle is simulated but a plugged-in camera is not.
LIVE_ADDRESS_KEYS = ("opencv_index", "v4l2", "stream_url", "libcamera")


@dataclass
class Device:
    """One physical (or simulated) piece of hardware."""

    id: str                       # stable within a boot: "mavlink:1:1", "v4l2:/dev/video0"
    kind: str                     # one of DEVICE_KINDS
    label: str                    # human-readable: "PX4 quadrotor", "FLIR Lepton (PureThermal)"
    capabilities: list[str]
    source: str                   # mavlink | usb | v4l2 | gazebo | sim | declared | system
    confidence: str               # confirmed | inferred | declared
    evidence: list[str] = field(default_factory=list)
    # How a module reaches the device. Keys are source-specific, e.g.
    #   {"v4l2": "/dev/video2"}  {"opencv_index": 0}  {"gz_topic": "/world/..."}
    #   {"mavlink": "udp://:14540", "sysid": 1, "compid": 100}
    #   {"envi_dir": "/data/hsi"}  {"sim": "thermal"}
    address: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    simulated: bool = False

    @property
    def is_live_sensor(self) -> bool:
        """A real camera or sensor read live, as opposed to simulated or recorded data."""
        return (not self.simulated and self.kind in ("camera", "sensor")
                and any(k in self.address for k in LIVE_ADDRESS_KEYS))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> "Device":
        return Device(
            id=str(raw["id"]),
            kind=str(raw.get("kind", "sensor")),
            label=str(raw.get("label", raw["id"])),
            capabilities=list(raw.get("capabilities", [])),
            source=str(raw.get("source", "declared")),
            confidence=str(raw.get("confidence", "declared")),
            evidence=list(raw.get("evidence", [])),
            address=dict(raw.get("address", {})),
            details=dict(raw.get("details", {})),
            simulated=bool(raw.get("simulated", False)),
        )


@dataclass
class DetectorReport:
    """What one detector did, including when it found nothing or could not run.

    A detector that silently returns nothing is indistinguishable from one that
    looked and found nothing. The report keeps them apart.
    """

    detector: str
    ran: bool
    devices: list[Device] = field(default_factory=list)
    note: str = ""
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "detector": self.detector,
            "ran": self.ran,
            "found": len(self.devices),
            "note": self.note,
            "elapsed_s": round(self.elapsed_s, 3),
        }


@dataclass
class HardwareInventory:
    """Merged view over every detector's findings."""

    mode: str = "sim"                       # sim | hardware
    devices: list[Device] = field(default_factory=list)
    reports: list[DetectorReport] = field(default_factory=list)
    # Conditions an operator must see before trusting a mission to this
    # inventory -- e.g. a MAVLink vehicle answering in sim mode with no
    # simulator in sight, which may be a real aircraft.
    warnings: list[str] = field(default_factory=list)

    def add_report(self, report: DetectorReport) -> None:
        self.reports.append(report)
        for dev in report.devices:
            self.add(dev)

    def add(self, device: Device) -> None:
        """Insert, merging with an existing record for the same device id.

        On a collision the higher-confidence record wins its label and
        confidence, capabilities and evidence are unioned. A declared device
        later confirmed by a detector is therefore upgraded, not duplicated.
        """
        for i, existing in enumerate(self.devices):
            if existing.id != device.id:
                continue
            keep, other = (
                (device, existing)
                if CONFIDENCE_ORDER.get(device.confidence, 0)
                > CONFIDENCE_ORDER.get(existing.confidence, 0)
                else (existing, device)
            )
            merged = Device(
                id=keep.id,
                kind=keep.kind,
                label=keep.label,
                capabilities=_union(keep.capabilities, other.capabilities),
                source=keep.source,
                confidence=keep.confidence,
                evidence=_union(keep.evidence, other.evidence),
                address={**other.address, **keep.address},
                details={**other.details, **keep.details},
                simulated=keep.simulated and other.simulated,
            )
            self.devices[i] = merged
            return
        self.devices.append(device)

    # -- queries -------------------------------------------------------------
    @property
    def capabilities(self) -> set[str]:
        caps: set[str] = set()
        for dev in self.devices:
            caps.update(dev.capabilities)
        return caps

    def providing(self, capability: str) -> list[Device]:
        """Devices offering a capability, best evidence first."""
        found = [d for d in self.devices if capability in d.capabilities]
        return sorted(found, key=lambda d: -CONFIDENCE_ORDER.get(d.confidence, 0))

    def vehicle(self) -> Device | None:
        vehicles = [d for d in self.devices if d.kind == "vehicle"]
        if not vehicles:
            return None
        return sorted(vehicles, key=lambda d: -CONFIDENCE_ORDER.get(d.confidence, 0))[0]

    def vehicle_class(self) -> str | None:
        """multirotor | fixed-wing | vtol | ground-rover | surface-boat | submarine."""
        v = self.vehicle()
        if v is None:
            return None
        for cls in ("multirotor", "vtol", "fixed-wing", "ground-rover", "surface-boat", "submarine"):
            if cls in v.capabilities:
                return cls
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "vehicle_class": self.vehicle_class(),
            "capabilities": sorted(self.capabilities),
            "devices": [d.to_dict() for d in self.devices],
            "detectors": [r.to_dict() for r in self.reports],
            "warnings": list(self.warnings),
        }

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> "HardwareInventory":
        inv = HardwareInventory(mode=str(raw.get("mode", "sim")))
        for d in raw.get("devices", []):
            inv.add(Device.from_dict(d))
        inv.warnings = list(raw.get("warnings", []))
        return inv

    def summary_for_agent(self) -> dict[str, Any]:
        """Compact view for the model's context: no addresses, no raw details."""
        return {
            "mode": self.mode,
            "vehicle_class": self.vehicle_class(),
            "devices": [
                {
                    "id": d.id,
                    "label": d.label,
                    "capabilities": d.capabilities,
                    "confidence": d.confidence,
                    "simulated": d.simulated,
                }
                for d in self.devices
            ],
        }


def _union(a: list, b: list) -> list:
    out = list(a)
    for x in b:
        if x not in out:
            out.append(x)
    return out
