"""Hardware detection: build the inventory the rest of the firmware keys off.

    inventory = detect_all(config)

runs every enabled detector, merges their findings, and adds the built-in
simulator's devices in sim mode. See atlasfw/inventory.py for what the records
mean and docs/ARCHITECTURE.md for the detector table.
"""
from __future__ import annotations

import time
from typing import Any

from ..inventory import DetectorReport, Device, HardwareInventory
from . import compute, gazebo, mavlink, usb

SIM_SENSOR_LABELS = {
    "rgb-camera": "simulated RGB camera",
    "thermal-camera": "simulated radiometric thermal camera",
    "hyperspectral-camera": "simulated hyperspectral imager (400-1000 nm)",
    "depth-camera": "simulated depth camera",
    "lidar": "simulated planar lidar (360 deg, 40 m)",
}


def declared_devices(entries: list[dict[str, Any]]) -> DetectorReport:
    devices = []
    for i, raw in enumerate(entries or []):
        caps = list(raw.get("capabilities", []))
        devices.append(Device(
            id=f"declared:{raw.get('id', i)}", kind=str(raw.get("kind", "camera" if any(
                c.endswith("-camera") for c in caps) else "sensor")),
            label=str(raw.get("label", raw.get("id", f"declared device {i}"))),
            capabilities=caps, source="declared", confidence="declared",
            evidence=["declared in config; not verified by any detector"],
            address=dict(raw.get("address", {})), details=dict(raw.get("details", {})),
            simulated=bool(raw.get("simulated", False)),
        ))
    return DetectorReport("declared", ran=True, devices=devices, note=f"{len(devices)} declared")


def sim_devices(vehicle_class: str | None, sensors: list[str], with_vehicle: bool) -> DetectorReport:
    """Devices provided by the built-in kinematic simulator."""
    devices: list[Device] = []
    if with_vehicle and vehicle_class in ("multirotor", "ground-rover"):
        label = "kinematic multirotor" if vehicle_class == "multirotor" else "kinematic ground rover"
        devices.append(Device(
            id="sim:vehicle", kind="vehicle", label=f"{label} (simulated)",
            capabilities=["kinematic-sim", vehicle_class, "gnss", "imu"],
            source="sim", confidence="confirmed",
            evidence=["built-in kinematic simulator (no PX4 heartbeat was used)"],
            address={"sim": "vehicle"}, details={"vehicle_class": vehicle_class}, simulated=True,
        ))
    for cap in sensors or []:
        devices.append(Device(
            id=f"sim:{cap}", kind="camera" if cap.endswith("-camera") else "sensor",
            label=SIM_SENSOR_LABELS.get(cap, f"simulated {cap}"),
            capabilities=[cap] + (["radiometric-thermal"] if cap == "thermal-camera" else []),
            source="sim", confidence="confirmed",
            evidence=["built-in simulator sensor rendering the scenario world"],
            address={"sim": cap}, simulated=True,
        ))
    return DetectorReport("sim", ran=True, devices=devices, note=f"{len(devices)} simulated device(s)")


def detect_all(cfg) -> HardwareInventory:
    """Run detection as configured. `cfg` is an atlasfw.config.Config."""
    inv = HardwareInventory(mode=cfg.mode)
    d = cfg.detect
    sim = cfg.mode == "sim"

    mav_vehicle = None
    if d.get("mavlink", True) and cfg.vehicle.get("mavlink"):
        rep = mavlink.detect(cfg.vehicle["mavlink"], float(d.get("mavlink_listen_s", 3.0)), simulated=sim)
        if sim:
            for dev in rep.devices:
                dev.evidence.append("treated as PX4 SITL because mode=sim")
        inv.add_report(rep)
        mav_vehicle = next((x for x in rep.devices if x.kind == "vehicle"), None)
    else:
        inv.reports.append(DetectorReport("mavlink", ran=False, note="disabled"))

    gz_worlds: list[str] = []
    if d.get("gazebo", True) and sim:
        rep = gazebo.detect()
        gz_worlds = getattr(rep, "worlds", [])
        inv.add_report(rep)

    if d.get("usb", True):
        extra = {}
        for key, val in (d.get("usb_ids") or {}).items():
            vid, _, pid = key.lower().partition(":")
            extra[(vid, pid or None)] = (val.get("label", key), list(val.get("capabilities", [])))
        inv.add_report(usb.detect(opencv_probe=bool(d.get("opencv_probe", False)), extra_ids=extra))

    if d.get("compute", True):
        inv.add_report(compute.detect())

    inv.add_report(declared_devices(cfg.hardware))

    if sim:
        s = cfg.sim
        vclass = {"rover": "ground-rover", "multirotor": "multirotor",
                  "ground-rover": "ground-rover", "none": None}.get(str(s.get("vehicle", "multirotor")))
        # A PX4 SITL vehicle on the link takes precedence over the kinematic
        # stand-in: never two vehicles in one inventory.
        # Likewise, a sensor Gazebo already provides is not duplicated by a
        # kinematic-world stand-in.
        sensors = [c for c in (s.get("sensors") or []) if not (gz_worlds and inv.providing(c))]
        inv.add_report(sim_devices(vclass, sensors, with_vehicle=mav_vehicle is None))

        if mav_vehicle is not None and not gz_worlds and not s.get("px4_sitl_without_gazebo", False):
            inv.warnings.append(
                f"{mav_vehicle.label} answered on {cfg.vehicle['mavlink']} in sim mode, but no Gazebo "
                "world is running. If this is a REAL vehicle (e.g. through mavlink-router), stop now: "
                "sim mode attaches actuating modules. For SIH/headless SITL without Gazebo, set "
                "sim.px4_sitl_without_gazebo: true to confirm it is simulated."
            )
    return inv


__all__ = ["detect_all", "declared_devices", "sim_devices"]
