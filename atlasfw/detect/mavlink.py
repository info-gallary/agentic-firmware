"""MAVLink detector: what is on the autopilot link, by its own declaration.

Listens passively for a few seconds and classifies every component that sends
a HEARTBEAT. The autopilot's HEARTBEAT carries its vehicle type (quadrotor,
ground rover, ...) and autopilot family (PX4, ArduPilot); camera and gimbal
components announce themselves the same way; the autopilot's SYS_STATUS
bitmask says which onboard sensors (GNSS, optical flow, rangefinder, ...) it
has. All of that is protocol-level self-identification, so every device found
here is `confirmed`.

THIS DETECTOR NEVER TRANSMITS. It opens a socket (or serial port) for reading
only. That is what makes it safe to point at a real flight controller in
`hardware` mode, where no actuating module is allowed to attach.

Endpoints (MAVSDK spellings accepted):
    udp://:14540  udpin://0.0.0.0:14540   listen on a UDP port (PX4 SITL default)
    tcp://host:port                       connect and read
    serial:///dev/ttyACM0:57600           read a serial port (needs pyserial)

On a real vehicle the serial port is usually owned by mavlink-router, which
fans it out to UDP endpoints; point detection at one of those.
"""
from __future__ import annotations

import socket
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

from ..inventory import DetectorReport, Device
from .mavlink_wire import FrameParser, Message

# MAV_TYPE -> (vehicle class capability, human label). Values from the MAVLink
# common dialect's MAV_TYPE enum.
VEHICLE_TYPES: dict[int, tuple[str, str]] = {
    1: ("fixed-wing", "fixed-wing aircraft"),
    2: ("multirotor", "quadrotor"),
    3: ("multirotor", "coaxial helicopter"),
    4: ("multirotor", "helicopter"),
    10: ("ground-rover", "ground rover"),
    11: ("surface-boat", "surface boat"),
    12: ("submarine", "submarine"),
    13: ("multirotor", "hexarotor"),
    14: ("multirotor", "octorotor"),
    15: ("multirotor", "tricopter"),
    19: ("vtol", "VTOL tailsitter (duo)"),
    20: ("vtol", "VTOL tailsitter (quad)"),
    21: ("vtol", "VTOL tiltrotor"),
    22: ("vtol", "VTOL fixed-rotor"),
    23: ("vtol", "VTOL tailsitter"),
    24: ("vtol", "VTOL tiltwing"),
    29: ("multirotor", "dodecarotor"),
    35: ("multirotor", "decarotor"),
    43: ("multirotor", "multirotor"),
}
MAV_TYPE_GCS = 6
MAV_TYPE_ONBOARD_CONTROLLER = 18
MAV_TYPE_GIMBAL = 26
MAV_TYPE_ADSB = 27
MAV_TYPE_CAMERA = 30

AUTOPILOTS = {12: ("px4-flight-controller", "PX4"), 3: ("ardupilot-flight-controller", "ArduPilot")}

MAV_COMP_ID_AUTOPILOT1 = 1
CAMERA_COMP_IDS = set(range(100, 106))           # MAV_COMP_ID_CAMERA .. CAMERA6
GIMBAL_COMP_IDS = {154} | set(range(171, 176))   # MAV_COMP_ID_GIMBAL, GIMBAL2..6

# SYS_STATUS onboard_control_sensors_present bits -> capability.
SENSOR_BITS: list[tuple[int, str, str]] = [
    (0x01, "imu", "3D gyro"),
    (0x02, "imu", "3D accelerometer"),
    (0x04, "magnetometer", "3D magnetometer"),
    (0x08, "barometer", "absolute pressure"),
    (0x10, "airspeed", "differential pressure"),
    (0x20, "gnss", "GPS"),
    (0x40, "optical-flow", "optical flow"),
    (0x80, "vision-position", "vision position"),
    (0x100, "rangefinder", "laser/distance position"),
    (0x4000000, "proximity", "proximity"),
]
BATTERY_BIT = 0x2000000


@dataclass
class Component:
    sysid: int
    compid: int
    mav_type: int
    autopilot: int
    heartbeats: int = 0
    sys_status: dict = field(default_factory=dict)
    position: dict = field(default_factory=dict)
    distance_sensor: bool = False


def _open(endpoint: str, timeout_s: float):
    """Return (read_fn(max_wait) -> bytes, close_fn). Never a write function."""
    parsed = urlparse(endpoint)
    scheme = (parsed.scheme or "").lower()
    if scheme in ("udp", "udpin"):
        host = parsed.hostname or "0.0.0.0"
        port = parsed.port or 14540
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))

        def read(wait: float) -> bytes:
            sock.settimeout(max(0.01, wait))
            try:
                data, _ = sock.recvfrom(65535)
                return data
            except (socket.timeout, BlockingIOError):
                return b""

        return read, sock.close
    if scheme in ("tcp", "tcpout"):
        sock = socket.create_connection((parsed.hostname or "127.0.0.1", parsed.port or 5760),
                                        timeout=timeout_s)

        def read(wait: float) -> bytes:
            sock.settimeout(max(0.01, wait))
            try:
                return sock.recv(65535)
            except socket.timeout:
                return b""

        return read, sock.close
    if scheme == "serial":
        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise RuntimeError("serial detection needs pyserial: pip install pyserial") from exc
        path, _, baud = (parsed.netloc + parsed.path).rpartition(":")
        if not path:
            path, baud = parsed.netloc + parsed.path, "57600"
        port = serial.Serial(path, int(baud or 57600), timeout=0.1)

        def read(wait: float) -> bytes:
            port.timeout = max(0.01, wait)
            return port.read(4096)

        return read, port.close
    raise RuntimeError(f"unsupported MAVLink endpoint scheme {scheme!r} in {endpoint!r}")


def listen(endpoint: str, duration_s: float = 3.0) -> tuple[dict[tuple[int, int], Component], FrameParser]:
    """Collect components for `duration_s`. Returns early once the autopilot
    has sent a HEARTBEAT and a SYS_STATUS and a full second has passed."""
    read, close = _open(endpoint, duration_s)
    parser = FrameParser()
    comps: dict[tuple[int, int], Component] = {}
    t0 = time.monotonic()
    try:
        while (elapsed := time.monotonic() - t0) < duration_s:
            data = read(min(0.25, duration_s - elapsed))
            if data:
                for msg in parser.feed(data):
                    _absorb(comps, msg)
            ap = next((c for c in comps.values() if c.autopilot in AUTOPILOTS), None)
            if ap and ap.sys_status and elapsed > 1.0:
                break
    finally:
        close()
    return comps, parser


def _absorb(comps: dict[tuple[int, int], Component], msg: Message) -> None:
    key = (msg.sysid, msg.compid)
    if msg.msgid == 0:
        c = comps.get(key)
        if c is None:
            c = comps[key] = Component(msg.sysid, msg.compid, msg.fields["type"], msg.fields["autopilot"])
        c.mav_type, c.autopilot = msg.fields["type"], msg.fields["autopilot"]
        c.heartbeats += 1
        return
    c = comps.get(key)
    if c is None:
        return  # data before a heartbeat: attribute it once the heartbeat arrives
    if msg.msgid == 1:
        c.sys_status = msg.fields
    elif msg.msgid == 33:
        c.position = msg.fields
    elif msg.msgid == 132:
        c.distance_sensor = True


def classify(comps: dict[tuple[int, int], Component], endpoint: str,
             simulated: bool = False) -> list[Device]:
    """Turn heard components into Device records."""
    devices: list[Device] = []
    for (sysid, compid), c in sorted(comps.items()):
        addr = {"mavlink": endpoint, "sysid": sysid, "compid": compid}
        hb = f"HEARTBEAT x{c.heartbeats} from sys {sysid} comp {compid}"
        if c.autopilot in AUTOPILOTS and c.mav_type in VEHICLE_TYPES:
            fc_cap, fc_name = AUTOPILOTS[c.autopilot]
            vclass, vlabel = VEHICLE_TYPES[c.mav_type]
            details: dict = {"mav_type": c.mav_type, "autopilot": fc_name}
            if c.position:
                details["position"] = {
                    "lat": c.position["lat"] / 1e7, "lon": c.position["lon"] / 1e7,
                    "rel_alt_m": c.position["relative_alt"] / 1000.0,
                }
            devices.append(Device(
                id=f"mavlink:{sysid}:{compid}", kind="vehicle",
                label=f"{fc_name} {vlabel}", capabilities=[fc_cap, vclass],
                source="mavlink", confidence="confirmed",
                evidence=[f"{hb}: type={c.mav_type} ({vlabel}), autopilot={c.autopilot} ({fc_name})"],
                address=addr, details=details, simulated=simulated,
            ))
            devices.extend(_onboard_sensors(c, addr, simulated))
        elif c.mav_type == MAV_TYPE_CAMERA or compid in CAMERA_COMP_IDS:
            devices.append(Device(
                id=f"mavlink:{sysid}:{compid}", kind="camera", label="MAVLink camera",
                capabilities=["rgb-camera"], source="mavlink",
                # A MAVLink camera announces that it is a camera, not what it
                # sees. RGB is the common case; a thermal payload should be
                # declared (or identified by a module querying CAMERA_INFORMATION).
                confidence="inferred",
                evidence=[f"{hb}: type={c.mav_type}; MAVLink camera component (spectrum not reported passively)"],
                address=addr, details={"mav_type": c.mav_type}, simulated=simulated,
            ))
        elif c.mav_type == MAV_TYPE_GIMBAL or compid in GIMBAL_COMP_IDS:
            devices.append(Device(
                id=f"mavlink:{sysid}:{compid}", kind="gimbal", label="MAVLink gimbal",
                capabilities=["gimbal"], source="mavlink", confidence="confirmed",
                evidence=[f"{hb}: type={c.mav_type} gimbal component"],
                address=addr, details={"mav_type": c.mav_type}, simulated=simulated,
            ))
        # GCS, onboard controllers, ADS-B etc. are heard but not hardware we bind to.
    return devices


def _onboard_sensors(c: Component, addr: dict, simulated: bool) -> list[Device]:
    out: list[Device] = []
    present = int(c.sys_status.get("present", 0) or 0)
    health = int(c.sys_status.get("health", 0) or 0)
    by_cap: dict[str, list[str]] = {}
    for bit, cap, label in SENSOR_BITS:
        if present & bit:
            state = "healthy" if health & bit else "reported UNHEALTHY"
            by_cap.setdefault(cap, []).append(f"SYS_STATUS bit 0x{bit:x} ({label}) present, {state}")
    if c.distance_sensor and "rangefinder" not in by_cap:
        by_cap["rangefinder"] = ["DISTANCE_SENSOR messages received"]
    for cap, evidence in by_cap.items():
        unhealthy = any("UNHEALTHY" in e for e in evidence)
        out.append(Device(
            id=f"mavlink:{c.sysid}:{c.compid}:{cap}", kind="sensor",
            label=f"autopilot {cap}" + (" (unhealthy)" if unhealthy else ""),
            capabilities=[cap], source="mavlink", confidence="confirmed",
            evidence=evidence, address=dict(addr), details={"healthy": not unhealthy},
            simulated=simulated,
        ))
    if present & BATTERY_BIT:
        remaining = c.sys_status.get("battery_remaining", -1)
        out.append(Device(
            id=f"mavlink:{c.sysid}:{c.compid}:battery", kind="sensor", label="battery monitor",
            capabilities=[], source="mavlink", confidence="confirmed",
            evidence=["SYS_STATUS battery bit present"], address=dict(addr),
            details={"remaining_pct": remaining if remaining >= 0 else None},
            simulated=simulated,
        ))
    return out


def detect(endpoint: str, duration_s: float = 3.0, simulated: bool = False) -> DetectorReport:
    t0 = time.monotonic()
    try:
        comps, parser = listen(endpoint, duration_s)
    except Exception as exc:  # port in use, no pyserial, unreachable TCP...
        return DetectorReport("mavlink", ran=False, note=f"{endpoint}: {type(exc).__name__}: {exc}",
                              elapsed_s=time.monotonic() - t0)
    devices = classify(comps, endpoint, simulated)
    if comps:
        note = (f"{endpoint}: {len(comps)} component(s), {parser.frames_seen} frames"
                + (f", {parser.crc_errors} CRC errors" if parser.crc_errors else ""))
    else:
        note = f"{endpoint}: no HEARTBEAT within {duration_s:.1f}s"
    return DetectorReport("mavlink", ran=True, devices=devices, note=note,
                          elapsed_s=time.monotonic() - t0)
