"""USB / V4L2 detector: cameras and imagers plugged into the companion computer.

Linux exposes everything needed without opening a stream:

  /sys/class/video4linux/videoN/name        the driver's device name
  /sys/class/video4linux/videoN/device/..   the USB device: idVendor, idProduct,
                                            manufacturer, product
  VIDIOC_QUERYCAP / VIDIOC_ENUM_FMT ioctls  whether the node captures video, and
                                            which pixel formats it offers

Classification, strongest evidence first:

  1. VID:PID in KNOWN_DEVICES               -> confirmed
  2. pixel format: Y16 (16-bit grey, the radiometric format thermal cores use)
     -> thermal; Z16 -> depth                -> inferred
  3. device/product name keywords            -> inferred
  4. any other capture node                  -> rgb-camera, inferred

The ioctls only query; nothing here starts streaming or changes a setting.
Non-video USB devices are matched against KNOWN_DEVICES too (some imagers,
e.g. XIMEA, use their own driver instead of V4L2).

KNOWN_DEVICES is deliberately short: only IDs we are confident of. Extend it
in config (`detect.usb_ids`) rather than guessing -- a wrong entry would
"confirm" hardware that is not there.
"""
from __future__ import annotations

import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

from ..inventory import DetectorReport, Device

# (vid, pid or None for any) -> (label, capabilities)
KNOWN_DEVICES: dict[tuple[str, str | None], tuple[str, list[str]]] = {
    ("1e4e", "0100"): ("FLIR Lepton on PureThermal board", ["thermal-camera", "radiometric-thermal"]),
    ("09cb", "4007"): ("FLIR Boson", ["thermal-camera"]),
    ("289d", "0010"): ("Seek Thermal Compact", ["thermal-camera"]),
    ("289d", "0011"): ("Seek Thermal CompactPRO", ["thermal-camera"]),
    ("8086", "0b07"): ("Intel RealSense D435", ["depth-camera", "rgb-camera"]),
    ("8086", "0b3a"): ("Intel RealSense D435i", ["depth-camera", "rgb-camera"]),
    ("8086", "0b5c"): ("Intel RealSense D455", ["depth-camera", "rgb-camera"]),
    ("03e7", "2485"): ("Luxonis OAK (Myriad X, unbooted)", ["depth-camera", "rgb-camera"]),
    ("03e7", "f63b"): ("Luxonis OAK (Myriad X)", ["depth-camera", "rgb-camera"]),
}
# Vendors whose products we recognise but whose spectrum we cannot tell from
# the ID alone. Reported with no capability and a prompt to declare it.
KNOWN_VENDORS: dict[str, str] = {
    "20f7": "XIMEA (some models are hyperspectral xiSpec imagers)",
}

NAME_HINTS: list[tuple[tuple[str, ...], list[str]]] = [
    (("hyperspectral", "xispec", "specim", "cubert", "headwall", "resonon"), ["hyperspectral-camera"]),
    (("multispectral", "micasense", "sequoia", "altum", "rededge"), ["multispectral-camera"]),
    (("thermal", "lepton", "boson", "purethermal", "seek", "flir", "infiray", "topdon",
      "hikmicro", "radiometric", "lwir"), ["thermal-camera"]),
    (("realsense", "depth", "stereo", "oak-d", "zed"), ["depth-camera"]),
]

# ioctl request numbers (linux/videodev2.h), computed for the struct sizes below.
VIDIOC_QUERYCAP = 0x80685600       # _IOR('V', 0, struct v4l2_capability /*104*/)
VIDIOC_ENUM_FMT = 0xC0405602       # _IOWR('V', 2, struct v4l2_fmtdesc /*64*/)
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_DEVICE_CAPS = 0x80000000
V4L2_BUF_TYPE_VIDEO_CAPTURE = 1


def fourcc(code: int) -> str:
    return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))


def query_v4l2(dev_path: str) -> tuple[bool | None, list[str]]:
    """(is_capture_node, pixel formats). (None, []) if the node can't be opened."""
    try:
        import fcntl  # Linux only
    except ImportError:
        return None, []
    try:
        fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return None, []
    try:
        buf = bytearray(104)
        try:
            fcntl.ioctl(fd, VIDIOC_QUERYCAP, buf)
        except OSError:
            return None, []
        caps, device_caps = struct.unpack_from("<II", buf, 84)
        effective = device_caps if caps & V4L2_CAP_DEVICE_CAPS else caps
        is_capture = bool(effective & V4L2_CAP_VIDEO_CAPTURE)
        formats: list[str] = []
        if is_capture:
            for index in range(32):
                desc = bytearray(64)
                struct.pack_into("<II", desc, 0, index, V4L2_BUF_TYPE_VIDEO_CAPTURE)
                try:
                    fcntl.ioctl(fd, VIDIOC_ENUM_FMT, desc)
                except OSError:
                    break
                formats.append(fourcc(struct.unpack_from("<I", desc, 44)[0]).strip())
        return is_capture, formats
    finally:
        os.close(fd)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _usb_parent(sys_dev: Path) -> Path | None:
    """Walk up from a sysfs device to the USB device holding idVendor."""
    try:
        p = sys_dev.resolve()
    except OSError:
        return None
    for _ in range(6):
        if (p / "idVendor").exists():
            return p
        if p.parent == p:
            break
        p = p.parent
    return None


def classify_camera(name: str, vid: str, pid: str, formats: list[str],
                    product: str = "", extra_ids: dict | None = None) -> tuple[str, list[str], str, list[str]]:
    """-> (label, capabilities, confidence, evidence)."""
    table = dict(KNOWN_DEVICES)
    table.update(extra_ids or {})
    evidence: list[str] = []
    if vid:
        evidence.append(f"USB {vid}:{pid}" + (f" '{product}'" if product else ""))
    known = table.get((vid, pid)) or table.get((vid, None))
    if known:
        label, caps = known
        return label, list(caps), "confirmed", evidence + [f"VID:PID matches known device '{label}'"]

    caps: list[str] = []
    if "Y16" in formats:
        caps += ["thermal-camera", "radiometric-thermal"]
        evidence.append("offers Y16 (16-bit greyscale), the radiometric format thermal cores use")
    if "Z16" in formats:
        caps.append("depth-camera")
        evidence.append("offers Z16 (16-bit depth)")
    text = f"{name} {product}".lower()
    for words, hinted in NAME_HINTS:
        hit = next((w for w in words if w in text), None)
        if hit:
            for c in hinted:
                if c not in caps:
                    caps.append(c)
            evidence.append(f"name contains '{hit}'")
    if not caps:
        caps = ["rgb-camera"]
        evidence.append("generic video capture node" + (f" (formats: {', '.join(formats)})" if formats else ""))
    elif formats and any(f in formats for f in ("MJPG", "YUYV", "NV12", "RGB3", "BGR3")) and "thermal-camera" not in caps:
        # Depth cameras usually also expose a colour stream.
        caps.append("rgb-camera")
    label = name or product or "video device"
    return label, caps, "inferred", evidence


def scan_v4l2(sys_root: Path, dev_root: Path, extra_ids: dict | None = None) -> list[Device]:
    devices: list[Device] = []
    v4l = sys_root / "class" / "video4linux"
    if not v4l.is_dir():
        return devices
    seen_usb: set[str] = set()
    for node in sorted(v4l.iterdir(), key=lambda p: (len(p.name), p.name)):
        if not node.name.startswith("video"):
            continue
        dev_path = str(dev_root / node.name)
        name = _read(node / "name")
        usb = _usb_parent(node / "device")
        vid = _read(usb / "idVendor") if usb else ""
        pid = _read(usb / "idProduct") if usb else ""
        product = _read(usb / "product") if usb else ""
        is_capture, formats = query_v4l2(dev_path)
        if is_capture is False:
            continue  # metadata / output node of a camera we list via its capture node
        # A UVC camera often registers several capture-capable nodes; keep the
        # first per physical USB device unless the formats differ in kind.
        usb_key = str(usb) if usb else dev_path
        if usb_key in seen_usb and not ({"Y16", "Z16"} & set(formats)):
            continue
        seen_usb.add(usb_key)
        label, caps, confidence, evidence = classify_camera(name, vid, pid, formats, product, extra_ids)
        if is_capture is None:
            evidence.append(f"could not open {dev_path} to query formats (permissions?)")
        devices.append(Device(
            id=f"v4l2:{dev_path}", kind="camera", label=label, capabilities=caps,
            source="v4l2", confidence=confidence, evidence=evidence,
            address={"v4l2": dev_path},
            details={"vid": vid, "pid": pid, "formats": formats, "product": product},
        ))
    return devices


def scan_usb_bus(sys_root: Path, already: set[str], extra_ids: dict | None = None) -> list[Device]:
    """Known imagers that are not V4L2 devices."""
    table = dict(KNOWN_DEVICES)
    table.update(extra_ids or {})
    out: list[Device] = []
    bus = sys_root / "bus" / "usb" / "devices"
    if not bus.is_dir():
        return out
    for dev in sorted(bus.iterdir()):
        vid, pid = _read(dev / "idVendor"), _read(dev / "idProduct")
        if not vid or f"{vid}:{pid}" in already:
            continue
        product = _read(dev / "product")
        known = table.get((vid, pid))
        if known:
            label, caps = known
            out.append(Device(
                id=f"usb:{vid}:{pid}:{dev.name}", kind="camera", label=label, capabilities=list(caps),
                source="usb", confidence="confirmed",
                evidence=[f"USB {vid}:{pid} '{product}' matches known device (no V4L2 node)"],
                address={"usb": dev.name}, details={"vid": vid, "pid": pid, "product": product},
            ))
        elif vid in KNOWN_VENDORS:
            out.append(Device(
                id=f"usb:{vid}:{pid}:{dev.name}", kind="camera", label=f"{KNOWN_VENDORS[vid]} '{product}'",
                capabilities=[], source="usb", confidence="inferred",
                evidence=[f"USB {vid}:{pid} '{product}': vendor recognised, spectrum unknown -- "
                          "declare it under `hardware:` in the config to bind a module"],
                address={"usb": dev.name}, details={"vid": vid, "pid": pid, "product": product},
            ))
    return out


def scan_libcamera() -> list[Device]:
    """Raspberry Pi CSI cameras (libcamera), which are not UVC devices."""
    tool = shutil.which("rpicam-hello") or shutil.which("libcamera-hello")
    if not tool:
        return []
    try:
        out = subprocess.run([tool, "--list-cameras"], capture_output=True, text=True, timeout=8).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    devices = []
    for line in out.splitlines():
        line = line.strip()
        # e.g. "0 : imx708 [4608x2592 10-bit RGGB] (/base/soc/i2c0mux/i2c@1/imx708@1a)"
        if line[:1].isdigit() and " : " in line:
            idx, rest = line.split(" : ", 1)
            sensor = rest.split()[0]
            caps = ["thermal-camera"] if "lepton" in sensor.lower() else ["rgb-camera"]
            devices.append(Device(
                id=f"libcamera:{idx.strip()}", kind="camera", label=f"CSI camera {sensor}",
                capabilities=caps, source="usb", confidence="confirmed",
                evidence=[f"{Path(tool).name} --list-cameras: {line}"],
                address={"libcamera": int(idx.strip())}, details={"sensor": sensor},
            ))
    return devices


def probe_opencv(max_index: int = 4) -> list[Device]:
    """Portable fallback (Windows/macOS): try opening camera indices.

    Off by default: opening a webcam lights its LED and may prompt for
    permission, which a detector should not do unasked.
    """
    try:
        import cv2  # type: ignore
    except ImportError:
        return []
    out = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        try:
            if not cap.isOpened():
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            out.append(Device(
                id=f"opencv:{i}", kind="camera", label=f"camera #{i} ({w}x{h})",
                capabilities=["rgb-camera"], source="usb", confidence="inferred",
                evidence=[f"OpenCV opened index {i} and read a {w}x{h} frame"],
                address={"opencv_index": i}, details={"width": w, "height": h},
            ))
        finally:
            cap.release()
    return out


def detect(sys_root: str | Path = "/sys", dev_root: str | Path = "/dev",
           opencv_probe: bool = False, extra_ids: dict | None = None,
           libcamera: bool = True) -> DetectorReport:
    t0 = time.monotonic()
    sys_root, dev_root = Path(sys_root), Path(dev_root)
    if not (sys_root / "class").is_dir():
        if opencv_probe:
            devs = probe_opencv()
            return DetectorReport("usb", ran=True, devices=devs,
                                  note="no sysfs; probed OpenCV camera indices",
                                  elapsed_s=time.monotonic() - t0)
        return DetectorReport("usb", ran=False,
                              note="no Linux sysfs here; enable detect.opencv_probe to probe cameras portably",
                              elapsed_s=time.monotonic() - t0)
    devices = scan_v4l2(sys_root, dev_root, extra_ids)
    seen = {f"{d.details.get('vid')}:{d.details.get('pid')}" for d in devices if d.details.get("vid")}
    devices += scan_usb_bus(sys_root, seen, extra_ids)
    if libcamera:
        devices += scan_libcamera()
    if opencv_probe and not devices:
        devices += probe_opencv()
    return DetectorReport("usb", ran=True, devices=devices,
                          note=f"{len(devices)} imaging device(s)", elapsed_s=time.monotonic() - t0)
