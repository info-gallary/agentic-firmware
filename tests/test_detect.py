"""Detection: MAVLink framing, live UDP listening, USB/V4L2 classification,
Gazebo topics, compute, and the sim-mode 'this may be a real vehicle' guard."""
from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

from atlasfw.config import Config
from atlasfw.detect import detect_all, mavlink, usb
from atlasfw.detect import compute, gazebo
from atlasfw.detect.mavlink_wire import FrameParser, encode_v2, x25_crc

HB_QUAD = {"type": 2, "autopilot": 12, "base_mode": 81, "system_status": 3, "mavlink_version": 3}
HB_ROVER = {"type": 10, "autopilot": 12, "system_status": 3, "mavlink_version": 3}
SYS = {"present": 0x01 | 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x2000000,
       "health": 0x01 | 0x02 | 0x04 | 0x08 | 0x40 | 0x2000000,   # GPS present but unhealthy
       "battery_remaining": 87}


def test_crc_reference_vector():
    # CRC-16/MCRF4XX check value for "123456789".
    assert x25_crc(b"123456789") == 0x6F91


def test_roundtrip_and_v2_truncation():
    frame = encode_v2(0, 1, 1, HB_QUAD)
    msgs = FrameParser().feed(frame)
    assert len(msgs) == 1 and msgs[0].name == "HEARTBEAT"
    assert msgs[0].fields["type"] == 2 and msgs[0].fields["autopilot"] == 12
    # custom_mode=0 is the leading field, mavlink_version the trailing one; a
    # message whose tail is zero must be truncated on the wire and restored.
    short = encode_v2(1, 1, 1, {"present": 0x20})
    assert len(short) < 12 + 43
    assert FrameParser().feed(short)[0].fields["present"] == 0x20


def test_corrupt_frame_rejected_and_stream_resyncs():
    good = encode_v2(0, 1, 1, HB_QUAD)
    bad = bytearray(good)
    bad[12] ^= 0xFF                       # flip a payload byte -> CRC mismatch
    p = FrameParser()
    msgs = p.feed(b"\x00junk\xfe\x03" + bytes(bad) + good)
    assert [m.name for m in msgs] == ["HEARTBEAT"]
    assert p.crc_errors >= 1


def test_split_delivery():
    data = encode_v2(0, 1, 1, HB_QUAD) + encode_v2(1, 1, 1, SYS)
    p = FrameParser()
    got = []
    for i in range(0, len(data), 5):
        got += p.feed(data[i:i + 5])
    assert [m.name for m in got] == ["HEARTBEAT", "SYS_STATUS"]


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _blast(port: int, frames: list[bytes], seconds: float = 1.6) -> threading.Thread:
    def run():
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            for f in frames:
                tx.sendto(f, ("127.0.0.1", port))
            time.sleep(0.05)
        tx.close()
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def test_udp_detection_of_px4_quadrotor_with_camera_and_sensors():
    port = _free_port()
    frames = [encode_v2(0, 1, 1, HB_QUAD), encode_v2(1, 1, 1, SYS),
              encode_v2(33, 1, 1, {"lat": 473977420, "lon": 85455940, "relative_alt": 1200}),
              encode_v2(0, 1, 100, {"type": 30, "autopilot": 8, "mavlink_version": 3}),
              encode_v2(0, 255, 190, {"type": 6, "autopilot": 8})]           # a GCS: ignored
    t = _blast(port, frames)
    report = mavlink.detect(f"udpin://127.0.0.1:{port}", duration_s=2.5)
    t.join()
    assert report.ran, report.note
    by_id = {d.id: d for d in report.devices}
    vehicle = by_id["mavlink:1:1"]
    assert vehicle.kind == "vehicle" and vehicle.confidence == "confirmed"
    assert set(vehicle.capabilities) == {"px4-flight-controller", "multirotor"}
    assert abs(vehicle.details["position"]["lat"] - 47.397742) < 1e-6
    caps = {c for d in report.devices for c in d.capabilities}
    assert {"gnss", "imu", "magnetometer", "barometer", "optical-flow", "rgb-camera"} <= caps
    gnss = by_id["mavlink:1:1:gnss"]
    assert gnss.details["healthy"] is False and "UNHEALTHY" in gnss.evidence[0]
    assert by_id["mavlink:1:100"].confidence == "inferred"     # camera: spectrum not reported
    assert not any(d.id.startswith("mavlink:255") for d in report.devices)


def test_udp_detection_of_rover_and_silence():
    port = _free_port()
    t = _blast(port, [encode_v2(0, 1, 1, HB_ROVER), encode_v2(1, 1, 1, SYS)])
    rep = mavlink.detect(f"udp://127.0.0.1:{port}", duration_s=2.5)
    t.join()
    v = next(d for d in rep.devices if d.kind == "vehicle")
    assert "ground-rover" in v.capabilities and v.label == "PX4 ground rover"

    quiet = mavlink.detect(f"udpin://127.0.0.1:{_free_port()}", duration_s=0.4)
    assert quiet.ran and quiet.devices == [] and "no HEARTBEAT" in quiet.note


def test_unsupported_endpoint_reports_not_ran():
    rep = mavlink.detect("carrier-pigeon://x", duration_s=0.1)
    assert rep.ran is False and "unsupported" in rep.note


def _fake_video(sys_root: Path, n: int, name: str, vid: str = "", pid: str = "", product: str = "") -> None:
    node = sys_root / "class" / "video4linux" / f"video{n}"
    dev = node / "device"
    dev.mkdir(parents=True)
    (node / "name").write_text(name)
    if vid:
        (dev / "idVendor").write_text(vid)
        (dev / "idProduct").write_text(pid)
        (dev / "product").write_text(product)


def test_usb_sysfs_classification(tmp_path):
    sys_root = tmp_path / "sys"
    _fake_video(sys_root, 0, "PureThermal (fw:v1.3.0): PureTh", "1e4e", "0100", "PureThermal")
    _fake_video(sys_root, 2, "HD USB Camera", "1234", "5678", "HD USB Camera")
    _fake_video(sys_root, 4, "Acme LWIR thermal core", "abcd", "0001", "")
    usbdev = sys_root / "bus" / "usb" / "devices" / "2-1"
    usbdev.mkdir(parents=True)
    (usbdev / "idVendor").write_text("20f7")
    (usbdev / "idProduct").write_text("3001")
    (usbdev / "product").write_text("xiSpec")
    rep = usb.detect(sys_root, tmp_path / "dev", libcamera=False)
    assert rep.ran
    by = {d.id: d for d in rep.devices}
    lepton = by[f"v4l2:{tmp_path / 'dev' / 'video0'}"]
    assert lepton.confidence == "confirmed" and "radiometric-thermal" in lepton.capabilities
    generic = by[f"v4l2:{tmp_path / 'dev' / 'video2'}"]
    assert generic.capabilities == ["rgb-camera"] and generic.confidence == "inferred"
    lwir = by[f"v4l2:{tmp_path / 'dev' / 'video4'}"]
    assert lwir.capabilities[0] == "thermal-camera" and lwir.confidence == "inferred"
    ximea = next(d for d in rep.devices if d.source == "usb")
    assert ximea.capabilities == [] and "declare it" in ximea.evidence[0]


def test_pixel_format_inference():
    label, caps, conf, ev = usb.classify_camera("Generic", "aaaa", "bbbb", ["Y16", "GREY"])
    assert caps == ["thermal-camera", "radiometric-thermal"] and conf == "inferred"
    _, caps, _, _ = usb.classify_camera("Cam", "aaaa", "bbbb", ["Z16", "YUYV"])
    assert caps == ["depth-camera", "rgb-camera"]
    _, caps, conf, _ = usb.classify_camera("x", "1234", "9999", [], extra_ids={("1234", "9999"): ("Mine", ["hyperspectral-camera"])})
    assert caps == ["hyperspectral-camera"] and conf == "confirmed"


def test_no_sysfs_reports_skipped(tmp_path):
    rep = usb.detect(tmp_path / "nothing", tmp_path, windows=False)
    assert rep.ran is False


def test_gazebo_topic_classification():
    base = "/world/default/model/x500_mono_cam_0/link/camera_link/sensor/imager/image"
    assert gazebo.classify(base, "gz.msgs.Image") == ("camera", ["rgb-camera"])
    assert gazebo.classify(base.replace("imager", "thermal_camera"), "gz.msgs.Image") == ("camera", ["thermal-camera"])
    assert gazebo.classify("/world/w/model/x500_depth_0/link/l/sensor/depth_camera/depth_image", "gz.msgs.Image")[1] == ["depth-camera"]
    assert gazebo.classify("/world/w/model/m/link/l/sensor/lidar_2d_v2/scan", "gz.msgs.LaserScan")[1] == ["lidar"]
    assert gazebo.classify("/world/w/model/m/link/l/sensor/imu_sensor/imu", "gz.msgs.IMU") is None


def test_gazebo_subscriber_is_not_a_sensor():
    """Verbatim `gz topic -i` output from PX4 SITL: the bridge only listens."""
    t = "/world/rover/model/rover_ackermann_0/link/lidar_sensor_link/sensor/lidar/scan"
    listening = (f"No publishers on topic [{t}]\nSubscribers [Address, Message Type]:\n"
                 "  tcp://127.0.0.1:37489, gz.msgs.LaserScan\n")
    assert gazebo.published_type(listening) == ""
    assert gazebo.classify(t, gazebo.published_type(listening)) is None
    real = ("Publishers [Address, Message Type]:\n  tcp://127.0.0.1:41389, gz.msgs.LaserScan\n"
            "Subscribers [Address, Message Type]:\n  tcp://127.0.0.1:37489, gz.msgs.LaserScan\n")
    assert gazebo.classify(t, gazebo.published_type(real)) == ("sensor", ["lidar"])
    assert gazebo.classify_bare("/depth_camera", "gz.msgs.Image") == ("camera", ["depth-camera"])
    assert gazebo.classify_bare("/depth_camera/points", "gz.msgs.PointCloudPacked") is None


def test_compute_jetson(tmp_path):
    (tmp_path / "proc" / "device-tree").mkdir(parents=True)
    (tmp_path / "proc" / "device-tree" / "model").write_bytes(b"NVIDIA Jetson Orin Nano\x00")
    rep = compute.detect(tmp_path)
    jet = next(d for d in rep.devices if d.id == "jetson:0")
    assert "accelerator-jetson" in jet.capabilities


def test_sim_mode_warns_when_mavlink_vehicle_has_no_simulator(monkeypatch):
    from atlasfw.inventory import DetectorReport, Device

    def fake_mav(endpoint, duration, simulated=False):
        return DetectorReport("mavlink", True, [Device("mavlink:1:1", "vehicle", "PX4 quadrotor",
                                                       ["px4-flight-controller", "multirotor"],
                                                       "mavlink", "confirmed", address={"mavlink": endpoint})])
    monkeypatch.setattr(mavlink, "detect", fake_mav)
    monkeypatch.setattr(gazebo, "detect", lambda: DetectorReport("gazebo", False, note="no gz"))
    cfg = Config.load(None, {"detect": {"usb": False, "compute": False}, "sim": {"sensors": []}})
    inv = detect_all(cfg)
    assert inv.vehicle().id == "mavlink:1:1"                   # PX4 wins over the kinematic stand-in
    assert not any(d.id == "sim:vehicle" for d in inv.devices)
    assert inv.warnings and "REAL vehicle" in inv.warnings[0]

    cfg2 = Config.load(None, {"detect": {"usb": False, "compute": False},
                              "sim": {"sensors": [], "px4_sitl_without_gazebo": True}})
    assert detect_all(cfg2).warnings == []


def test_declared_devices_are_never_confirmed():
    cfg = Config.load(None, {"mode": "hardware", "detect": {"mavlink": False, "usb": False, "compute": False},
                             "hardware": [{"id": "hsi0", "label": "Specim IQ",
                                           "capabilities": ["hyperspectral-camera"],
                                           "address": {"envi_dir": "/data"}}]})
    inv = detect_all(cfg)
    d = inv.providing("hyperspectral-camera")[0]
    assert d.confidence == "declared" and d.kind == "camera" and d.address == {"envi_dir": "/data"}
    assert not any(x.source == "sim" for x in inv.devices)     # no simulator in hardware mode
