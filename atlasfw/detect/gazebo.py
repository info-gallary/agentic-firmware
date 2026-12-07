"""Gazebo detector: sensors on simulated models in a running Gazebo world.

PX4 SITL with Gazebo publishes every sensor as a gz-transport topic:

    /world/<world>/model/<model>/link/<link>/sensor/<sensor>/image

`gz topic -l` lists them and `gz topic -i -t <topic>` names the message type,
which is the protocol-level identity of the sensor: gz.msgs.Image is a camera,
gz.msgs.LaserScan a lidar. Sensor names then separate thermal and depth
cameras from colour ones. Everything found here is `simulated`.

ONLY PUBLISHERS COUNT. `gz topic -l` also lists topics that something merely
subscribes to, and PX4's Gazebo bridge subscribes to lidar topics on every
vehicle. An earlier version of this file took the subscriber's message type as
proof and reported a "confirmed" lidar on airframes that have none.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import time

from ..inventory import DetectorReport, Device

SENSOR_TOPIC = re.compile(
    r"^/world/(?P<world>[^/]+)/model/(?P<model>[^/]+)(?:/model/(?P<sub>[^/]+))?"
    r"/link/(?P<link>[^/]+)/sensor/(?P<sensor>[^/]+)/(?P<stream>[^/]+)$"
)
INTERESTING_STREAMS = {"image", "depth_image", "scan", "points", "thermal"}


def _run(args: list[str], timeout: float) -> str:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout).stdout


def published_type(info: str) -> str:
    """Message type of the first PUBLISHER in `gz topic -i` output, or ""."""
    m = re.search(r"^Publishers[^\n]*\n((?:[ \t]+[^\n]*\n?)+)", info, re.M)
    t = re.search(r"gz\.msgs\.\w+", m.group(1)) if m else None
    return t.group(0) if t else ""


def msg_type(gz: str, topic: str) -> str:
    try:
        return published_type(_run([gz, "topic", "-i", "-t", topic], timeout=4))
    except (OSError, subprocess.TimeoutExpired):
        return ""


def classify(topic: str, mtype: str) -> tuple[str, list[str]] | None:
    m = SENSOR_TOPIC.match(topic)
    if not m or m.group("stream") not in INTERESTING_STREAMS:
        return None
    sensor = m.group("sensor").lower()
    stream = m.group("stream")
    if mtype == "gz.msgs.Image":
        if "thermal" in sensor or stream == "thermal":
            return "camera", ["thermal-camera"]
        if "depth" in sensor or stream == "depth_image":
            return "camera", ["depth-camera"]
        return "camera", ["rgb-camera"]
    if mtype in ("gz.msgs.LaserScan", "gz.msgs.PointCloudPacked"):
        if "depth" in sensor:
            return None  # a depth camera's point cloud, already listed via its image
        return "sensor", ["lidar"]
    return None


def classify_bare(topic: str, mtype: str) -> tuple[str, list[str]] | None:
    """Sensors whose model gives them a custom topic (PX4's OakD-Lite publishes
    depth on /depth_camera) instead of the /world/.../sensor/... path."""
    if mtype != "gz.msgs.Image" or topic.startswith("/world/"):
        return None
    name = topic.lower()
    if "depth" in name:
        return "camera", ["depth-camera"]
    if "thermal" in name:
        return "camera", ["thermal-camera"]
    return ("camera", ["rgb-camera"]) if re.search(r"camera|image|rgb", name) else None


def detect(gz_binary: str = "gz", timeout_s: float = 6.0) -> DetectorReport:
    t0 = time.monotonic()
    gz = shutil.which(gz_binary)
    if not gz:
        return DetectorReport("gazebo", ran=False, note="`gz` not on PATH (no Gazebo here)")
    try:
        topics = _run([gz, "topic", "-l"], timeout=timeout_s).split()
    except subprocess.TimeoutExpired:
        return DetectorReport("gazebo", ran=False, note="`gz topic -l` timed out (no world running?)",
                              elapsed_s=time.monotonic() - t0)
    except OSError as exc:
        return DetectorReport("gazebo", ran=False, note=f"gz failed: {exc}")
    worlds = sorted({m.group(1) for t in topics if (m := re.match(r"^/world/([^/]+)/", t))})
    if not worlds:
        return DetectorReport("gazebo", ran=True, note="no Gazebo world running",
                              elapsed_s=time.monotonic() - t0)
    devices: list[Device] = []
    for topic in sorted(topics):
        m = SENSOR_TOPIC.match(topic)
        if not m and not topic.startswith("/world/") and re.search(r"depth|thermal|camera|image|rgb", topic, re.I):
            mtype = msg_type(gz, topic)
            bare = classify_bare(topic, mtype)
            if bare:
                devices.append(Device(
                    id=f"gz:{topic.strip('/')}", kind=bare[0],
                    label=f"Gazebo {bare[1][0].replace('-', ' ')} on {topic}", capabilities=bare[1],
                    source="gazebo", confidence="confirmed", evidence=[f"topic {topic} publishes {mtype}"],
                    address={"gz_topic": topic, "msg_type": mtype}, simulated=True))
            continue
        if not m or m.group("stream") not in INTERESTING_STREAMS:
            continue
        mtype = msg_type(gz, topic)
        cls = classify(topic, mtype)
        if cls is None:
            continue
        kind, caps = cls
        model = m.group("sub") or m.group("model")
        devices.append(Device(
            id=f"gz:{model}/{m.group('link')}/{m.group('sensor')}",
            kind=kind,
            label=f"Gazebo {caps[0].replace('-', ' ')} '{m.group('sensor')}' on {model}",
            capabilities=caps, source="gazebo", confidence="confirmed",
            evidence=[f"topic {topic} publishes {mtype}"],
            address={"gz_topic": topic, "msg_type": mtype},
            details={"world": m.group("world"), "model": model}, simulated=True,
        ))
    report = DetectorReport("gazebo", ran=True, devices=devices,
                            note=f"world(s): {', '.join(worlds)}; {len(devices)} sensor stream(s)",
                            elapsed_s=time.monotonic() - t0)
    report.worlds = worlds  # type: ignore[attr-defined]
    return report
