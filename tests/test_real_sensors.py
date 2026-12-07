"""Real sensors next to a simulated vehicle.

Covers the Windows camera detector (a PnP query, nothing opened), the rule
that a live camera is real in every mode, the system prompt in that mixed
setup, the binder, and the scripted pad-watch policy, plus one end-to-end run
through real module processes with a recorded video standing in for a camera.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from atlasfw.agent.prompts import build_system_prompt
from atlasfw.config import Config
from atlasfw.demo import pad_watch_policy
from atlasfw.detect import usb
from atlasfw.inventory import Device, HardwareInventory
from atlasfw.manifest import discover_manifests
from atlasfw.resources import MODULES_DIR
from atlasfw.runtime.binder import plan
from atlasfw.sensors.device import SensorContext

PNP = [
    {"Name": "Integrated Camera", "PNPDeviceID": "USB\\VID_04F2&PID_B7B9&MI_00\\6&261941B5&2&0000",
     "Status": "OK", "PNPClass": "Camera", "Manufacturer": "SunplusIT"},
    {"Name": "Integrated IR Camera", "PNPDeviceID": "USB\\VID_04F2&PID_B7BA&MI_02\\6&1&0002",
     "Status": "OK", "PNPClass": "Camera", "Manufacturer": "SunplusIT"},
    {"Name": "PureThermal (fw:v1.3.0)", "PNPDeviceID": "USB\\VID_1E4E&PID_0100&MI_00\\7&2&0000",
     "Status": "OK", "PNPClass": "Image", "Manufacturer": "GroupGets"},
    {"Name": "FLIR camera", "PNPDeviceID": "USB\\VID_AAAA&PID_0001\\1", "Status": "OK",
     "PNPClass": "Camera", "Manufacturer": ""},
    {"Name": "USB Video Device", "PNPDeviceID": "USB\\VID_BBBB&PID_0002\\1", "Status": "Error",
     "PNPClass": "Camera", "Manufacturer": ""},
]


# -- Windows detector ----------------------------------------------------------
def test_windows_pnp_classification_and_indices():
    devs = {d.label: d for d in usb.parse_windows_pnp(json.dumps(PNP))}
    cam = devs["Integrated Camera"]
    assert cam.id == "win:04f2:b7b9" and cam.capabilities == ["rgb-camera"]
    assert cam.confidence == "inferred" and cam.address == {"opencv_index": 0}
    assert not cam.simulated and cam.is_live_sensor
    assert any("does not open the camera" in e for e in cam.evidence)

    ir = devs["Integrated IR Camera"]
    assert ir.capabilities == ["nir-camera"] and ir.address == {}      # no colour model binds to it

    lepton = devs["FLIR Lepton on PureThermal board"]                   # known VID:PID
    assert lepton.confidence == "confirmed" and "radiometric-thermal" in lepton.capabilities
    assert lepton.address == {"opencv_index": 1}

    flir = devs["FLIR camera"]                                          # "FLIR" is not "IR camera"
    assert flir.capabilities == ["thermal-camera"] and flir.address == {"opencv_index": 2}

    broken = devs["USB Video Device"]
    assert broken.capabilities == [] and broken.address == {}


def test_windows_pnp_single_object_and_empty():
    one = usb.parse_windows_pnp(json.dumps(PNP[0]))                     # ConvertTo-Json: one item -> object
    assert [d.id for d in one] == ["win:04f2:b7b9"]
    assert usb.parse_windows_pnp("") == [] and usb.parse_windows_pnp("  \n") == []


def test_detect_uses_pnp_on_windows_and_survives_failure(tmp_path):
    rep = usb.detect(tmp_path / "nosys", tmp_path, windows=True, pnp_runner=lambda q: json.dumps(PNP[:1]))
    assert rep.ran and [d.id for d in rep.devices] == ["win:04f2:b7b9"] and "not opened" in rep.note

    def broken(query):
        raise RuntimeError("WMI unavailable")

    rep = usb.detect(tmp_path / "nosys", tmp_path, windows=True, pnp_runner=broken)
    assert rep.ran and rep.devices == [] and "failed" in rep.note
    assert usb.detect(tmp_path / "nosys", tmp_path, windows=False).ran is False


# -- what counts as real -------------------------------------------------------
def _ctx(mode: str, device: Device | None) -> SensorContext:
    env = {"ATLASFW_MODE": mode, "ATLASFW_DEVICE": json.dumps(device.to_dict() if device else {})}
    return SensorContext.from_env("rgb-camera", env)


WEBCAM = Device("win:04f2:b7b9", "camera", "Integrated Camera", ["rgb-camera"], "usb", "inferred",
                address={"opencv_index": 0})
SIMCAM = Device("sim:rgb-camera", "camera", "simulated RGB camera", ["rgb-camera"], "sim", "confirmed",
                address={"sim": "rgb-camera"}, simulated=True)
VEH = Device("sim:vehicle", "vehicle", "kinematic multirotor (simulated)",
             ["kinematic-sim", "multirotor", "gnss", "imu"], "sim", "confirmed", simulated=True)


def test_a_live_camera_is_real_in_sim_mode():
    assert _ctx("sim", WEBCAM).simulated is False
    assert _ctx("hardware", WEBCAM).simulated is False
    assert _ctx("sim", SIMCAM).simulated is True
    flagged = Device(**{**WEBCAM.to_dict(), "simulated": True})        # e.g. a Gazebo stream URL
    assert _ctx("sim", flagged).simulated is True
    recorded = Device("declared:rec", "camera", "recorded", ["rgb-camera"], "declared", "declared",
                      address={"image_dir": "/data"})
    assert _ctx("sim", recorded).simulated is True                      # recorded data is not live


def _inv(mode: str, *devices: Device) -> HardwareInventory:
    inv = HardwareInventory(mode=mode)
    for d in devices:
        inv.add(d)
    return inv


def test_prompt_names_real_sensors_when_the_vehicle_is_simulated():
    text = build_system_prompt(_inv("sim", VEH, WEBCAM))
    assert "VEHICLE is SIMULATED" in text and "win:04f2:b7b9 (Integrated Camera)" in text
    assert "This is a SIMULATION: sensor data is simulated" not in text
    pure = build_system_prompt(_inv("sim", VEH, SIMCAM))
    assert "This is a SIMULATION: sensor data is simulated" in pure and "REAL" not in pure


def test_binder_real_camera_with_simulated_vehicle():
    manifests, _ = discover_manifests(MODULES_DIR)
    p = plan(_inv("sim", VEH, WEBCAM), manifests)
    bound = {b.instance: (b.device.id if b.device else None) for b in p.bindings}
    assert bound["rgb-detector"] == "win:04f2:b7b9" and bound["px4-multicopter"] == "sim:vehicle"
    # The same camera in hardware mode: perception binds, vehicle control never does.
    hw = plan(_inv("hardware", WEBCAM), manifests)
    names = [b.instance for b in hw.bindings]
    assert "rgb-detector" in names and not any(b.manifest.is_actuating for b in hw.bindings)


# -- the scripted pad-watch policy ---------------------------------------------
TOOLS = [SimpleNamespace(name=n) for n in (
    "px4_multicopter__get_telemetry", "px4_multicopter__arm", "px4_multicopter__takeoff",
    "px4_multicopter__goto", "px4_multicopter__hold", "px4_multicopter__land", "px4_multicopter__rtl",
    "rgb_detector__detect_objects")]
TELEMETRY = {"ok": True, "home": {"latitude": 47.0, "longitude": 8.0}}


def _look(n_person: int, **extra) -> dict:
    dets = [{"label": "person", "confidence": 0.9}] * n_person
    return {"ok": True, "device_id": "win:04f2:b7b9", "simulated": False, "model": "yolo11n.pt",
            "detections": dets, "count": n_person, **extra}


def _drive(looks: list[dict], takeoff: dict | None = None, checks: int = 5) -> tuple[list[str], dict]:
    """Run the policy against canned replies. -> (tool names called in order, task_complete args)."""
    policy = pad_watch_policy("person", altitude_m=10, leg_m=30, checks=checks, interval_s=0,
                              clock=lambda: 0.0, sleep=lambda s: asyncio.sleep(0))
    replies = {"get_telemetry": TELEMETRY, "arm": {"ok": True},
               "takeoff": takeoff or {"ok": True}, "goto": {"ok": True}, "hold": {"ok": True},
               "land": {"ok": True}, "rtl": {"ok": True}}
    looks = list(looks)
    messages: list[dict] = [{"role": "user", "content": "task"}]
    called: list[str] = []
    for _ in range(40):
        resp = asyncio.run(policy(messages, TOOLS))
        for c in resp.tool_calls:
            verb = c.name.split("__")[-1]
            called.append(verb)
            if verb == "task_complete":
                return called, c.arguments
            out = looks.pop(0) if verb == "detect_objects" else replies[verb]
            messages.append({"role": "tool", "name": c.name, "content": json.dumps(out)})
    raise AssertionError("policy did not finish")


def test_pad_watch_waits_for_a_clear_pad_and_holds_before_landing():
    called, done = _drive([_look(1), _look(1), _look(0), _look(1), _look(0)])
    assert called.index("takeoff") > called.index("detect_objects")
    assert called.count("detect_objects") == 5 and "hold" in called and called[-2] == "rtl"
    assert done["outcome"] == "success" and "held for 1 look" in done["summary"]


def test_pad_watch_never_flies_when_it_cannot_tell():
    called, done = _drive([_look(0, unrecognised_classes=["person"])])
    assert "arm" not in called and done["outcome"] == "aborted" and "cannot recognise" in done["summary"]
    called, done = _drive([{**_look(0), "simulated": True}])
    assert "arm" not in called and "needs a real camera" in done["summary"]
    called, done = _drive([{"ok": False, "code": "no_frame", "error": "camera returned no frame"}])
    assert "arm" not in called and done["outcome"] == "aborted"
    called, done = _drive([_look(1)] * 3, checks=3)
    assert "arm" not in called and "all 3 looks" in done["summary"]


def test_pad_watch_treats_a_blind_camera_as_unknown():
    blind = _look(0, frame_check={"usable": False, "issues": ["frozen: byte-identical"]})
    called, done = _drive([blind])
    assert "arm" not in called and done["outcome"] == "aborted" and "usable picture" in done["summary"]


def test_live_frame_check_flags_frozen_and_blank_frames():
    from atlasfw.sensors.sources import live_frame_check

    rng = np.random.default_rng(1)
    scene = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
    ok, digest = live_frame_check(scene, None)
    assert ok["usable"] and ok["issues"] == []
    again, _ = live_frame_check(scene.copy(), digest)
    assert not again["usable"] and again["issues"][0].startswith("frozen")
    shutter = np.full((48, 64, 3), 137, np.uint8)
    shutter[20:24, 30:34] = 235                     # a small icon on grey, like a closed shutter
    blank, _ = live_frame_check(shutter, None)
    assert not blank["usable"] and "nearly uniform" in blank["issues"][0]


def test_opencv_source_reports_a_frozen_feed_on_the_first_read(monkeypatch):
    from atlasfw.sensors import sources

    frozen = np.full((48, 64, 3), 137, np.uint8)
    frozen[::7, ::5] = 30                           # contrast enough; only the repetition is wrong

    class FakeCap:
        def isOpened(self):
            return True

        def read(self):
            return True, frozen.copy()

        def set(self, *a):
            return True

        def release(self):
            pass

    fake_cv2 = SimpleNamespace(VideoCapture=lambda *a: FakeCap(), CAP_V4L2=200,
                               CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4)
    monkeypatch.setattr(sources, "_cv2", lambda: fake_cv2)
    src = sources.OpenCVSource("rgb", "cam", 0)
    check = src.read().describe()["frame_check"]
    assert check["usable"] is False and check["issues"][0].startswith("frozen")


def test_pad_watch_reports_a_refused_takeoff_and_lands_away_when_blocked():
    refused = {"ok": False, "denied_by": "safety_kernel", "code": "alt_max_exceeded", "reason": "above 60 m"}
    called, done = _drive([_look(0)], takeoff=refused)
    assert done["outcome"] == "failure" and "above 60 m" in done["summary"] and "goto" not in called
    called, done = _drive([_look(0)] + [_look(1)] * 3, checks=3)
    assert called[-2] == "land" and "rtl" not in called and done["outcome"] == "partial"


# -- end to end: real module processes, a video file as the live camera --------
def test_real_camera_gates_simulated_flight_end_to_end(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from atlasfw.firmware import Firmware
    from atlasfw.providers import ScriptedProvider

    video = tmp_path / "pad.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (64, 48))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write MJPG")
    rng = np.random.default_rng(0)
    for i in range(30):
        # Grey noise, as a live sensor has: never frozen, never uniform, never red.
        frame = np.repeat(rng.integers(40, 200, (48, 64, 1), dtype=np.uint8), 3, axis=2)
        if i < 3:   # red object for the first two looks (the first read also takes frame 0 to compare)
            frame[16:32, 24:40] = (0, 0, 230)
        writer.write(frame)
    writer.release()

    cfg = Config.load(None, {
        "mode": "sim", "run_dir": str(tmp_path / "runs"),
        "detect": {"mavlink": False, "usb": False, "gazebo": False, "compute": False},
        "sim": {"vehicle": "multirotor", "sensors": []},
        "hardware": [{"id": "padcam", "label": "pad camera (recorded stream)",
                      "capabilities": ["rgb-camera"], "address": {"stream_url": str(video)}}],
    })
    provider = ScriptedProvider(pad_watch_policy("red", altitude_m=10, leg_m=30, checks=5, interval_s=0))

    async def go():
        async with Firmware(cfg, provider) as fw:
            assert "rgb-detector" in fw.report.attached and "px4-multicopter" in fw.report.attached
            return await fw.run_task("pad watch")

    result = asyncio.run(go())
    assert result.outcome == "success", result.summary
    looks = [f for f in result.findings if f.get("phase")]
    assert [f["count"] for f in looks[:3]] == [1, 1, 0]            # waited for the pad to clear
    assert all(f["simulated"] is False for f in looks)             # a live source, so real
    assert all(f["frame_usable"] is True for f in looks)
    assert result.safety_denials == 0
