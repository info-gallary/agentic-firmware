import os
import sys
from pathlib import Path

import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR.parent))
import _testutil as tu  # noqa: E402

from atlasfw.manifest import load_manifest  # noqa: E402


@pytest.fixture
def server(tmp_path, monkeypatch):
    lat, lon = tu.offset(2.0, 3.0)
    world = tu.write_world(tmp_path, [
        {"id": "pad", "kind": "marker", "lat": lat, "lon": lon, "radius_m": 1.5, "color": "orange"},
    ])
    pose = tu.write_pose(tmp_path, rel_alt_m=20.0)
    env = tu.sim_env(tmp_path, world, pose, "rgb-camera")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    for k in ("ATLASFW_DETECTOR", "ATLASFW_MODEL_PATH"):
        monkeypatch.delenv(k, raising=False)
    mod = tu.load_server(MODULE_DIR, "rgb_detector_server")
    mod._reset()
    yield mod
    mod._reset()


def test_manifest_valid():
    m = load_manifest(MODULE_DIR)
    assert m.binds == "rgb-camera" and m.kind == "perception" and not m.is_actuating
    assert set(m.tools) == {"capture_frame", "detect_objects"}


def test_capture_frame_returns_metadata_and_saved_path(server):
    out = server.capture_frame()
    assert out["ok"] is True
    assert out["simulated"] is True and out["device_id"] == "sim:rgb-camera-0"
    assert (out["width"], out["height"]) == (640, 480)
    assert Path(out["saved_path"]).is_file()
    assert "image" not in out and "pixels" not in out


def test_detect_finds_orange_marker_where_it_is(server):
    out = server.detect_objects(classes=["orange"])
    assert out["ok"] is True, out
    assert out["detector"] == "color" and out["confidence_kind"] == "segmentation_fill_ratio"
    assert out["count"] == 1
    det = out["detections"][0]
    assert det["label"] == "orange"
    # Marker is 2 m north (image up => negative y) and 3 m east (right => positive x).
    ox, oy = det["center_offset"]
    assert ox > 0.1 and oy < -0.05


def test_detect_reports_nothing_on_empty_ground(server, tmp_path, monkeypatch):
    pose = tu.write_pose(tmp_path, rel_alt_m=20.0, north_m=120.0)
    monkeypatch.setenv("ATLASFW_SIM_POSE", str(pose))
    server._reset()
    out = server.detect_objects()
    assert out["ok"] is True and out["count"] == 0


def test_unknown_class_is_reported_not_guessed(server):
    out = server.detect_objects(classes=["person"])
    assert out["ok"] is True and out["count"] == 0
    assert out["unrecognised_classes"] == ["person"]


def test_missing_model_is_model_unavailable(server, monkeypatch):
    monkeypatch.setenv("ATLASFW_DETECTOR", "onnx")
    server._reset()
    out = server.detect_objects()
    assert out["ok"] is False and out["code"] == "model_unavailable"


def test_hardware_mode_without_device_refuses(server, monkeypatch):
    monkeypatch.setenv("ATLASFW_MODE", "hardware")
    monkeypatch.delenv("ATLASFW_DEVICE")
    server._reset()
    out = server.capture_frame()
    assert out["ok"] is False and out["code"] == "no_device"


def test_mcp_stdio_roundtrip(tmp_path):
    world = tu.write_world(tmp_path, [])
    pose = tu.write_pose(tmp_path)
    env = tu.sim_env(tmp_path, world, pose, "rgb-camera")
    env.pop("ATLASFW_DETECTOR", None)
    names, payload = tu.mcp_roundtrip(MODULE_DIR, {**env, "ATLASFW_DETECTOR": "color"},
                                      ("detect_objects", {}))
    assert names == ["capture_frame", "detect_objects"]
    assert payload["ok"] is True and payload["simulated"] is True
