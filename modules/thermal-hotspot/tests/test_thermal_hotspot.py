import json
import sys
from pathlib import Path

import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR.parent))
import _testutil as tu  # noqa: E402

from atlasfw.manifest import load_manifest  # noqa: E402


@pytest.fixture
def server(tmp_path, monkeypatch):
    fire = tu.offset(-4.0, 0.0)
    person = tu.offset(5.0, 5.0)
    world = tu.write_world(tmp_path, [
        {"id": "fire", "kind": "fire", "lat": fire[0], "lon": fire[1], "radius_m": 2.0},
        {"id": "p1", "kind": "person", "lat": person[0], "lon": person[1], "radius_m": 0.6},
    ])
    pose = tu.write_pose(tmp_path, rel_alt_m=25.0)
    for k, v in tu.sim_env(tmp_path, world, pose, "thermal-camera").items():
        monkeypatch.setenv(k, v)
    mod = tu.load_server(MODULE_DIR, "thermal_hotspot_server")
    mod._reset()
    yield mod
    mod._reset()


def test_manifest_valid():
    m = load_manifest(MODULE_DIR)
    assert m.binds == "thermal-camera" and set(m.tools) == {"capture_thermal", "find_hotspots"}


def test_capture_reports_temperatures(server):
    out = server.capture_thermal(save=True)
    assert out["ok"] is True and out["simulated"] is True and out["radiometric"] is True
    assert (out["width"], out["height"]) == (160, 120)
    assert 15.0 < out["min"] < 25.0
    assert out["max"] > 300.0                      # the fire
    assert Path(out["saved_path"]).is_file() and Path(out["preview_path"]).is_file()


def test_hotspots_find_fire_and_person_hottest_first(server):
    out = server.find_hotspots(threshold_c=30.0, min_area_px=1)
    assert out["ok"] is True, out
    assert out["count"] == 2
    fire, person = out["hotspots"]
    assert fire["max_c"] > 300.0
    assert 30.0 < person["max_c"] < 40.0
    # Fire is 4 m south: lower half of the image.
    assert fire["center_offset"][1] > 0.1


def test_threshold_above_everything_finds_nothing(server):
    out = server.find_hotspots(threshold_c=1000.0)
    assert out["ok"] is True and out["count"] == 0


def test_non_radiometric_camera_refuses_temperature_threshold(server, tmp_path, monkeypatch):
    frames = tmp_path / "frames_in"
    frames.mkdir()
    np.save(frames / "f0.npy", np.random.default_rng(0).integers(0, 255, (120, 160)).astype(np.uint8))
    device = {"id": "v4l2:/dev/video9", "kind": "camera", "label": "agc thermal",
              "capabilities": ["thermal-camera"], "source": "declared", "confidence": "declared",
              "address": {"image_dir": str(frames)}}
    monkeypatch.setenv("ATLASFW_MODE", "hardware")
    monkeypatch.setenv("ATLASFW_DEVICE", json.dumps(device))
    server._reset()
    cap = server.capture_thermal()
    assert cap["ok"] is True and cap["radiometric"] is False and cap["simulated"] is False
    out = server.find_hotspots(threshold_c=50.0)
    assert out["ok"] is False and out["code"] == "not_radiometric"


def test_raw_centikelvin_frames_convert(server, tmp_path, monkeypatch):
    frames = tmp_path / "raw_in"
    frames.mkdir()
    raw = np.full((60, 80), int((25.0 + 273.15) * 100), dtype=np.uint16)
    raw[10:14, 20:24] = int((80.0 + 273.15) * 100)
    np.save(frames / "f0.npy", raw)
    device = {"id": "usb:1e4e:0100", "kind": "camera", "label": "lepton",
              "capabilities": ["thermal-camera"], "source": "usb", "confidence": "confirmed",
              "address": {"image_dir": str(frames)}}
    monkeypatch.setenv("ATLASFW_MODE", "hardware")
    monkeypatch.setenv("ATLASFW_DEVICE", json.dumps(device))
    server._reset()
    out = server.find_hotspots(threshold_c=50.0)
    assert out["ok"] is True and out["count"] == 1
    assert abs(out["hotspots"][0]["max_c"] - 80.0) < 0.05
    assert out["hotspots"][0]["area_px"] == 16


def test_mcp_stdio_roundtrip(tmp_path):
    world = tu.write_world(tmp_path, [])
    pose = tu.write_pose(tmp_path)
    names, payload = tu.mcp_roundtrip(
        MODULE_DIR, tu.sim_env(tmp_path, world, pose, "thermal-camera"), ("capture_thermal", {}))
    assert names == ["capture_thermal", "find_hotspots"]
    assert payload["ok"] is True and payload["radiometric"] is True
