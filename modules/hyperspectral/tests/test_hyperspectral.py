import json
import sys
from pathlib import Path

import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR.parent))
import _testutil as tu  # noqa: E402

from atlasfw.manifest import load_manifest  # noqa: E402
from atlasfw.sensors import hyperspectral as hs  # noqa: E402


@pytest.fixture
def server(tmp_path, monkeypatch):
    world = tu.write_world(tmp_path, [
        {"id": "field", "kind": "vegetation", "lat": tu.HOME[0], "lon": tu.HOME[1], "radius_m": 6.0},
        {"id": "pond", "kind": "water", "lat": tu.offset(-8, 8)[0], "lon": tu.offset(-8, 8)[1],
         "radius_m": 3.0},
    ])
    pose = tu.write_pose(tmp_path, rel_alt_m=30.0)
    for k, v in tu.sim_env(tmp_path, world, pose, "hyperspectral-camera").items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("ATLASFW_SPECTRAL_LIBRARY", raising=False)
    mod = tu.load_server(MODULE_DIR, "hyperspectral_server")
    mod._reset()
    yield mod
    mod._reset()


def test_manifest_valid():
    m = load_manifest(MODULE_DIR)
    assert m.binds == "hyperspectral-camera"
    assert set(m.tools) == {"capture_cube", "spectral_index", "classify_materials"}


def test_capture_cube_metadata(server):
    out = server.capture_cube(save=True)
    assert out["ok"] is True and out["simulated"] is True
    assert out["bands"] == 100 and out["wavelength_range_nm"] == [400.0, 1000.0]
    cube, wl, _ = hs.read_envi(out["saved_path"])
    assert cube.shape == (64, 64, 100) and len(wl) == 100


def test_ndvi_sees_vegetation(server):
    out = server.spectral_index("ndvi", threshold=0.6)
    assert out["ok"] is True, out
    assert out["max"] > 0.8 and out["min"] < 0.0           # vegetation and water both in view
    assert 0.0 < out["fraction_above"] < 1.0
    assert abs(out["bands_used_nm"]["a_nm"] - 800) < 4 and abs(out["bands_used_nm"]["b_nm"] - 670) < 4


def test_bad_index_is_bad_args(server):
    out = server.spectral_index("evi2")
    assert out["ok"] is False and out["code"] == "bad_args"


def test_classify_materials(server):
    out = server.classify_materials()
    assert out["ok"] is True and out["library"] == "builtin-synthetic" and out["library_is_synthetic"]
    found = {m["material"]: m["fraction"] for m in out["materials"]}
    assert {"vegetation", "soil", "water"} <= set(found)
    assert found["soil"] > found["vegetation"] > found["water"]


def test_envi_dir_device_in_hardware_mode(server, tmp_path, monkeypatch):
    wl = hs.default_wavelengths(50)
    cube = np.stack([np.tile(hs.material_spectrum("vegetation", wl), (8, 1))] * 6)
    d = tmp_path / "envi"
    hs.write_envi(d / "scan_0001.hdr", cube, wl, interleave="bil")
    device = {"id": "declared:hsi0", "kind": "camera", "label": "push-broom HSI",
              "capabilities": ["hyperspectral-camera"], "source": "declared", "confidence": "declared",
              "address": {"envi_dir": str(d)}}
    monkeypatch.setenv("ATLASFW_MODE", "hardware")
    monkeypatch.setenv("ATLASFW_DEVICE", json.dumps(device))
    server._reset()
    out = server.classify_materials()
    assert out["ok"] is True and out["simulated"] is False
    assert out["materials"][0]["material"] == "vegetation" and out["materials"][0]["fraction"] == 1.0


def test_mcp_stdio_roundtrip(tmp_path):
    world = tu.write_world(tmp_path, [])
    pose = tu.write_pose(tmp_path)
    names, payload = tu.mcp_roundtrip(
        MODULE_DIR, tu.sim_env(tmp_path, world, pose, "hyperspectral-camera"),
        ("spectral_index", {"index": "ndvi"}))
    assert names == ["capture_cube", "classify_materials", "spectral_index"]
    assert payload["ok"] is True and payload["index"] == "ndvi"
