"""Tests for atlasfw.sensors and atlasfw.scaffold (no module processes)."""
from __future__ import annotations

import importlib.util
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from atlasfw.manifest import load_manifest
from atlasfw.sensors import components, detectors, hyperspectral as hs, thermal
from atlasfw.sensors.device import SensorContext, SensorError
from atlasfw.sensors.imageio import save_png
from atlasfw.sensors.sources import SimSource, open_source
from atlasfw.sim.world import Pose, write_pose

HOME = (47.397742, 8.545594)


# -- components ---------------------------------------------------------------
def test_labelling_fallback_matches_cv2_and_is_8_connected():
    rng = np.random.default_rng(3)
    mask = rng.random((60, 80)) > 0.7
    mask[5, 5] = mask[6, 6] = True          # diagonal neighbours: one component under 8-conn
    mask[4:8, 4:8] = False
    mask[5, 5] = mask[6, 6] = True
    lab_py, n_py = components._label_runs(mask)
    lab_auto, n_auto = components.label(mask)
    assert n_py == n_auto
    assert np.array_equal(lab_py, lab_auto)
    assert lab_py[5, 5] == lab_py[6, 6] != 0


def test_component_stats_and_center_offset():
    mask = np.zeros((10, 20), dtype=bool)
    mask[2:4, 15:19] = True
    labels, n = components.label(mask, use_cv2=False)
    (rec,) = components.component_stats(labels, n, values=np.arange(200).reshape(10, 20))
    assert rec["area_px"] == 8 and rec["bbox_px"] == [15, 2, 18, 3]
    assert rec["centroid_px"] == [16.5, 2.5]
    assert components.center_offset(9.5, 4.5, 20, 10) == [0.0, 0.0]


# -- thermal -------------------------------------------------------------------
def test_lepton_tlinear_conversion():
    raw = np.array([[29815, 37315]], dtype=np.uint16)       # 25 C, 100 C in centi-Kelvin
    temps, radiometric, _ = thermal.to_celsius(raw, "raw", kelvin_per_count=0.01, offset_c=0.0)
    assert radiometric and np.allclose(temps, [[25.0, 100.0]], atol=1e-3)


def test_implausible_raw_is_flagged_not_converted():
    raw = np.full((4, 4), 8000, dtype=np.uint16)            # AGC counts, not TLinear
    _, radiometric, note = thermal.to_celsius(raw, "raw", kelvin_per_count=0.01, offset_c=0.0)
    assert not radiometric and "implausible" in note


def test_find_hotspots_on_synthetic_frame():
    t = np.full((50, 60), 20.0, dtype=np.float32)
    t[10:13, 10:14] = 70.0                                   # 12 px
    t[40, 50] = 90.0                                         # 1 px: below min area
    t[30:35, 30:35] = 55.0                                   # 25 px
    spots = thermal.find_hotspots(t, threshold_c=50.0, min_area_px=4)
    assert [s["area_px"] for s in spots] == [12, 25]          # hottest first
    assert spots[0]["max_c"] == 70.0 and spots[1]["mean_c"] == 55.0


# -- hyperspectral -------------------------------------------------------------
@pytest.mark.parametrize("interleave", ["bsq", "bil", "bip"])
@pytest.mark.parametrize("dtype,byte_order", [(np.float32, 0), (np.uint16, 1), (np.int16, 0)])
def test_envi_roundtrip(tmp_path, interleave, dtype, byte_order):
    rng = np.random.default_rng(1)
    cube = (rng.random((5, 7, 9)) * 1000).astype(dtype)
    wl = np.linspace(450, 950, 9)
    hdr = hs.write_envi(tmp_path / f"c_{interleave}.hdr", cube, wl, interleave=interleave,
                        dtype=dtype, byte_order=byte_order)
    back, wl_back, header = hs.read_envi(hdr)
    assert back.shape == (5, 7, 9) and back.dtype == np.float32
    assert np.array_equal(back, cube.astype(np.float32))
    assert np.allclose(wl_back, wl, atol=0.01)
    assert header["interleave"] == interleave


def test_envi_header_micrometres_and_multiline(tmp_path):
    (tmp_path / "x.hdr").write_text(
        "ENVI\nsamples = 2\nlines = 1\nbands = 3\ndata type = 4\ninterleave = bip\n"
        "byte order = 0\nwavelength units = Micrometers\nwavelength = {0.5,\n 0.6,\n 0.7}\n"
        "reflectance scale factor = 10000\n", encoding="utf-8")
    np.array([1000, 2000, 3000, 4000, 5000, 6000], dtype="<f4").tofile(tmp_path / "x.img")
    cube, wl, _ = hs.read_envi(tmp_path / "x.hdr")
    assert np.allclose(wl, [500, 600, 700])
    assert np.allclose(cube[0, 1], [0.4, 0.5, 0.6])


def test_envi_missing_data_file_is_bad_frame(tmp_path):
    (tmp_path / "y.hdr").write_text("ENVI\nsamples = 1\nlines = 1\nbands = 1\n", encoding="utf-8")
    with pytest.raises(SensorError) as err:
        hs.read_envi(tmp_path / "y.hdr")
    assert err.value.code == "bad_frame"


def test_ndvi_and_ndwi_on_known_spectra():
    wl = hs.default_wavelengths(100)
    lib = hs.builtin_library(wl)
    cube = np.stack([lib["vegetation"], lib["soil"], lib["water"]])[None]   # 1 x 3 x B
    ndvi, used = hs.spectral_index(cube, wl, "ndvi")
    assert ndvi[0, 0] > 0.8 and 0.0 < ndvi[0, 1] < 0.25 and ndvi[0, 2] < 0.0
    ndwi, _ = hs.spectral_index(cube, wl, "ndwi")
    assert ndwi[0, 2] > 0.3 and ndwi[0, 0] < 0.0
    generic, used = hs.spectral_index(cube, wl, "nd:800:670")
    assert np.allclose(generic, ndvi)


def test_band_outside_sensor_range_is_band_unavailable():
    wl = np.linspace(400, 700, 30)
    with pytest.raises(SensorError) as err:
        hs.spectral_index(np.ones((1, 1, 30)), wl, "ndvi")
    assert err.value.code == "band_unavailable"


def test_builtin_library_materials_are_separable():
    wl = hs.default_wavelengths(100)
    lib = hs.builtin_library(wl)
    cube = np.stack([lib[n] * 0.7 for n in lib])[None]       # brightness change must not matter
    labels, angles, names = hs.sam_classify(cube, lib, max_angle_rad=0.10)
    assert [names[i] for i in labels[0]] == list(lib)
    assert float(angles.max()) < 1e-3


def test_user_library_csv_and_json(tmp_path):
    (tmp_path / "lib.csv").write_text("wavelength_nm,a,b\n400,0.1,0.5\n1000,0.5,0.1\n", encoding="utf-8")
    (tmp_path / "lib.json").write_text(json.dumps(
        {"wavelengths": [400, 1000], "materials": {"a": [0.1, 0.5], "b": [0.5, 0.1]}}), encoding="utf-8")
    wl = np.array([400.0, 700.0, 1000.0])
    for name in ("lib.csv", "lib.json"):
        lib = hs.load_library(tmp_path / name, wl)
        assert np.allclose(lib["a"], [0.1, 0.3, 0.5]) and np.allclose(lib["b"], [0.5, 0.3, 0.1])


# -- device context and sources ------------------------------------------------
def test_context_defaults_and_errors(tmp_path):
    ctx = SensorContext.from_env("thermal-camera", {"ATLASFW_RUN_DIR": str(tmp_path)})
    assert ctx.mode == "sim" and ctx.simulated and ctx.device_id == "sim:thermal-camera"
    with pytest.raises(SensorError) as err:
        SensorContext.from_env("x", {"ATLASFW_MODE": "hardware"})
    assert err.value.code == "no_device"
    with pytest.raises(SensorError) as err:
        SensorContext.from_env("x", {"ATLASFW_DEVICE": "{not json"})
    assert err.value.code == "bad_device"
    gz = json.dumps({"id": "gz:cam", "address": {"gz_topic": "/x"}, "simulated": False})
    assert SensorContext.from_env("x", {"ATLASFW_MODE": "hardware", "ATLASFW_DEVICE": gz}).simulated


def test_unreadable_address_is_no_source(tmp_path):
    dev = json.dumps({"id": "mavlink:1:100", "address": {"mavlink": "udp://:14540", "compid": 100}})
    ctx = SensorContext.from_env("rgb-camera", {"ATLASFW_MODE": "hardware", "ATLASFW_DEVICE": dev})
    with pytest.raises(SensorError) as err:
        open_source(ctx, "rgb")
    assert err.value.code == "no_source"


def test_sim_source_follows_pose(tmp_path):
    world = tmp_path / "w.json"
    world.write_text(json.dumps({"targets": [
        {"id": "fire", "kind": "fire", "lat": HOME[0], "lon": HOME[1], "radius_m": 2}]}), encoding="utf-8")
    pose = tmp_path / "pose.json"
    src = SimSource("thermal", "t", str(world), str(pose))
    write_pose(pose, Pose(lat=HOME[0], lon=HOME[1], rel_alt_m=20.0))
    assert src.read().image.max() > 300
    write_pose(pose, Pose(lat=HOME[0] + 0.01, lon=HOME[1], rel_alt_m=20.0))  # ~1.1 km away
    assert src.read().image.max() < 22
    # Deterministic: same pose and frame index -> same pixels.
    a = SimSource("rgb", "r", str(world), str(pose), seed=5).read().image
    b = SimSource("rgb", "r", str(world), str(pose), seed=5).read().image
    assert np.array_equal(a, b)


def test_image_dir_rgb_npy(tmp_path):
    d = tmp_path / "imgs"
    d.mkdir()
    np.save(d / "a.npy", np.zeros((10, 12, 3), dtype=np.uint8))
    dev = json.dumps({"id": "declared:cam", "address": {"image_dir": str(d)}})
    ctx = SensorContext.from_env("rgb-camera", {"ATLASFW_MODE": "hardware", "ATLASFW_DEVICE": dev})
    frame = open_source(ctx, "rgb").read()
    assert frame.image.shape == (10, 12, 3) and not frame.simulated


# -- detectors -------------------------------------------------------------------
def test_numpy_hsv_matches_opencv():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
    # Exercise the numpy path explicitly by hiding cv2.
    import builtins
    real_import = builtins.__import__

    def no_cv2(name, *a, **k):
        if name == "cv2":
            raise ImportError
        return real_import(name, *a, **k)

    builtins.__import__ = no_cv2
    try:
        ours = detectors.bgr_to_hsv(img)
    finally:
        builtins.__import__ = real_import
    ref = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dh = np.abs(ours[..., 0].astype(int) - ref[..., 0].astype(int))
    dh = np.minimum(dh, 180 - dh)
    assert dh.max() <= 1
    assert np.abs(ours[..., 1:].astype(int) - ref[..., 1:].astype(int)).max() <= 1


def test_color_detector_on_rendered_frame(tmp_path):
    world = tmp_path / "w.json"
    m_per_deg_lon = 111_320.0 * np.cos(np.radians(HOME[0]))
    world.write_text(json.dumps({"targets": [
        {"id": "pad", "kind": "marker", "lat": HOME[0], "lon": HOME[1] - 4 / m_per_deg_lon,
         "radius_m": 1.5, "color": "orange"},
        {"id": "tarp", "kind": "plastic", "lat": HOME[0], "lon": HOME[1] + 4 / m_per_deg_lon,
         "radius_m": 1.5, "color": "blue"},
    ]}), encoding="utf-8")
    pose = tmp_path / "pose.json"
    write_pose(pose, Pose(lat=HOME[0], lon=HOME[1], rel_alt_m=15.0))
    img = SimSource("rgb", "r", str(world), str(pose)).read().image
    dets = detectors.ColorDetector().detect(img)
    labels = sorted(d.label for d in dets)
    assert labels == ["blue", "orange"]
    by = {d.label: d for d in dets}
    assert by["orange"].center_offset[0] < -0.1 < 0.1 < by["blue"].center_offset[0]
    assert all(d.confidence > 0.6 for d in dets)                # discs fill ~0.78 of their box


def test_build_detector_selection(tmp_path):
    assert isinstance(detectors.build_detector({}), detectors.ColorDetector)
    with pytest.raises(detectors.DetectorUnavailable):
        detectors.build_detector({"ATLASFW_DETECTOR": "onnx"})
    with pytest.raises(detectors.DetectorUnavailable):
        detectors.build_detector({"ATLASFW_MODEL_PATH": str(tmp_path / "missing.onnx")})
    with pytest.raises(detectors.DetectorUnavailable):
        detectors.build_detector({"ATLASFW_DETECTOR": "magic"})


def test_nms_and_decode_layouts():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], dtype=np.float32)
    assert detectors.nms(boxes, np.array([0.9, 0.8, 0.7])) == [0, 2]
    v8 = np.zeros((1, 6, 2), dtype=np.float32)                 # 4 + 2 classes, 2 candidates
    v8[0, :, 0] = [10, 10, 4, 4, 0.9, 0.1]
    v8[0, :, 1] = [30, 30, 4, 4, 0.2, 0.6]
    b, s, c = detectors.decode_yolo(v8, 2)
    assert list(c) == [0, 1] and np.allclose(s, [0.9, 0.6]) and np.allclose(b[0], [8, 8, 12, 12])
    v5 = np.array([[[10, 10, 4, 4, 0.5, 0.8, 0.2]]], dtype=np.float32)
    b, s, c = detectors.decode_yolo(v5, 2)
    assert c[0] == 0 and np.isclose(s[0], 0.4)
    e2e = np.array([[[1, 2, 3, 4, 0.95, 7]]], dtype=np.float32)
    b, s, c = detectors.decode_yolo(e2e, 80)
    assert c[0] == 7 and np.allclose(b[0], [1, 2, 3, 4])


def test_onnx_detector_end_to_end(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    const = np.zeros((1, 6, 3), dtype=np.float32)
    const[0, :, 0] = [20, 20, 10, 10, 0.9, 0.1]      # person
    const[0, :, 1] = [21, 20, 10, 10, 0.8, 0.1]      # duplicate person -> suppressed
    const[0, :, 2] = [45, 40, 8, 12, 0.1, 0.7]       # car
    nodes = [
        helper.make_node("Constant", [], ["c"], value=helper.make_tensor(
            "cv", TensorProto.FLOAT, const.shape, const.ravel().tolist())),
        helper.make_node("ReduceMean", ["images"], ["m"], keepdims=0),
        helper.make_node("Constant", [], ["zero"], value=helper.make_tensor("z", TensorProto.FLOAT, [], [0.0])),
        helper.make_node("Mul", ["m", "zero"], ["mz"]),
        helper.make_node("Add", ["c", "mz"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes, "tiny_yolo",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 6, 3])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    helper.set_model_props(model, {"names": "{0: 'person', 1: 'car'}"})
    path = tmp_path / "tiny.onnx"
    onnx.save(model, str(path))

    det = detectors.build_detector({"ATLASFW_MODEL_PATH": str(path)})
    assert isinstance(det, detectors.OnnxDetector) and det.names == ["person", "car"]
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    found = det.detect(img, min_confidence=0.25)
    assert [d.label for d in found] == ["person", "car"]
    assert np.allclose(found[0].box_norm, [15 / 64, 15 / 64, 25 / 64, 25 / 64], atol=1e-4)
    assert [d.label for d in det.detect(img, classes=["car"])] == ["car"]


# -- image io ----------------------------------------------------------------------
def test_pure_python_png_is_valid(tmp_path, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_cv2(name, *a, **k):
        if name == "cv2":
            raise ImportError
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_cv2)
    img = np.zeros((3, 4, 3), dtype=np.uint8)
    img[..., 2] = 255                                         # pure red in BGR
    data = save_png(tmp_path / "x.png", img).read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    ihdr_len = struct.unpack(">I", data[8:12])[0]
    w, h = struct.unpack(">II", data[16:24])
    assert (ihdr_len, w, h) == (13, 4, 3)
    idat_start = data.index(b"IDAT") + 4
    idat_len = struct.unpack(">I", data[idat_start - 8:idat_start - 4])[0]
    raw = zlib.decompress(data[idat_start:idat_start + idat_len])
    assert raw[:4] == b"\x00\xff\x00\x00"                     # filter byte, then R=255 G=0 B=0


# -- scaffold ------------------------------------------------------------------------
def _load_server(path: Path, alias: str):
    spec = importlib.util.spec_from_file_location(alias, path / "server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scaffold_creates_valid_module(tmp_path, monkeypatch):
    from atlasfw.scaffold import new_module

    path = new_module("crack-finder", tmp_path, binds="rgb-camera", model_format="onnx")
    m = load_manifest(path)
    assert m.name == "crack-finder" and m.binds == "rgb-camera"
    assert m.hardware_required == ("rgb-camera",) and m.tools == ("predict",)
    assert (path / "tests" / "test_module.py").is_file() and (path / "model").is_dir()
    assert "{{" not in (path / "server.py").read_text(encoding="utf-8")

    monkeypatch.setenv("ATLASFW_MODE", "sim")
    monkeypatch.delenv("ATLASFW_DEVICE", raising=False)
    monkeypatch.delenv("ATLASFW_MODEL_PATH", raising=False)
    server = _load_server(path, "crack_finder_server")
    out = server.predict()
    assert out["ok"] is False and out["code"] == "model_unavailable"

    with pytest.raises(FileExistsError):
        new_module("crack-finder", tmp_path)


def test_scaffold_unbound_custom_module_in_hardware_mode(tmp_path, monkeypatch):
    from atlasfw.scaffold import new_module

    path = new_module("planner-model", tmp_path, kind="model", model_format="custom")
    assert load_manifest(path).hardware_required == ()
    monkeypatch.setenv("ATLASFW_MODE", "hardware")
    monkeypatch.delenv("ATLASFW_DEVICE", raising=False)
    server = _load_server(path, "planner_model_server")
    out = server.predict()
    assert out["ok"] is False and out["code"] == "not_implemented"


def test_scaffold_rejects_bad_arguments(tmp_path):
    from atlasfw.scaffold import new_module

    with pytest.raises(ValueError):
        new_module("arm-driver", tmp_path, kind="actuator")
    with pytest.raises(ValueError):
        new_module("bad.name", tmp_path)
    with pytest.raises(ValueError):
        new_module("x", tmp_path, model_format="tflite")
    with pytest.raises(ValueError):
        new_module("y", tmp_path, binds="lidar")
    assert not any(tmp_path.iterdir())


# -- example worlds -------------------------------------------------------------------
@pytest.mark.parametrize("name", ["search_and_rescue.yaml", "crop_survey.yaml"])
def test_example_worlds_load_and_stay_near_home(name):
    from atlasfw.geo import haversine_m
    from atlasfw.sim.world import SimWorld

    world = SimWorld.load(Path(__file__).resolve().parents[1] / "examples" / "worlds" / name)
    assert world.targets
    for t in world.targets:
        assert haversine_m(world.home_lat, world.home_lon, t.lat, t.lon) + t.radius_m <= 150.0, t.id


def test_color_detector_ignores_background_regions():
    import numpy as np
    from atlasfw.sensors.detectors import ColorDetector

    img = np.full((120, 160, 3), 235, np.uint8)          # pale ground filling the frame
    img[50:60, 70:80] = (0, 140, 255)                    # a small orange marker
    labels = [d.label for d in ColorDetector().detect(img)]
    assert labels == ["orange"]                          # the ground is not a "white" object
    assert "white" in [d.label for d in ColorDetector(max_area_frac=1.0).detect(img)]
