"""Gazebo camera frames through the `gz` CLI fallback (no Gazebo needed: the CLI is faked)."""
from __future__ import annotations

import base64
import json
import subprocess
import sys

import numpy as np
import pytest

from atlasfw.sensors.sources import GazeboSource
from atlasfw.sim import gz_frames


def _fake_cli(monkeypatch, msg: dict) -> None:
    monkeypatch.setattr(gz_frames.shutil, "which", lambda name: "/usr/bin/gz")

    def run(args, **kw):
        assert args[1:4] == ["topic", "-e", "-n"] and "--json-output" in args
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(msg) + "\n", stderr="")
    monkeypatch.setattr(gz_frames.subprocess, "run", run)


def _no_bindings(monkeypatch):
    for name in ("gz.transport13", "gz.transport14", "gz.msgs10.image_pb2", "gz.msgs11.image_pb2"):
        monkeypatch.setitem(sys.modules, name, None)   # import raises ImportError


def test_rgb_frame_via_cli_with_row_padding(monkeypatch):
    # 2x2 RGB image with 2 bytes of row padding (step = 8): pixel (0,0) is pure red.
    rows = [bytes([255, 0, 0, 0, 255, 0]) + b"\x00\x00", bytes([0, 0, 255, 10, 20, 30]) + b"\x00\x00"]
    _fake_cli(monkeypatch, {"width": 2, "height": 2, "step": 8, "pixelFormatType": "RGB_INT8",
                            "data": base64.b64encode(b"".join(rows)).decode()})
    _no_bindings(monkeypatch)
    src = GazeboSource("rgb", "gz:test", "/world/w/model/m/link/l/sensor/camera/image")
    frame = src.read()
    assert frame.image.shape == (2, 2, 3) and frame.simulated
    assert frame.image[0, 0].tolist() == [0, 0, 255]          # converted to BGR
    assert frame.image[1, 1].tolist() == [30, 20, 10]


def test_thermal_l16_via_cli_numeric_format(monkeypatch):
    raw = np.array([[29315, 30315], [31315, 32315]], dtype="<u2")      # centi-kelvin-like counts
    _fake_cli(monkeypatch, {"width": 2, "height": 2, "pixelFormatType": 2,
                            "data": base64.b64encode(raw.tobytes()).decode()})
    _no_bindings(monkeypatch)
    frame = GazeboSource("thermal", "gz:t", "/t").read()
    assert frame.image.dtype == np.uint16 and frame.image[1, 1] == 32315 and frame.units == "raw"


def test_cli_missing(monkeypatch):
    monkeypatch.setattr(gz_frames.shutil, "which", lambda name: None)
    _no_bindings(monkeypatch)
    with pytest.raises(Exception) as exc:
        GazeboSource("rgb", "gz:x", "/x")
    assert "gz" in str(exc.value)
