"""Fetch one image message from a Gazebo topic through the `gz` CLI.

Used by `atlasfw.sensors.sources.GazeboSource` when the gz-transport Python
bindings are not importable -- they ship with Gazebo's system packages, so a
virtualenv usually cannot see them, while the `gz` command is always there.
"""
from __future__ import annotations

import base64
import json
import shutil
import subprocess

# gz.msgs.PixelFormatType numbers, for emitters that print numbers instead of names.
FORMAT_IDS = {1: "L_INT8", 2: "L_INT16", 3: "RGB_INT8", 4: "RGBA_INT8", 5: "BGRA_INT8",
              8: "BGR_INT8", 13: "R_FLOAT32"}


class GzCliError(RuntimeError):
    pass


def available() -> bool:
    return shutil.which("gz") is not None


def fetch(topic: str, timeout_s: float = 8.0) -> tuple[str, int, int, bytes]:
    """-> (pixel format name, width, height, raw data)."""
    gz = shutil.which("gz")
    if not gz:
        raise GzCliError("`gz` is not on PATH")
    try:
        out = subprocess.run([gz, "topic", "-e", "-n", "1", "--json-output", "-t", topic],
                             capture_output=True, text=True, timeout=timeout_s).stdout
    except subprocess.TimeoutExpired as exc:
        raise GzCliError(f"no image on {topic} within {timeout_s:.0f}s") from exc
    line = next((l for l in out.splitlines() if l.strip().startswith("{")), "")
    if not line:
        raise GzCliError(f"`gz topic -e` printed no JSON for {topic}")
    msg = json.loads(line)
    fmt = msg.get("pixelFormatType", "RGB_INT8")
    if isinstance(fmt, int):
        fmt = FORMAT_IDS.get(fmt, f"FORMAT_{fmt}")
    return str(fmt), int(msg["width"]), int(msg["height"]), base64.b64decode(msg.get("data", ""))
