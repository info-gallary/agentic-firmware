"""Compute detector: accelerators model modules can ask for, and the board itself."""
from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

from ..inventory import DetectorReport, Device


def detect(root: str | Path = "/") -> DetectorReport:
    t0 = time.monotonic()
    root = Path(root)
    devices: list[Device] = []

    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=6).stdout
        except (OSError, subprocess.TimeoutExpired):
            out = ""
        for i, line in enumerate(l for l in out.splitlines() if l.startswith("GPU ")):
            name = line.split(":", 1)[1].split("(UUID")[0].strip() if ":" in line else line
            devices.append(Device(
                id=f"cuda:{i}", kind="compute", label=name, capabilities=["accelerator-cuda"],
                source="system", confidence="confirmed", evidence=[f"nvidia-smi -L: {line.strip()}"],
                address={"cuda_index": i},
            ))

    model = ""
    try:
        model = (root / "proc/device-tree/model").read_bytes().rstrip(b"\x00").decode(errors="replace")
    except OSError:
        pass
    tegra = (root / "etc/nv_tegra_release").exists()
    if tegra or "jetson" in model.lower():
        devices.append(Device(
            id="jetson:0", kind="compute", label=model or "NVIDIA Jetson",
            capabilities=["accelerator-jetson", "accelerator-cuda"], source="system",
            confidence="confirmed",
            evidence=["/etc/nv_tegra_release present" if tegra else f"device-tree model '{model}'"],
        ))
    elif model:
        devices.append(Device(
            id="board:0", kind="compute", label=model, capabilities=[], source="system",
            confidence="confirmed", evidence=[f"device-tree model '{model}'"],
        ))
    return DetectorReport("compute", ran=True, devices=devices,
                          note=f"{len(devices)} compute device(s)", elapsed_s=time.monotonic() - t0)
