"""Registry adapters with real weights: load time and per-call latency.

    pip install "atlas-firmware[hf]" scikit-image
    python benchmarks/adapters.py --out benchmarks/results/adapters.json

The image is the public-domain NASA astronaut photograph shipped with
scikit-image, fed through the module's own frame source (no camera needed).
The first call includes downloading and loading the weights.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "modules" / name / "server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results" / "adapters.json"))
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    import cv2
    import skimage.data
    import torch

    tmp = Path(tempfile.mkdtemp())
    cv2.imwrite(str(tmp / "astronaut.png"), skimage.data.astronaut()[:, :, ::-1])
    os.environ.update(ATLASFW_MODE="sim", ATLASFW_RUN_DIR=str(tmp), ATLASFW_DEVICE=json.dumps({
        "id": "file:astronaut", "kind": "camera", "label": "photo", "capabilities": ["rgb-camera"],
        "source": "declared", "confidence": "declared", "address": {"image_dir": str(tmp)}}))
    res = {"date": time.strftime("%Y-%m-%d"), "device": torch.cuda.get_device_name(0) if torch.cuda.is_available()
           else platform.processor(), "torch": torch.__version__, "image": "skimage astronaut 512x512", "adapters": {}}
    calls = {"depth-anything": ("estimate_depth", {}),
             "grounding-dino": ("detect_prompted", {"labels": ["person", "helmet", "flag", "fire"]})}
    for name, (tool, kwargs) in calls.items():
        m = load(name)
        fn = m.mod._wrap(getattr(m, tool), tool, None)
        t = time.perf_counter()
        first = fn(**kwargs)
        load_s = time.perf_counter() - t
        lat = [fn(**kwargs)["latency_ms"] for _ in range(a.n)]
        res["adapters"][name] = {"ok": first["ok"], "first_call_s": round(load_s, 1),
                                 "median_ms": round(statistics.median(lat), 1), "max_ms": round(max(lat), 1),
                                 "n": a.n, "example": {k: v for k, v in first.items()
                                                       if k in ("nearness", "nearest_region", "detections",
                                                                "code", "error")}}
        print(name, json.dumps(res["adapters"][name])[:500], flush=True)
    Path(a.out).write_bytes((json.dumps(res, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
