"""Grounding DINO: one forward pass per label (transformers pipeline) vs one pass for all.

    pip install "atlas-firmware[hf]" scikit-image
    python benchmarks/gdino_passes.py --out benchmarks/results/gdino_passes.json

The grounding-dino module first used the zero-shot-object-detection pipeline,
which runs the model once per candidate label. Grounding DINO grounds every
phrase of one prompt in a single pass; the module now does that. This script
measures both on the same image and labels, after a warm-up call each.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF = "IDEA-Research/grounding-dino-tiny"
LABELS = ["person", "helmet", "flag", "fire"]


def timed(fn, n, sync):
    fn()
    sync()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        out = fn()
        sync()
        ts.append((time.perf_counter() - t) * 1000)
    return {"median_ms": round(statistics.median(ts), 1), "max_ms": round(max(ts), 1), "n": n}, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results" / "gdino_passes.json"))
    a = ap.parse_args()
    import skimage.data
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, pipeline

    cuda = torch.cuda.is_available()
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    img = Image.fromarray(skimage.data.astronaut())
    res = {"model": HF, "labels": LABELS, "image": "skimage astronaut 512x512",
           "device": torch.cuda.get_device_name(0) if cuda else "cpu", "torch": torch.__version__}

    pipe = pipeline("zero-shot-object-detection", model=HF, device=0 if cuda else -1)
    res["pipeline_all_labels"], out = timed(
        lambda: pipe(img, candidate_labels=[x + "." for x in LABELS], threshold=0.3), a.n, sync)
    res["pipeline_all_labels"]["found"] = sorted({d["label"].rstrip(".") for d in out})
    res["pipeline_one_label"], _ = timed(lambda: pipe(img, candidate_labels=["person."], threshold=0.3), a.n, sync)
    del pipe

    dev = "cuda" if cuda else "cpu"
    proc = AutoProcessor.from_pretrained(HF)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(HF).to(dev).eval()
    text = " ".join(x + "." for x in LABELS)

    def grounded():
        inputs = proc(images=img, text=text, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = model(**inputs)
        return proc.post_process_grounded_object_detection(
            o, inputs.input_ids, threshold=0.3, text_threshold=0.25, target_sizes=[img.size[::-1]])[0]

    res["one_pass_all_labels"], r = timed(grounded, a.n, sync)
    res["one_pass_all_labels"]["found"] = sorted(set(r.get("text_labels") or r.get("labels")))
    res["speedup"] = round(res["pipeline_all_labels"]["median_ms"] / res["one_pass_all_labels"]["median_ms"], 2)
    print(json.dumps(res, indent=2))
    Path(a.out).write_bytes((json.dumps(res, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
