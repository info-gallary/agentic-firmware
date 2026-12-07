"""grounding-dino -- find anything you can name in an RGB frame (Grounding DINO Tiny).

Registry adapter: not attached at boot; enabled with
`model_enable("grounding-dino")`. Needs `pip install "atlas-firmware[hf]"`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if (_REPO / "atlasfw").is_dir() and str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from atlasfw.sdk import Module, ModuleError  # noqa: E402
from atlasfw.sensors.components import center_offset  # noqa: E402

HF_ID = os.environ.get("ATLASFW_HF_MODEL") or "IDEA-Research/grounding-dino-tiny"
mod = Module(
    "grounding-dino", requires=["rgb-camera"], binds="rgb-camera", auto_attach=False,
    description="Open-vocabulary detection: name things ('smoke', 'person', 'vehicle') and get boxes.",
    model={"name": "Grounding DINO Tiny", "format": "hf", "source": "IDEA-Research/grounding-dino-tiny",
           "license": "Apache-2.0"},
)
_model = None
TEXT_THRESHOLD = 0.25


def _load():
    """(processor, model, device). Loaded once, on first use."""
    global _model
    if _model is None:
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            device = "cuda" if torch.cuda.is_available() else "cpu"
            _model = (AutoProcessor.from_pretrained(HF_ID),
                      AutoModelForZeroShotObjectDetection.from_pretrained(HF_ID).to(device).eval(), device)
        except Exception as exc:
            raise ModuleError(f"cannot load {HF_ID}: {type(exc).__name__}: {exc}. Install "
                              "'atlas-firmware[hf]' and download the weights, or set ATLASFW_HF_MODEL to a "
                              "local directory", code="model_unavailable") from exc
    return _model


def prompt_for(labels: list[str]) -> str:
    """Grounding DINO takes every phrase in one prompt: lower case, each ending in a full stop."""
    return " ".join(x + "." for x in labels)


def match_label(phrase: str, wanted: list[str]) -> str:
    """Map the phrase the model grounded back to one of the requested labels."""
    p = phrase.strip().lower().rstrip(".")
    if p in wanted:
        return p
    return next((w for w in wanted if w in p), p)


@mod.tool()
def detect_prompted(labels: list[str], min_confidence: float = 0.3) -> dict:
    """Look for each named thing in the current view. Returns boxes (normalised 0..1),
    confidence and center_offset [x, y] (+x right, +y down), best first. A match is the
    model's opinion: confirm anything that matters with a second look."""
    from PIL import Image

    wanted = [str(x).strip().lower().rstrip(".") for x in (labels or []) if str(x).strip()][:12]
    if not wanted:
        raise ModuleError("give at least one label", code="bad_args")
    import torch

    processor, model, device = _load()
    frame = mod.capture()
    h, w = frame.image.shape[:2]
    image = Image.fromarray(frame.image[:, :, ::-1].copy())
    # One forward pass for all labels. (The transformers zero-shot pipeline runs
    # one pass per label, which made four labels four times slower.)
    inputs = processor(images=image, text=prompt_for(wanted), return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    r = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, threshold=float(min_confidence), text_threshold=TEXT_THRESHOLD,
        target_sizes=[(h, w)])[0]
    phrases = r.get("text_labels") or r.get("labels") or []
    raw = sorted(zip(r["scores"].tolist(), r["boxes"].tolist(), phrases), key=lambda t: -t[0])
    found = []
    for score, (x0, y0, x1, y1), phrase in raw[:20]:
        found.append({"label": match_label(str(phrase), wanted), "confidence": round(float(score), 3),
                      "box_norm": [round(max(x0, 0) / w, 4), round(max(y0, 0) / h, 4),
                                   round(min(x1, w) / w, 4), round(min(y1, h) / h, 4)],
                      "center_offset": center_offset((x0 + x1) / 2, (y0 + y1) / 2, w, h)})
    return {"detections": found, "count": len(found), "frame_id": frame.frame_id, "width": w, "height": h,
            "model": HF_ID, "simulated": frame.simulated,
            **({"hfov_deg": frame.meta["hfov_deg"]} if frame.meta.get("hfov_deg") else {})}


if __name__ == "__main__":
    mod.run()
