"""`atlasfw new-module`: scaffold a model module from templates/model-module.

The result is a complete, valid module -- manifest, MCP server with a
`predict` tool, README and smoke test -- whose only gaps are the two clearly
marked functions where the user loads and runs their model.

Actuator modules are deliberately not scaffolded: anything that moves hardware
must route every command through the safety kernel, which is a design review,
not a template.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .manifest import ManifestError, load_manifest
from .resources import TEMPLATES_DIR

TEMPLATE_DIR = TEMPLATES_DIR / "model-module"
SCAFFOLD_KINDS = ("perception", "model", "utility")
MODEL_FORMATS = {"onnx": "onnx", "torch": "pt", "hf": "bin", "custom": "bin"}
# Which frame kind a bound capability produces.
FRAME_KINDS = {
    "rgb-camera": "rgb",
    "depth-camera": "rgb",
    "thermal-camera": "thermal",
    "radiometric-thermal": "thermal",
    "hyperspectral-camera": "cube",
    "multispectral-camera": "cube",
}


def new_module(name: str, dest_dir: str | Path, *, kind: str = "perception",
               requires: list[str] | None = None, binds: str | None = None,
               model_format: str = "onnx") -> Path:
    """Create `dest_dir/name` from the template and return its path.

    Raises FileExistsError if the target exists (nothing is ever overwritten),
    ValueError for bad arguments, ManifestError if the result does not validate.
    """
    if not name or not all(c.isalnum() or c in "-_" for c in name):
        raise ValueError(f"module name {name!r} must use only letters, digits, '-' and '_'")
    if kind == "actuator":
        raise ValueError("actuator modules are not scaffolded: they must route every command "
                         "through the safety kernel (see modules/px4-multicopter)")
    if kind not in SCAFFOLD_KINDS:
        raise ValueError(f"kind must be one of {SCAFFOLD_KINDS}")
    if model_format not in MODEL_FORMATS:
        raise ValueError(f"model_format must be one of {sorted(MODEL_FORMATS)}")
    requires = list(requires or [])
    if binds and binds not in requires:
        requires.append(binds)
    if binds and binds not in FRAME_KINDS:
        raise ValueError(f"binds={binds!r}: no frame source for it; choose one of {sorted(FRAME_KINDS)} "
                         "or leave binds empty and pass data through predict(inputs)")

    target = Path(dest_dir) / name
    if target.exists():
        raise FileExistsError(f"{target} already exists; refusing to overwrite")

    subs = {
        "{{name}}": name,
        "{{py_name}}": name.replace("-", "_"),
        "{{kind}}": kind,
        "{{model_format}}": model_format,
        "{{model_ext}}": MODEL_FORMATS[model_format],
        "{{requires_json}}": json.dumps(requires),
        "{{binds_json}}": json.dumps(binds),
        "{{binds_py}}": repr(binds),
        "{{frame_kind_py}}": repr(FRAME_KINDS.get(binds)) if binds else "None",
        "{{binds_md}}": f"`{binds}` (one instance per device)" if binds else "none",
        "{{requires_md}}": ", ".join(f"`{r}`" for r in requires) or "none",
    }

    staging = target.with_name(f".{name}.scaffold-tmp")
    if staging.exists():
        shutil.rmtree(staging)
    try:
        for src in TEMPLATE_DIR.rglob("*.tmpl"):
            rel = src.relative_to(TEMPLATE_DIR).with_suffix("")   # drop .tmpl
            text = src.read_text(encoding="utf-8")
            for key, value in subs.items():
                text = text.replace(key, value)
            out = staging / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(text.encode("utf-8"))
        (staging / "model").mkdir(exist_ok=True)
        (staging / "model" / ".gitkeep").write_bytes(b"")
        load_manifest(staging)          # validate before it becomes visible
        staging.rename(target)
    except (ManifestError, OSError):
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target
