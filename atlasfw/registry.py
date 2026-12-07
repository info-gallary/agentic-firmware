"""The model registry: which models suit the sensor that is live.

Each card says which sensor capability the model interprets and, plainly,
whether this package can run it:

  builtin   the algorithm ships with a module; nothing to download
  adapter   a shipped module runs it; needs `pip install "atlas-firmware[hf]"`
            and the weights (downloaded from the hub on first use, or local)
  external  a pointer only. It is a good match for the sensor, but you attach it
            yourself (`atlasfw attach`, the SDK, or a remote MCP server)

The agent may enable `builtin` and `adapter` models at run time. It cannot
enable an external one, and it cannot name an arbitrary package, path or URL.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelCard:
    name: str
    sensor: str                # capability it interprets
    task: str
    status: str                # builtin | adapter | external
    module: str | None         # shipped module that serves it
    tools: tuple[str, ...] = ()
    weights: str = ""          # hub id or upstream project
    license: str = "check upstream"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tools"] = list(self.tools)
        return d


CATALOG: tuple[ModelCard, ...] = (
    # -- RGB
    ModelCard("colour-detector", "rgb-camera", "coloured-marker detection", "builtin", "rgb-detector",
              ("capture_frame", "detect_objects"), "none (classical)", "Apache-2.0"),
    ModelCard("depth-anything-v2", "rgb-camera", "monocular relative depth", "adapter", "depth-anything",
              ("estimate_depth",), "depth-anything/Depth-Anything-V2-Small-hf", "Apache-2.0 (Small)"),
    ModelCard("grounding-dino", "rgb-camera", "open-vocabulary detection", "adapter", "grounding-dino",
              ("detect_prompted",), "IDEA-Research/grounding-dino-tiny", "Apache-2.0"),
    ModelCard("dinov2", "rgb-camera", "visual features", "external", None, (), "facebook/dinov2-small"),
    ModelCard("sam-2", "rgb-camera", "segmentation", "external", None, (), "facebookresearch/sam2"),
    # -- LiDAR
    ModelCard("lidar-obstacles", "lidar", "obstacle clustering and sector clearance", "builtin",
              "lidar-obstacles", ("scan_clearance", "find_obstacles"), "none (classical)", "Apache-2.0"),
    ModelCard("pointpillars", "lidar", "3D object detection", "external", None, (), "open-mmlab/mmdetection3d"),
    ModelCard("kiss-icp", "lidar", "odometry and mapping", "external", None, (), "PRBonn/kiss-icp"),
    ModelCard("randla-net", "lidar", "point segmentation", "external", None, (), "QingyongHu/RandLA-Net"),
    # -- Thermal
    ModelCard("thermal-anomaly", "thermal-camera", "hotspot detection", "builtin", "thermal-hotspot",
              ("capture_thermal", "find_hotspots"), "none (threshold + components)", "Apache-2.0"),
    ModelCard("yolo-thermal", "thermal-camera", "people and vehicles in thermal", "external", None, (),
              "your thermal-trained YOLO weights"),
    # -- Hyperspectral
    ModelCard("red-edge-index", "hyperspectral-camera", "vegetation stress index (NDRE/NDVI)", "builtin",
              "hyperspectral", ("spectral_index", "classify_materials"), "none (band maths)", "Apache-2.0"),
    ModelCard("spectralformer", "hyperspectral-camera", "material classification", "external", None, (),
              "danfenghong/IEEE_TGRS_SpectralFormer"),
    ModelCard("hybridsn", "hyperspectral-camera", "spectral-spatial CNN", "external", None, (),
              "gokriznastic/HybridSN"),
)


def find(name: str) -> ModelCard | None:
    key = str(name).strip().lower()
    return next((c for c in CATALOG if c.name == key), None)


def for_capabilities(capabilities: set[str] | list[str]) -> list[ModelCard]:
    """Cards whose sensor is present, runnable ones first."""
    order = {"builtin": 0, "adapter": 1, "external": 2}
    have = set(capabilities)
    return sorted((c for c in CATALOG if c.sensor in have), key=lambda c: (c.sensor, order[c.status], c.name))
