"""Frame sources: the "sensor feed" half of a perception module.

A perception module is a sensor feed plus a model. This file is the feed,
chosen from the bound device's `address` (docs/ARCHITECTURE.md):

    {"sim": ...}            render from the simulated world (atlasfw.sim.world)
    {"opencv_index": 0}     a camera through OpenCV (optional dependency)
    {"v4l2": "/dev/video2"} a Linux V4L2 camera through OpenCV
    {"stream_url": "rtsp://..."}  a network stream through OpenCV
    {"image_dir": "/data"}  cycle recorded frames (.npy always; images need OpenCV)
    {"envi_dir": "/data"}   cycle ENVI hyperspectral cubes
    {"gz_topic": "/world/.../image"}  a Gazebo camera topic (needs gz-transport bindings)

FRAMES NEVER LEAVE THE MODULE PROCESS. A `Frame` holds pixels for the model
to read; tool replies carry only `Frame.describe()` and the model's findings.

Frame kinds and pixel layouts:
    rgb      H x W x 3 uint8, BGR
    thermal  H x W, units "celsius" (float32) or "raw" (sensor counts) or "intensity"
    cube     H x W x B float32 reflectance, with `wavelengths` in nm
"""
from __future__ import annotations

import abc
import hashlib
import itertools
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from atlasfw.sim.world import AMBIENT_C, GROUND_BGR, SimWorld, read_pose

from . import hyperspectral as hs
from .device import SensorContext, SensorError
from .imageio import load_image

KINDS = ("rgb", "thermal", "cube")


@dataclass
class Frame:
    kind: str
    image: np.ndarray
    frame_id: str
    captured_at: float
    source: str
    simulated: bool
    units: str = ""
    wavelengths: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    def describe(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "frame_id": self.frame_id,
            "width": self.width,
            "height": self.height,
            "captured_at": round(self.captured_at, 3),
            "source": self.source,
        }
        if self.meta.get("hfov_deg"):
            out["hfov_deg"] = round(float(self.meta["hfov_deg"]), 2)
        if self.meta.get("frame_check"):
            out["frame_check"] = dict(self.meta["frame_check"])
        if self.kind == "cube":
            out["bands"] = int(self.image.shape[2])
            if self.wavelengths is not None and len(self.wavelengths):
                out["wavelength_range_nm"] = [round(float(np.min(self.wavelengths)), 1),
                                              round(float(np.max(self.wavelengths)), 1)]
        return out


class FrameSource(abc.ABC):
    name = "abstract"

    def __init__(self, kind: str, device_tag: str, simulated: bool) -> None:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.kind = kind
        self.simulated = simulated
        self._tag = device_tag
        self._counter = itertools.count(1)

    def _next_id(self) -> str:
        return f"{self._tag}-{next(self._counter):05d}"

    @abc.abstractmethod
    def read(self) -> Frame:
        """Capture one frame. Raises SensorError on failure."""

    def close(self) -> None:  # noqa: B027 - optional hook
        pass


# -- simulation ----------------------------------------------------------------
class SimSource(FrameSource):
    """Renders the simulated world from the vehicle's last published pose."""

    name = "sim"
    DEFAULTS = {"rgb": (640, 480, 70.0), "thermal": (160, 120, 57.0), "cube": (64, 64, 40.0)}

    def __init__(self, kind: str, device_tag: str, world_path: str | None, pose_path: str | None,
                 width: int | None = None, height: int | None = None,
                 hfov_deg: float | None = None, bands: int | None = None, seed: int = 0) -> None:
        super().__init__(kind, device_tag, simulated=True)
        dw, dh, dfov = self.DEFAULTS[kind]
        self.width = int(width or dw)
        self.height = int(height or dh)
        self.hfov_deg = float(hfov_deg or dfov)
        self.world = SimWorld.load(world_path)
        self.pose_path = pose_path
        self.seed = int(seed)
        self.wavelengths = hs.default_wavelengths(int(bands or 100)) if kind == "cube" else None
        self._lib_cache: dict[str, np.ndarray] = {}

    def read(self) -> Frame:
        idx = next(self._counter)
        pose = read_pose(self.pose_path, self.world)
        sightings = self.world.visible(pose, self.width, self.height, self.hfov_deg)
        rng = np.random.default_rng([self.seed, idx])
        if self.kind == "rgb":
            image, units = self._rgb(sightings, rng), ""
        elif self.kind == "thermal":
            image, units = self._thermal(sightings, rng), "celsius"
        else:
            image, units = self._cube(sightings, rng), "reflectance"
        return Frame(
            kind=self.kind, image=image, frame_id=f"{self._tag}-{idx:05d}",
            captured_at=time.time(), source="sim", simulated=True, units=units,
            wavelengths=self.wavelengths,
            meta={"pose": {"lat": pose.lat, "lon": pose.lon, "rel_alt_m": pose.rel_alt_m,
                           "heading_deg": pose.heading_deg},
                  "targets_in_view": [s.target.id for s in sightings],   # ground truth: never sent to the agent
                  "hfov_deg": self.hfov_deg},
        )

    def _window(self, s, pad: float):
        r = s.radius_px + pad
        x0, x1 = max(0, int(math.floor(s.px - r))), min(self.width, int(math.ceil(s.px + r)) + 1)
        y0, y1 = max(0, int(math.floor(s.py - r))), min(self.height, int(math.ceil(s.py + r)) + 1)
        if x0 >= x1 or y0 >= y1:
            return None
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.sqrt((xx + 0.5 - s.px) ** 2 + (yy + 0.5 - s.py) ** 2)
        return (slice(y0, y1), slice(x0, x1)), d

    def _rgb(self, sightings, rng) -> np.ndarray:
        img = np.empty((self.height, self.width, 3), dtype=np.float32)
        img[:] = GROUND_BGR
        # Hard-edged discs on purpose: anti-aliased edges blend two colours into
        # a third hue (red over green reads as orange) and would manufacture
        # rings that a colour detector then "finds".
        for s in sorted(sightings, key=lambda s: -s.radius_px):
            win = self._window(s, 1.0)
            if win is None:
                continue
            sl, d = win
            inside = d <= max(s.radius_px, 0.75)
            img[sl][inside] = s.target.color
        img += rng.normal(0.0, 2.0, img.shape).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)

    def _thermal(self, sightings, rng) -> np.ndarray:
        t = np.full((self.height, self.width), AMBIENT_C, dtype=np.float32)
        for s in sorted(sightings, key=lambda s: -s.radius_px):
            sigma = max(0.75, 0.3 * s.radius_px)
            win = self._window(s, 4.0 * sigma)
            if win is None:
                continue
            sl, d = win
            w = np.where(d <= s.radius_px, 1.0, np.exp(-((d - s.radius_px) ** 2) / (2 * sigma ** 2)))
            t[sl] = t[sl] * (1.0 - w) + s.target.temperature_c * w
        t += rng.normal(0.0, 0.15, t.shape).astype(np.float32)
        return t

    def _spectrum(self, material: str) -> np.ndarray:
        if material not in self._lib_cache:
            self._lib_cache[material] = hs.material_spectrum(material, self.wavelengths)
        return self._lib_cache[material]

    def _cube(self, sightings, rng) -> np.ndarray:
        bands = len(self.wavelengths)
        cube = np.empty((self.height, self.width, bands), dtype=np.float32)
        cube[:] = self._spectrum("soil")
        for s in sorted(sightings, key=lambda s: -s.radius_px):
            win = self._window(s, 1.0)
            if win is None:
                continue
            sl, d = win
            cov = np.clip(s.radius_px - d + 0.5, 0.0, 1.0)[..., None].astype(np.float32)
            cube[sl] = cube[sl] * (1.0 - cov) + self._spectrum(s.target.material) * cov
        # Signal-proportional plus a small floor: dark materials keep a usable SNR.
        cube = cube * (1.0 + rng.normal(0.0, 0.01, cube.shape)) + rng.normal(0.0, 0.001, cube.shape)
        return np.clip(cube, 0.0, None).astype(np.float32)


# -- real cameras --------------------------------------------------------------
# A live camera that is covered, shuttered or blocked often keeps delivering
# frames: the same frame over and over, or an almost uniform one. A detector
# finds nothing in such a frame, and "found nothing" must not be read as
# "nothing is there". Measured on a laptop webcam with its privacy shutter
# closed: byte-identical frames, grey std 5.8. Ordinary scenes are far above.
LOW_CONTRAST_GREY_STD = 8.0


def live_frame_check(image: np.ndarray, previous_digest: str | None) -> tuple[dict[str, Any], str]:
    """-> ({usable, issues, grey_mean, grey_std}, digest of this frame)."""
    img = np.ascontiguousarray(image)
    grey = img.astype(np.float32) if img.ndim == 2 else img.astype(np.float32).mean(axis=2)
    std, mean = float(grey.std()), float(grey.mean())
    digest = hashlib.blake2b(img.tobytes(), digest_size=8).hexdigest()
    issues = []
    if previous_digest is not None and digest == previous_digest:
        issues.append("frozen: byte-identical to the previous frame (a live sensor always shows some noise)")
    if std < LOW_CONTRAST_GREY_STD:
        issues.append(f"nearly uniform (grey std {std:.1f}): lens covered, privacy shutter closed, "
                      "or no signal")
    return {"usable": not issues, "issues": issues, "grey_mean": round(mean, 1),
            "grey_std": round(std, 2)}, digest


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise SensorError(
            "reading a camera needs OpenCV: pip install 'atlas-firmware[vision]' "
            "(or opencv-python-headless)", code="dependency_missing") from exc
    return cv2


class OpenCVSource(FrameSource):
    """A camera reachable through OpenCV: index, V4L2 path, or stream URL."""

    name = "opencv"

    def __init__(self, kind: str, device_tag: str, target: Any, simulated: bool = False,
                 width: int | None = None, height: int | None = None) -> None:
        super().__init__(kind, device_tag, simulated)
        if kind == "cube":
            raise SensorError(
                "hyperspectral imagers have no portable OpenCV driver; export ENVI cubes "
                "to a directory and bind it with an 'envi_dir' address",
                code="driver_unavailable")
        cv2 = _cv2()
        self._cv2 = cv2
        if isinstance(target, str) and target.startswith("/dev/video"):
            cap = cv2.VideoCapture(target, cv2.CAP_V4L2)
        else:
            cap = cv2.VideoCapture(target)
        if not cap.isOpened():
            raise SensorError(f"could not open camera {target!r}", code="device_unavailable")
        if width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        if height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        if kind == "thermal":
            # Ask for the raw 16-bit stream (radiometric cores expose Y16) and
            # stop OpenCV converting it to 8-bit BGR, which would discard the
            # temperature information.
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc("Y", "1", "6", " "))
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        self._cap = cap
        self._target = target
        self._last_digest: str | None = None

    def read(self) -> Frame:
        img = None
        for _ in range(3):
            ok, img = self._cap.read()
            if ok and img is not None:
                break
            img = None
        if img is None:
            raise SensorError(f"camera {self._target!r} returned no frame", code="no_frame")
        meta: dict[str, Any] = {}
        if self.kind == "rgb":
            if self._last_digest is None:
                # First read: take one more frame, so a frozen feed shows at once.
                ok, nxt = self._cap.read()
                if ok and nxt is not None:
                    _, self._last_digest = live_frame_check(img, None)
                    img = nxt
            meta["frame_check"], self._last_digest = live_frame_check(img, self._last_digest)
        units = ""
        if self.kind == "thermal":
            img, units = self._thermal_layout(img)
        elif img.ndim == 2:
            img = np.repeat(img[:, :, None], 3, axis=2)
        return Frame(kind=self.kind, image=img, frame_id=self._next_id(),
                     captured_at=time.time(), source="opencv", simulated=self.simulated,
                     units=units, meta=meta)

    def _thermal_layout(self, img: np.ndarray) -> tuple[np.ndarray, str]:
        if img.dtype == np.uint16:
            return img if img.ndim == 2 else img[:, :, 0], "raw"
        w = int(self._cap.get(self._cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(self._cv2.CAP_PROP_FRAME_HEIGHT))
        if img.dtype == np.uint8 and w and h and img.size == w * h * 2:
            # Raw Y16 delivered as an unconverted byte buffer.
            return np.frombuffer(img.tobytes(), dtype="<u2").reshape(h, w), "raw"
        if img.ndim == 3:
            img = img.mean(axis=2).astype(np.uint8)
        return img, "intensity"

    def close(self) -> None:
        try:
            self._cap.release()
        except Exception:
            pass


# -- recorded data -------------------------------------------------------------
class ImageDirSource(FrameSource):
    """Cycles through recorded frames in a directory, in name order."""

    name = "image_dir"
    SUFFIXES = {"rgb": (".png", ".jpg", ".jpeg", ".bmp", ".npy"),
                "thermal": (".npy", ".png", ".tif", ".tiff")}

    def __init__(self, kind: str, device_tag: str, directory: str, simulated: bool = False) -> None:
        super().__init__(kind, device_tag, simulated)
        if kind == "cube":
            raise SensorError("use an 'envi_dir' address for hyperspectral cubes", code="bad_config")
        root = Path(directory)
        files = sorted(p for p in root.glob("*") if p.suffix.lower() in self.SUFFIXES[kind])
        if not files:
            raise SensorError(f"no {kind} frames in {root}", code="device_unavailable")
        self._files = files
        self._cycle = itertools.cycle(files)

    def read(self) -> Frame:
        path = next(self._cycle)
        img = load_image(path, unchanged=(self.kind == "thermal"))
        units = ""
        if self.kind == "thermal":
            units = "celsius" if np.issubdtype(img.dtype, np.floating) else (
                "raw" if img.dtype == np.uint16 else "intensity")
        elif img.ndim == 2:
            img = np.repeat(img[:, :, None], 3, axis=2)
        return Frame(kind=self.kind, image=img, frame_id=self._next_id(), captured_at=time.time(),
                     source="image_dir", simulated=self.simulated, units=units,
                     meta={"file": path.name})


class EnviDirSource(FrameSource):
    """Cycles through ENVI cubes (*.hdr) in a directory."""

    name = "envi_dir"

    def __init__(self, device_tag: str, directory: str, simulated: bool = False) -> None:
        super().__init__("cube", device_tag, simulated)
        root = Path(directory)
        files = sorted(root.glob("*.hdr"))
        if not files:
            raise SensorError(f"no ENVI headers (*.hdr) in {root}", code="device_unavailable")
        self._cycle = itertools.cycle(files)

    def read(self) -> Frame:
        hdr = next(self._cycle)
        cube, wl, header = hs.read_envi(hdr)
        return Frame(kind="cube", image=cube, frame_id=self._next_id(), captured_at=time.time(),
                     source="envi_dir", simulated=self.simulated,
                     units="reflectance" if "reflectance scale factor" in header else "dn",
                     wavelengths=wl, meta={"file": hdr.name})


# -- Gazebo ----------------------------------------------------------------------
class GazeboSource(FrameSource):
    """A Gazebo camera topic.

    Uses the gz-transport Python bindings (`gz.transport13`/`gz.msgs10`, or the
    next generation) when importable; they ship with Gazebo's system packages,
    so a virtualenv often cannot see them. Otherwise falls back to the `gz`
    CLI (`gz topic -e -n 1 --json-output`), one frame per call. Validated
    against PX4 SITL's x500_mono_cam; not exercised by the offline unit tests.
    """

    name = "gazebo"

    def __init__(self, kind: str, device_tag: str, topic: str, timeout_s: float = 3.0) -> None:
        super().__init__(kind, device_tag, simulated=True)
        if kind == "cube":
            raise SensorError("Gazebo has no hyperspectral sensor", code="driver_unavailable")
        node_cls = image_cls = None
        for transport, msgs in (("gz.transport13", "gz.msgs10"), ("gz.transport14", "gz.msgs11")):
            try:
                node_cls = __import__(transport, fromlist=["Node"]).Node
                image_cls = __import__(f"{msgs}.image_pb2", fromlist=["Image"]).Image
                break
            except ImportError:
                continue
        self._latest = None
        self._topic = topic
        self._timeout = timeout_s
        self._image_cls = image_cls
        if node_cls is None:
            from ..sim import gz_frames

            if not gz_frames.available():
                raise SensorError("Gazebo topic needs the gz-transport Python bindings "
                                  "(python3-gz-transport13) or the `gz` CLI on PATH",
                                  code="dependency_missing")
            self._node = None            # CLI mode
            return
        self._node = node_cls()

        def _on_image(msg) -> None:
            self._latest = msg

        if not self._node.subscribe(image_cls, topic, _on_image):
            raise SensorError(f"could not subscribe to {topic}", code="device_unavailable")

    def _fetch(self) -> tuple[str, int, int, bytes]:
        if self._node is None:
            from ..sim import gz_frames

            try:
                return gz_frames.fetch(self._topic, max(self._timeout, 8.0))
            except gz_frames.GzCliError as exc:
                raise SensorError(str(exc), code="no_frame") from exc
        deadline = time.time() + self._timeout
        while self._latest is None and time.time() < deadline:
            time.sleep(0.02)
        msg, self._latest = self._latest, None
        if msg is None:
            raise SensorError(f"no image on {self._topic} within {self._timeout:.0f}s", code="no_frame")
        fmt_field = self._image_cls.DESCRIPTOR.fields_by_name["pixel_format_type"]
        fmt = fmt_field.enum_type.values_by_number[msg.pixel_format_type].name
        return fmt, msg.width, msg.height, msg.data

    def read(self) -> Frame:
        fmt, w, h, data = self._fetch()
        buf = np.frombuffer(data, dtype=np.uint8)
        units = ""
        if fmt in ("RGB_INT8", "BGR_INT8"):
            img = buf.reshape(h, -1)[:, : w * 3].reshape(h, w, 3)
            img = img[:, :, ::-1].copy() if fmt == "RGB_INT8" else img.copy()
        elif fmt in ("RGBA_INT8", "BGRA_INT8"):
            img = buf.reshape(h, -1)[:, : w * 4].reshape(h, w, 4)[:, :, :3]
            img = img[:, :, ::-1].copy() if fmt == "RGBA_INT8" else img.copy()
        elif fmt == "L_INT16":
            img, units = np.frombuffer(data, dtype="<u2").reshape(h, -1)[:, :w].copy(), "raw"
        elif fmt == "L_INT8":
            img, units = buf.reshape(h, -1)[:, :w].copy(), "intensity"
        else:
            raise SensorError(f"unsupported Gazebo pixel format {fmt}", code="bad_frame")
        if self.kind == "rgb" and img.ndim == 2:
            img = np.repeat(img[:, :, None].astype(np.uint8), 3, axis=2)
        return Frame(kind=self.kind, image=img, frame_id=self._next_id(), captured_at=time.time(),
                     source="gazebo", simulated=True, units=units, meta={"topic": self._topic})


# -- selection -------------------------------------------------------------------
def open_source(ctx: SensorContext, kind: str, seed: int = 0) -> FrameSource:
    """Pick the frame source for the module's bound device."""
    dev = ctx.device
    addr = dict(dev.address) if dev else {}
    details = ctx.details
    tag = (dev.id if dev else "unbound").replace("/", "_").replace(":", "_").strip("_") or "dev"
    simulated = ctx.simulated
    if "sim" in addr:
        if ctx.mode == "hardware" and not (dev and dev.simulated):
            raise SensorError("a 'sim' address cannot serve a real-hardware binding", code="bad_device")
        return SimSource(kind, tag, ctx.world_path, ctx.pose_path,
                         width=details.get("width"), height=details.get("height"),
                         hfov_deg=details.get("hfov_deg"), bands=details.get("bands"), seed=seed)
    if "envi_dir" in addr:
        if kind != "cube":
            raise SensorError("'envi_dir' holds hyperspectral cubes, not camera frames", code="bad_device")
        return EnviDirSource(tag, addr["envi_dir"], simulated=simulated)
    if "image_dir" in addr:
        return ImageDirSource(kind, tag, addr["image_dir"], simulated=simulated)
    if "gz_topic" in addr:
        return GazeboSource(kind, tag, addr["gz_topic"])
    for key in ("opencv_index", "v4l2", "stream_url"):
        if key in addr:
            target = int(addr[key]) if key == "opencv_index" else str(addr[key])
            return OpenCVSource(kind, tag, target, simulated=simulated,
                                width=details.get("width"), height=details.get("height"))
    raise SensorError(
        f"device {ctx.device_id!r} has no address this module can read "
        f"(keys: {sorted(addr) or 'none'}; supported: sim, opencv_index, v4l2, stream_url, "
        "image_dir, envi_dir, gz_topic)", code="no_source")
