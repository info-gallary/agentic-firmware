"""Connected-component labelling with no required dependency.

Hotspot finding and colour segmentation both reduce to "label the blobs in a
boolean mask". OpenCV does this fastest and is used when installed; otherwise a
run-length union-find does it in pure Python + numpy. The fallback works on
runs of pixels, not pixels, so its cost scales with the number of row runs --
small for the masks a perception module produces -- rather than with frame
area.

Both paths use 8-connectivity and return labels numbered 1..n in raster order
of each component's first pixel, so results do not depend on which ran.
"""
from __future__ import annotations

import numpy as np


def label(mask: np.ndarray, use_cv2: bool = True) -> tuple[np.ndarray, int]:
    """Label 8-connected True regions. Returns (labels int32 HxW, count)."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be 2-D")
    if use_cv2:
        try:
            import cv2

            n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
            return _canonical(labels.astype(np.int32), n - 1)
        except ImportError:
            pass
    return _label_runs(mask)


def _label_runs(mask: np.ndarray) -> tuple[np.ndarray, int]:
    h, w = mask.shape
    parent: list[int] = [0]

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:  # path compression
            parent[x], x = root, parent[x]
        return root

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    runs: list[tuple[int, int, int, int]] = []  # (row, start, end_exclusive, provisional label)
    prev: list[tuple[int, int, int]] = []
    for y in range(h):
        row = mask[y]
        if not row.any():
            prev = []
            continue
        edges = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        cur: list[tuple[int, int, int]] = []
        for s, e in zip(starts.tolist(), ends.tolist()):
            lab = 0
            for ps, pe, pl in prev:
                # 8-connectivity: runs touch if they overlap after widening by one.
                if ps <= e and s <= pe:
                    if lab == 0:
                        lab = pl
                    else:
                        union(lab, pl)
            if lab == 0:
                lab = len(parent)
                parent.append(lab)
            cur.append((s, e, lab))
            runs.append((y, s, e, lab))
        prev = cur

    labels = np.zeros((h, w), dtype=np.int32)
    for y, s, e, lab in runs:
        labels[y, s:e] = find(lab)
    return _canonical(labels, None)


def _canonical(labels: np.ndarray, n: int | None) -> tuple[np.ndarray, int]:
    """Renumber labels 1..n in raster order of first appearance."""
    flat = labels.ravel()
    nz = flat[flat > 0]
    if nz.size == 0:
        return np.zeros_like(labels), 0
    uniq, first = np.unique(nz, return_index=True)
    order = uniq[np.argsort(first)]
    lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    lut[order] = np.arange(1, len(order) + 1, dtype=np.int32)
    return lut[labels], len(order)


def component_stats(labels: np.ndarray, n: int, values: np.ndarray | None = None) -> list[dict]:
    """Per-component area, bbox, centroid and (optionally) value max/mean."""
    if n == 0:
        return []
    flat = labels.ravel()
    h, w = labels.shape
    ys, xs = np.divmod(np.arange(flat.size), w)
    keep = flat > 0
    lab, ys, xs = flat[keep], ys[keep], xs[keep]
    area = np.bincount(lab, minlength=n + 1)
    sx = np.bincount(lab, weights=xs, minlength=n + 1)
    sy = np.bincount(lab, weights=ys, minlength=n + 1)
    x0 = np.full(n + 1, w, dtype=np.int64)
    y0 = np.full(n + 1, h, dtype=np.int64)
    x1 = np.full(n + 1, -1, dtype=np.int64)
    y1 = np.full(n + 1, -1, dtype=np.int64)
    np.minimum.at(x0, lab, xs)
    np.minimum.at(y0, lab, ys)
    np.maximum.at(x1, lab, xs)
    np.maximum.at(y1, lab, ys)
    if values is not None:
        v = np.asarray(values, dtype=np.float64).ravel()[keep]
        vsum = np.bincount(lab, weights=v, minlength=n + 1)
        vmax = np.full(n + 1, -np.inf)
        np.maximum.at(vmax, lab, v)
    out = []
    for i in range(1, n + 1):
        rec = {
            "label": i,
            "area_px": int(area[i]),
            "centroid_px": [float(sx[i] / area[i]), float(sy[i] / area[i])],
            "bbox_px": [int(x0[i]), int(y0[i]), int(x1[i]), int(y1[i])],
        }
        if values is not None:
            rec["max"] = float(vmax[i])
            rec["mean"] = float(vsum[i] / area[i])
        out.append(rec)
    return out


def center_offset(x: float, y: float, width: int, height: int) -> list[float]:
    """Pixel position as an offset from the image centre, each axis in [-1, 1].

    +x is image right, +y is image DOWN (row order). For a nadir camera with the
    image top facing the vehicle's heading, +x is starboard and -y is forward.
    """
    ox = (x + 0.5) / width * 2.0 - 1.0
    oy = (y + 0.5) / height * 2.0 - 1.0
    return [round(max(-1.0, min(1.0, ox)), 4), round(max(-1.0, min(1.0, oy)), 4)]
