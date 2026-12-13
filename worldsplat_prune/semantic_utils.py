"""Geometric utilities over canonical segment maps and per-view depth.

The vote pass consumes per-view class maps ``L_v`` (ids, ``0 == void``) and,
optionally, a per-view depth map. This module holds the small cv2/numpy
primitives shared by the vote, the adaptive store and the evaluation path:

* id-map resize (nearest, never interpolated),
* boundary mask + Euclidean distance transform of a label map,
* depth-discontinuity mask + distance transform (the geometry-edge term),
* id/depth image IO.

Nothing here imports torch, so the pure helpers are CPU-testable.
"""
from __future__ import annotations

import numpy as np

# Image extensions accepted by the label/depth loaders.
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

# Geometry-edge term defaults (paper §3.3). ``edge_tol`` is relative to the
# nearer of the two depths; ``edge_abs_tol`` is the absolute floor.
DEFAULT_EDGE_TOL = 0.05
DEFAULT_EDGE_ABS_TOL = 0.02


def resize_ids(label: np.ndarray, H: int, W: int) -> np.ndarray:
    """Nearest-neighbor resize of an id map. Ids must never be interpolated."""
    import cv2

    label = np.asarray(label)
    if label.shape == (H, W):
        return label.astype(np.int32)
    return cv2.resize(label.astype(np.int32), (W, H),
                      interpolation=cv2.INTER_NEAREST).astype(np.int32)


def resize_depth(depth: np.ndarray, H: int, W: int) -> np.ndarray:
    """Nearest-neighbor resize of a depth map (no interpolation across edges)."""
    import cv2

    depth = np.asarray(depth, dtype=np.float32)
    if depth.shape == (H, W):
        return depth
    return cv2.resize(depth, (W, H),
                      interpolation=cv2.INTER_NEAREST).astype(np.float32)


def boundary_mask(label: np.ndarray) -> np.ndarray:
    """True where a pixel is adjacent to a different segment id."""
    lab = np.asarray(label)
    b = np.zeros(lab.shape, dtype=bool)
    b[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    b[:, 1:] |= lab[:, :-1] != lab[:, 1:]
    b[:-1, :] |= lab[:-1, :] != lab[1:, :]
    b[1:, :] |= lab[:-1, :] != lab[1:, :]
    return b


def distance_transform(label: np.ndarray):
    """Euclidean distance (px) to the nearest segment boundary; 0 on boundary.

    Returns ``(dt, boundary)`` with ``dt`` float32 ``[H, W]``.
    """
    import cv2

    b = boundary_mask(label)
    src = (~b).astype(np.uint8)  # distanceTransform measures to nearest zero pixel
    dt = cv2.distanceTransform(src, cv2.DIST_L2, 3).astype(np.float32)
    return dt, b


def depth_edge_mask(depth: np.ndarray, *, edge_tol: float = DEFAULT_EDGE_TOL,
                    abs_tol: float = DEFAULT_EDGE_ABS_TOL,
                    occlusion_only: bool = False) -> np.ndarray:
    """Boolean ``[H, W]`` mask of depth discontinuities (paper §3.3).

    A pixel is an edge when its depth differs from a 4-neighbour by more than
    ``max(abs_tol, edge_tol * min(|d_p|, |d_q|))`` — a relative threshold so one
    tolerance works across depth scales. Invalid pixels (``depth <= 0``) never
    form edges. With ``occlusion_only`` only the *nearer* side of a jump is
    marked (the occluding silhouette: wires, railings, canopies).
    """
    d = np.asarray(depth, dtype=np.float32)
    valid = d > 0
    edge = np.zeros(d.shape, dtype=bool)

    def _acc(a_idx, b_idx):
        a = d[a_idx]
        b = d[b_idx]
        ok = valid[a_idx] & valid[b_idx]
        thr = np.maximum(float(abs_tol), float(edge_tol) * np.minimum(a, b))
        diff = b - a
        if occlusion_only:
            edge[a_idx] |= (diff > thr) & ok          # a nearer, b farther
            edge[b_idx] |= (-diff > thr) & ok         # b nearer, a farther
        else:
            m = (np.abs(diff) > thr) & ok
            edge[a_idx] |= m
            edge[b_idx] |= m

    _acc((slice(None), slice(None, -1)), (slice(None), slice(1, None)))   # x
    _acc((slice(None, -1), slice(None)), (slice(1, None), slice(None)))   # y
    return edge


def distance_transform_from_mask(mask: np.ndarray) -> np.ndarray:
    """Euclidean distance (px) to the nearest ``True`` pixel of ``mask``.

    ``0`` on the mask; ``inf`` where the mask is empty (no boundary to be near).
    """
    import cv2

    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.full(mask.shape, np.inf, dtype=np.float32)
    src = (~mask).astype(np.uint8)  # distanceTransform measures to nearest zero
    return cv2.distanceTransform(src, cv2.DIST_L2, 3).astype(np.float32)


def geometry_distance_transform(depth: np.ndarray, *,
                                edge_tol: float = DEFAULT_EDGE_TOL,
                                abs_tol: float = DEFAULT_EDGE_ABS_TOL,
                                occlusion_only: bool = False):
    """``(dt_geom, edge_mask)`` from a per-view depth map (paper §3.3).

    ``dt_geom`` is the distance (px) to the nearest depth discontinuity; invalid
    pixels (``depth <= 0``) are ``inf`` so they never protect. A thin depth ridge
    therefore gives ``dt_geom = 0`` along it, letting the band catch structures
    the class map misses.
    """
    d = np.asarray(depth, dtype=np.float32)
    valid = d > 0
    edge = depth_edge_mask(d, edge_tol=edge_tol, abs_tol=abs_tol,
                           occlusion_only=occlusion_only)
    if not edge.any():
        return np.full(d.shape, np.inf, dtype=np.float32), edge
    dt = distance_transform_from_mask(edge)
    dt = np.where(valid, dt, np.inf).astype(np.float32)
    return dt, edge


def read_ids(path) -> np.ndarray:
    """Read a label image as ``int32`` ids.

    Uses PIL (not cv2) so palette (``mode='P'``) PNGs yield palette *indices*
    rather than BGR colours, and 16-bit PNGs round-trip without truncation.
    """
    from PIL import Image

    arr = np.array(Image.open(path))
    if arr.ndim == 3:  # defensive: collapse unexpected multi-channel labels
        arr = arr[..., 0]
    return arr.astype(np.int32)


def read_depth(path) -> np.ndarray:
    """Read a per-view depth map as ``float32 [H, W]``.

    Supports ``.npy`` (preferred: no dtype/scale loss) and integer/float image
    formats via PIL. Values are camera-space depth ``z``; ``0`` means invalid.
    The edge threshold is relative, so raw units (metres, scene units) are fine.
    """
    path = str(path)
    if path.lower().endswith(".npy"):
        arr = np.load(path)
    else:
        from PIL import Image

        arr = np.array(Image.open(path))
    arr = np.asarray(arr)
    if arr.ndim == 3:  # defensive: first channel
        arr = arr[..., 0]
    return arr.astype(np.float32)


__all__ = [
    "IMAGE_EXTS",
    "DEFAULT_EDGE_TOL",
    "DEFAULT_EDGE_ABS_TOL",
    "resize_ids",
    "resize_depth",
    "boundary_mask",
    "distance_transform",
    "depth_edge_mask",
    "distance_transform_from_mask",
    "geometry_distance_transform",
    "read_ids",
    "read_depth",
]
