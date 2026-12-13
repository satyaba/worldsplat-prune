"""Class-only composite label adapter — the SegFormer front-end's ``L_v``.

The primary label source is a SegFormer trained on UAVid (paper §3.1), which
writes one class map per view. The canonical per-view map is a **class-only
composite** id

    composite_id = class_id * STRIDE + 1              (0 == void)

so the downstream operator recovers the class with ``class_id = seg // STRIDE``
(paper §3.4, ``M = 10000``). The same encoding also supports ``(class,
instance)`` maps with ``instance > 1``; the paper's method uses class-only
labels.

Layout (``label_dir`` from ``cfg`` or ``<DATASET_DIR>/semantic_composite``)::

    <DATASET_DIR>/semantic_composite/<stem>.npy       # int32 composite ids

Class ids are consistent by construction. ``.npy`` is preferred because
composite ids exceed the 16-bit range of PNG id maps; integer images are
accepted for smaller labelings.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .. import semantic_utils as su
from .base import LabelAdapter

# Class ids start at 1; instance ids ``1..STRIDE-1`` fit under each class.
COMPOSITE_STRIDE = 10_000


# --------------------------------------------------------------------------- #
# pure encoding                                                                 #
# --------------------------------------------------------------------------- #
def encode(class_ids, instance_ids, *, stride: int = COMPOSITE_STRIDE) -> np.ndarray:
    """Pack ``(class_id, instance_id)`` into a composite id map.

    A composite is void (``0``) where either half is void, so a Gaussian is
    labelled only when both the class and the instance are known.
    """
    cls = np.asarray(class_ids, dtype=np.int64)
    inst = np.asarray(instance_ids, dtype=np.int64)
    if cls.shape != inst.shape:
        raise ValueError(f"class/instance shape mismatch: {cls.shape} vs {inst.shape}")
    valid = (cls > 0) & (inst > 0)
    if (inst >= stride).any():
        raise ValueError(f"instance ids must be < stride ({stride})")
    out = np.zeros(cls.shape, dtype=np.int32)
    out[valid] = (cls[valid] * stride + inst[valid]).astype(np.int32)
    return out


# --------------------------------------------------------------------------- #
# id-map IO (int32 ``.npy`` or integer image)                                   #
# --------------------------------------------------------------------------- #
def read_composite_map(path: str | Path) -> np.ndarray:
    """Read a composite map from ``.npy`` (int32) or an integer image."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path).astype(np.int32)
    return su.read_ids(path)


def write_composite_map(path: str | Path, ids: np.ndarray) -> None:
    """Write a composite map; ``.npy`` is lossless for ids beyond 16 bits."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = np.asarray(ids, dtype=np.int32)
    if path.suffix.lower() == ".npy":
        np.save(path, ids)
    else:  # integer image (only safe while every id fits uint16)
        from PIL import Image

        if ids.size and int(ids.max()) > np.iinfo(np.uint16).max:
            raise ValueError(
                "composite ids exceed uint16; write a .npy instead of an image")
        Image.fromarray(ids.astype(np.uint16)).save(path)


# --------------------------------------------------------------------------- #
# adapter                                                                       #
# --------------------------------------------------------------------------- #
class CompositeLabelAdapter(LabelAdapter):
    """Consume per-frame class-only (or composite) id maps."""

    name = "composite"

    def __init__(self, dataset_dir, cfg=None):
        super().__init__(dataset_dir, cfg)

        label_dir = self.cfg.get("label_dir")
        if label_dir:
            p = Path(label_dir)
            self.label_dir = p if p.is_absolute() else (self.dataset_dir / p)
        else:
            self.label_dir = self.dataset_dir / "semantic_composite"
        self.stride = int(self.cfg.get("stride", COMPOSITE_STRIDE))

        if not self.label_dir.exists():
            raise FileNotFoundError(f"composite labels not found: {self.label_dir}")

        self._index: Dict[str, Path] = {}
        for p in sorted(self.label_dir.iterdir()):
            if not p.is_file():
                continue
            if p.stem.endswith("point_labels"):     # skip composite_point_labels.npy
                continue
            if p.suffix.lower() == ".npy" or p.suffix.lower() in {
                    ".png", ".tif", ".tiff", ".bmp"}:
                self._index.setdefault(p.stem, p)

    def resolve(self, image_name: str):
        return self._index.get(Path(image_name).stem)

    def load(self, image_name: str):
        p = self.resolve(image_name)
        if p is None:
            return None
        return read_composite_map(p).astype(np.int32)

    def meta(self) -> dict:
        return {
            "name": self.name,
            "source": "class-only composite (class_id * stride + 1)",
            "num_frames": len(self._index),
            "label_dir": str(self.label_dir),
            "stride": self.stride,
        }


__all__ = [
    "COMPOSITE_STRIDE",
    "encode",
    "read_composite_map",
    "write_composite_map",
    "CompositeLabelAdapter",
]
