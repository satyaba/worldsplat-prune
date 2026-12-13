"""Per-view semantic store.

Wraps a :class:`~worldsplat_prune.datasets.base.LabelAdapter` and, for a given
``image_name`` at the camera's training resolution, returns the canonical
segment map plus its Euclidean boundary distance transform, cached on device.

The store is keyed by ``image_name`` -- exactly the field stored on
``scene.cameras.Camera`` (``cameras.py:33``) -- so **no change to the Camera
constructor is required**.

Depth is deliberately *not* handled here: the vote pass owns the per-view depth
map (rendered inverse depth or ``--depth_dir``) and computes the geometry-edge
term in the same loop (paper §3.3).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from . import semantic_utils as su
from .datasets.base import LabelAdapter


class SemanticStore:
    def __init__(self, adapter: LabelAdapter, device: str = "cuda", cache_dir=None,
                 cache_size: int = 8):
        self.adapter = adapter
        self.device = device
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._mem: dict = {}
        # The vote visits each view once, so an unbounded cache only leaks GPU
        # memory on large scenes (thousands of views). Keep it small.
        self.cache_size = int(cache_size)

    def get(self, image_name: str, H: int, W: int):
        """Return ``{"label", "dt"}`` tensors on device.

        ``label`` is ``int32 [H, W]`` (0 == void); ``dt`` is ``float32 [H, W]``
        (Euclidean distance to the nearest class boundary, 0 on the boundary).
        """
        key = (image_name, int(H), int(W))
        if self.cache_size > 0 and key in self._mem:
            return self._mem[key]

        lab = self.adapter.load(image_name)
        if lab is None:
            return None

        lab = su.resize_ids(lab, H, W)
        dt, _ = su.distance_transform(lab)

        out = {
            "label": torch.as_tensor(lab, device=self.device),
            "dt": torch.as_tensor(dt, device=self.device),
        }
        if self.cache_size > 0:
            if len(self._mem) >= self.cache_size:
                self._mem.pop(next(iter(self._mem)))
            self._mem[key] = out
        return out

    def label(self, image_name: str) -> np.ndarray | None:
        """Native-resolution canonical ids, for precompute/verification."""
        return self.adapter.load(image_name)

    def meta(self) -> dict:
        return self.adapter.meta()


__all__ = ["SemanticStore"]
