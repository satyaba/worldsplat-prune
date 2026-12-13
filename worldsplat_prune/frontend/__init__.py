"""SegFormer/UAVid class-only front-end (paper §3.1)."""
from __future__ import annotations

from .segformer import (
    CLASS_ONLY_STRIDE,
    NUM_CLASSES,
    UAVID_CLASSES,
    UAVID_CLASS_IDS,
    SegFormerSegmenter,
    label_dataset,
    to_composite,
    write_class_maps,
)

__all__ = [
    "UAVID_CLASSES", "UAVID_CLASS_IDS", "NUM_CLASSES", "CLASS_ONLY_STRIDE",
    "to_composite", "write_class_maps", "SegFormerSegmenter", "label_dataset",
]
