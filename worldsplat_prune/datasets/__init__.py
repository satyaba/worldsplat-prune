"""Label adapter registry.

The paper's primary label source is the class-only SegFormer/UAVid maps written
under ``<DATASET_DIR>/semantic_composite`` and consumed by the ``composite``
adapter. The operator is agnostic to how those maps were produced; alternative
label sources can be added as new adapters without touching the vote/operator.
"""
from __future__ import annotations

from .base import LabelAdapter
from .composite import CompositeLabelAdapter

_ADAPTERS = {
    "composite": CompositeLabelAdapter,
}


def get_adapter(name: str, dataset_dir, cfg=None) -> LabelAdapter:
    """Build a label adapter by registry name (default: ``composite``)."""
    key = (name or "composite").lower()
    if key not in _ADAPTERS:
        raise KeyError(f"unknown label adapter '{name}'. available: {sorted(_ADAPTERS)}")
    return _ADAPTERS[key](dataset_dir, cfg)


__all__ = ["LabelAdapter", "CompositeLabelAdapter", "get_adapter"]
