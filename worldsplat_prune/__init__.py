"""WorldSplat-Prune — semantic-aware post-reconstruction Gaussian pruning.

Implements the paper method (docs/worldsplat_prune_spec.md):

* per-view class maps -> depth-aware class vote (:mod:`vote`),
* band/dead/score selection with a per-class retention budget (:mod:`prune`),
* budget-family export (:mod:`export_lod`).
"""
from __future__ import annotations

__all__ = [
    "datasets",
    "semantic_utils",
    "semantic_store",
    "frontend",
    "prep",
    "verify_alignment",
    "vote",
    "prune",
    "coverage",
    "recovery",
    "export_lod",
]
