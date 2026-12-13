"""Dataset preparation helpers for WorldSplat-Prune.

Nothing here is imported by the vote/operator; these are one-off tools that turn
a raw capture into the layout the trainer/pruner expect::

    <dataset>/
      images/            # undistorted RGB frames
      sparse/0/          # COLMAP model, PINHOLE camera (required by the rasterizer)
      semantic_composite/ # class-only SegFormer maps (worldsplat_prune.frontend.segformer)
      depths/            # optional per-view depth maps for --depth_dir

See ``docs/datasets.md`` for the end-to-end driver.
"""
from __future__ import annotations

__all__ = ["hloc_sfm", "scene_io", "ingest_gauu", "train_uavid_segformer",
           "citygaussian"]
