"""Coverage / redundancy helpers for post-reconstruction pruning.

This module is deliberately pure ``torch``: it does not import the CUDA
rasterizer, the dataset adapters or the training code.  The pruning operator
uses it to answer two questions the original ``alpha * volume`` score cannot:

* how much **visible footprint** does a Gaussian have (``footprint``)?
* how **redundant** is it locally (``voxel_counts`` / ``redundancy``)?

The same voxel machinery is used to allocate a per-class deletion budget
spatially instead of taking one global top-k (``stratified_delete``).
"""
from __future__ import annotations

from typing import Mapping, Optional, Tuple

import torch


# --------------------------------------------------------------------------- #
# geometry                                                                      #
# --------------------------------------------------------------------------- #
def footprint(scaling: torch.Tensor, mode: str = "area") -> torch.Tensor:
    """Per-Gaussian visible-footprint proxy ``[N]``.

    ``volume`` is the original paper term ``s1*s2*s3``.  ``area`` uses the two
    largest axes, which approximates the projected/surface area and does not
    penalise flat ground/facade Gaussians for their tiny third axis.
    """
    s = scaling.to(torch.float32)
    if mode == "volume":
        return s.prod(dim=-1)
    if mode == "area":
        s = torch.sort(s, dim=-1, descending=True).values
        return s[..., 0] * s[..., 1]
    raise ValueError(f"unknown footprint mode {mode!r} (volume|area)")


# --------------------------------------------------------------------------- #
# voxels                                                                        #
# --------------------------------------------------------------------------- #
def voxel_keys(xyz: torch.Tensor, voxel: float, *, cls: Optional[torch.Tensor] = None,
               origin: Optional[torch.Tensor] = None
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compact integer cell keys for ``xyz``.

    Returns ``(keys, origin, dims)``.  ``cls`` adds a class channel so that
    same-cell counts stay class-aware.  The keys are compacted through
    ``torch.unique`` by the callers; the dense grid is never materialised.
    """
    xyz = xyz.to(torch.float32)
    n = int(xyz.shape[0])
    device = xyz.device
    if n == 0:
        origin = torch.zeros(3, dtype=torch.float32, device=device) if origin is None else origin
        return torch.zeros(0, dtype=torch.long, device=device), origin, torch.ones(
            3, dtype=torch.long, device=device)
    if voxel <= 0:
        raise ValueError("voxel must be positive")
    if origin is None:
        origin = xyz.min(dim=0).values
    idx = torch.floor((xyz - origin) / float(voxel)).to(torch.long)
    dims = idx.max(dim=0).values + 1
    keys = (idx[:, 0] * dims[1] + idx[:, 1]) * dims[2] + idx[:, 2]
    if cls is not None:
        cls = cls.reshape(-1).to(torch.long)
        ncls = int(cls.max().item()) + 1 if cls.numel() else 1
        keys = keys * ncls + cls
    return keys, origin, dims


def voxel_counts(xyz: torch.Tensor, voxel: float, *, cls: Optional[torch.Tensor] = None,
                 origin: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Number of same-cell (and same-class, if given) Gaussians per point.

    The returned count **includes the point itself**.
    """
    keys, _, _ = voxel_keys(xyz, voxel, cls=cls, origin=origin)
    n = int(keys.numel())
    if n == 0:
        return torch.zeros(0, dtype=torch.float32, device=xyz.device)
    uniq, inv = torch.unique(keys, return_inverse=True)
    counts = torch.zeros(int(uniq.numel()), dtype=torch.float32, device=xyz.device)
    counts.index_add_(0, inv, torch.ones(n, dtype=torch.float32, device=xyz.device))
    return counts[inv]


def auto_voxel(scaling: torch.Tensor, *, mult: float = 2.0,
               extent: Optional[float] = None, floor_div: float = 1024.0) -> float:
    """Auto voxel size in world units: ``mult * median(largest scale)``.

    A small ``extent / floor_div`` floor keeps the grid from becoming
    pathologically fine on very large scenes.
    """
    if scaling.numel() == 0:
        return 1.0
    s1 = scaling.to(torch.float32).max(dim=-1).values
    med = float(s1.median().item())
    v = max(float(mult) * med, 1e-6)
    if extent is not None and float(extent) > 0:
        v = max(v, float(extent) / float(floor_div))
    return float(v)


def redundancy(xyz: torch.Tensor, scaling: torch.Tensor, *,
               cls: Optional[torch.Tensor] = None,
               voxel: Optional[float] = None,
               kappa: float = 0.5,
               extent: Optional[float] = None,
               voxel_mult: float = 2.0
               ) -> Tuple[torch.Tensor, float]:
    """Per-Gaussian redundancy penalty ``[N]`` and the voxel size used.

    ``penalty = 1 / (1 + kappa * (count - 1))``.  A value near 1 means
    isolated (keep); a small value means locally redundant (safe to delete).
    ``kappa = 0`` disables the penalty.
    """
    if xyz is None or xyz.numel() == 0:
        n = int(scaling.shape[0])
        return torch.ones(n, dtype=torch.float32, device=scaling.device), 1.0
    if voxel is None:
        voxel = auto_voxel(scaling, mult=voxel_mult, extent=extent)
    counts = voxel_counts(xyz, float(voxel), cls=cls)
    extra = (counts - 1.0).clamp_min(0.0)
    if float(kappa) <= 0:
        pen = torch.ones_like(extra)
    else:
        pen = 1.0 / (1.0 + float(kappa) * extra)
    return pen, float(voxel)


# --------------------------------------------------------------------------- #
# stratified budget                                                             #
# --------------------------------------------------------------------------- #
def stratified_delete(contested: torch.Tensor,
                      score: torch.Tensor,
                      cls: torch.Tensor,
                      n_delete_per_class: Mapping[int, int],
                      *,
                      cell: torch.Tensor) -> torch.Tensor:
    """Delete ``n_delete_per_class[c]`` lowest-score contested Gaussians per
    class, spread across spatial cells.

    The quota per cell is proportional to its contested count (largest
    remainder rounding), so every neighbourhood is thinned by roughly the same
    fraction instead of one global top-k concentrating deletions in a
    low-score subregion.
    """
    contested = contested.reshape(-1).to(torch.bool)
    score = score.reshape(-1).to(torch.float32)
    cls = cls.reshape(-1).to(torch.long)
    cell = cell.reshape(-1).to(torch.long)
    delete = torch.zeros_like(contested)

    for cid, r in dict(n_delete_per_class).items():
        r = int(r)
        if r <= 0:
            continue
        m = contested & (cls == int(cid))
        c_total = int(m.sum().item())
        if c_total == 0:
            continue
        r = min(r, c_total)

        idx = torch.nonzero(m, as_tuple=False).squeeze(1)
        c_cell = cell[idx]
        c_score = score[idx]

        # stable sort by score, then by cell -> per-cell ascending score order
        o = torch.argsort(c_score, stable=True)
        o = o[torch.argsort(c_cell[o], stable=True)]
        order = idx[o]
        sorted_cells = cell[order]

        uniq, inv, counts = torch.unique(sorted_cells, return_inverse=True,
                                         return_counts=True)
        raw = float(r) * counts.to(torch.float32) / float(c_total)
        base = torch.floor(raw).to(torch.long)
        rem = raw - base.to(torch.float32)
        need = r - int(base.sum().item())
        quota = base
        if need > 0:
            # unique() is sorted, so stable argsort ties break by cell key
            ord_rem = torch.argsort(-rem, stable=True)
            quota[ord_rem[:need]] += 1

        starts = torch.cumsum(counts, dim=0) - counts
        positions = torch.arange(int(order.numel()), device=order.device)
        rank = positions - starts[inv]
        chosen = order[rank < quota[inv]]
        delete[chosen] = True

    return delete


# --------------------------------------------------------------------------- #
# recovery helpers                                                              #
# --------------------------------------------------------------------------- #
def projected_area(scaling: torch.Tensor, depth: torch.Tensor,
                   focal: float) -> torch.Tensor:
    """Approximate on-screen splat area in pixels: ``s1*s2*(f/z)^2``."""
    s = torch.sort(scaling.to(torch.float32), dim=-1, descending=True).values
    area = s[..., 0] * s[..., 1]
    z = depth.to(torch.float32).clamp_min(1e-6)
    return area * (float(focal) ** 2) / (z * z)


__all__ = [
    "footprint",
    "voxel_keys",
    "voxel_counts",
    "auto_voxel",
    "redundancy",
    "stratified_delete",
    "projected_area",
]
