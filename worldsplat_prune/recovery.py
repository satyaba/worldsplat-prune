"""Training-free recovery planning for a pruned 3DGS model.

The recovery pass never optimises parameters.  It uses the *original* frozen
model as a teacher, renders a small set of views, finds alpha-deficit (hole)
pixels, and re-adds a few of the deleted Gaussians whose projections land in
those holes.  A budget-neutral ``swap`` mode removes equally many redundant
survivors instead of growing the model.

This module is pure planning: the renderer and model I/O live in
``recover_model.py``.  Keeping it torch-only makes the donor scoring and the
readd/swap rules unit-testable on CPU.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence, Tuple

import torch

from . import coverage as cov
from .vote import _pixel_index, project_centers


# --------------------------------------------------------------------------- #
# view selection                                                                #
# --------------------------------------------------------------------------- #
def _camera_centers(cameras: Sequence[Any]) -> Optional[torch.Tensor]:
    centers = []
    for cam in cameras:
        c = getattr(cam, "camera_center", None)
        if c is None:
            return None
        centers.append(torch.as_tensor(c, dtype=torch.float32).reshape(-1)[:3].cpu())
    if not centers:
        return torch.zeros(0, 3)
    return torch.stack(centers)


def _fps_order(centers: torch.Tensor, k: int) -> list[int]:
    """Deterministic farthest-point sampling over camera centres."""
    n = int(centers.shape[0])
    if n == 0 or k <= 0:
        return []
    if k >= n:
        return list(range(n))
    centroid = centers.mean(dim=0)
    first = int(torch.argmax(torch.linalg.norm(centers - centroid, dim=1)).item())
    selected = [first]
    dist = torch.linalg.norm(centers - centers[first], dim=1)
    for _ in range(k - 1):
        nxt = int(torch.argmax(dist).item())
        if nxt in selected:
            # degenerate: all remaining distances zero
            remaining = [i for i in range(n) if i not in set(selected)]
            if not remaining:
                break
            nxt = remaining[0]
        selected.append(nxt)
        dist = torch.minimum(dist, torch.linalg.norm(centers - centers[nxt], dim=1))
    return selected


def _class_area(cam, store, classes: Sequence[int]) -> float:
    if store is None or not classes:
        return 0.0
    sem = store.get(cam.image_name, int(cam.image_height), int(cam.image_width))
    if sem is None:
        return 0.0
    label = sem["label"]
    if label.dim() == 3:
        label = label[0]
    cls = torch.div(label.to(torch.long), 10000, rounding_mode="floor")
    total = 0
    for c in classes:
        total += int((cls == int(c)).sum().item())
    return float(total)


def select_recovery_views(cameras: Sequence[Any], k: int, *,
                          store=None, classes: Sequence[int] = (),
                          strategy: str = "class_fps",
                          max_scan: int = 256,
                          seed: int = 0) -> list[int]:
    """Pick a deterministic set of recovery views.

    ``class_fps`` blends two goals: include views where the recovery classes
    have a large pixel footprint, and spread the rest over the camera
    trajectory with farthest-point sampling.  ``fps`` skips the class-area
    scan.  The returned indices index into ``cameras``.
    """
    n = len(cameras)
    if k <= 0 or n == 0:
        return []
    k = min(int(k), n)
    if strategy not in ("class_fps", "fps"):
        raise ValueError(f"unknown recovery view strategy {strategy!r}")

    centers = _camera_centers(cameras)
    if centers is None:
        # No camera centres: deterministic stride fallback.
        step = max(1, n // k)
        return sorted({min(i * step, n - 1) for i in range(k)})

    if strategy == "fps" or store is None or not classes:
        return sorted(_fps_order(centers, k))

    # Score a bounded, evenly-spaced subset for class area; then keep a
    # spatially diverse set with FPS and merge in the best class-area views.
    m = min(n, int(max_scan))
    scan = torch.linspace(0, n - 1, m).round().to(torch.long).unique()
    areas = torch.tensor([_class_area(cameras[int(i)], store, classes)
                          for i in scan], dtype=torch.float32)
    n_top = max(1, min(k // 2, int(scan.numel())))
    top_local = torch.argsort(-areas, stable=True)[:n_top]
    top = [int(scan[i]) for i in top_local.tolist()]

    fps = _fps_order(centers, k)
    selected = list(dict.fromkeys(top + fps))[:k]
    if len(selected) < k:
        for i in range(n):
            if i not in selected:
                selected.append(i)
                if len(selected) == k:
                    break
    return sorted(selected)


# --------------------------------------------------------------------------- #
# hole maps                                                                     #
# --------------------------------------------------------------------------- #
def alpha_deficit(alpha_orig: torch.Tensor, alpha_cur: torch.Tensor,
                  *, tau: float = 0.1) -> tuple[torch.Tensor, dict]:
    """Positive alpha deficit ``relu(orig - cur)`` and its summary stats."""
    o = alpha_orig.to(torch.float32)
    c = alpha_cur.to(torch.float32)
    if o.dim() == 3:
        o = o[0]
    if c.dim() == 3:
        c = c[0]
    if o.shape != c.shape:
        raise ValueError(f"alpha shapes differ: {tuple(o.shape)} vs {tuple(c.shape)}")
    d = (o - c).clamp_min(0.0)
    stats = {
        "hole_rate": float((d > float(tau)).to(torch.float32).mean().item())
        if d.numel() else 0.0,
        "mean_deficit": float(d.mean().item()) if d.numel() else 0.0,
        "mass": float(d.sum().item()) if d.numel() else 0.0,
    }
    return d, stats


# --------------------------------------------------------------------------- #
# donor scoring                                                                 #
# --------------------------------------------------------------------------- #
def _focal(cam) -> float:
    ks = getattr(cam, "Ks", None)
    if ks is not None:
        try:
            return float(ks[0, 0].item())
        except Exception:
            pass
    fovx = getattr(cam, "FoVx", None)
    w = float(getattr(cam, "image_width", 1.0))
    if fovx is not None:
        return 0.5 * w / max(math.tan(0.5 * float(fovx)), 1e-6)
    return 0.5 * w


def score_donors(*, xyz: torch.Tensor, scaling: torch.Tensor,
                 alpha: torch.Tensor, deleted_idx: torch.Tensor,
                 views: Sequence[Any], deficits: Sequence[torch.Tensor],
                 depths: Optional[Sequence[Optional[torch.Tensor]]] = None,
                 hole_tau: float = 0.1, depth_tol: float = 0.05,
                 chunk: int = 200_000) -> torch.Tensor:
    """Mean alpha-mass a deleted Gaussian would add in current holes.

    For each view: project the donor centre, sample the alpha deficit at the
    nearest pixel, reject donors behind the visible surface, and weight by
    ``alpha * projected_area``.  The result is one gain value per deleted
    Gaussian (same order as ``deleted_idx``).
    """
    if len(views) != len(deficits):
        raise ValueError("views and deficits must have the same length")
    if depths is not None and len(depths) != len(views):
        raise ValueError("depths must match views")
    if deleted_idx.numel() == 0:
        return torch.zeros(0, dtype=torch.float32, device=xyz.device)

    idx = deleted_idx.to(torch.long)
    d_xyz = xyz[idx].detach()
    d_scale = scaling[idx].detach()
    d_alpha = alpha.reshape(-1)[idx].detach().to(torch.float32)
    gain = torch.zeros(int(idx.numel()), dtype=torch.float32, device=xyz.device)

    for vi, cam in enumerate(views):
        u, v, w, inb = project_centers(d_xyz, cam)
        valid = inb & (w > 1e-6)
        if not valid.any():
            continue
        H = int(deficits[vi].shape[-2])
        W = int(deficits[vi].shape[-1])
        pix = _pixel_index(u, v, W, H)
        flat_d = deficits[vi].reshape(-1).to(device=xyz.device, dtype=torch.float32)
        dval = torch.zeros_like(w)
        dval[valid] = flat_d[pix[valid]]
        valid = valid & (dval > float(hole_tau))

        if depths is not None and depths[vi] is not None:
            zsurf = depths[vi].reshape(-1).to(device=xyz.device, dtype=torch.float32)
            z = torch.zeros_like(w)
            z[valid] = zsurf[pix[valid]]
            valid = valid & ((z <= 0) | (w <= z * (1.0 + float(depth_tol))))
        if not valid.any():
            continue

        area = cov.projected_area(d_scale, w, _focal(cam))
        gain += torch.where(valid, d_alpha * area * dval,
                            torch.zeros_like(gain))

    return gain / float(max(len(views), 1))


# --------------------------------------------------------------------------- #
# readd / swap selection                                                        #
# --------------------------------------------------------------------------- #
def _top_gain_per_class(gain: torch.Tensor, classes: torch.Tensor,
                        target_per_class: Mapping[int, int], *,
                        growth: float, min_gain: float = 0.0,
                        max_add_per_class: Optional[Mapping[int, int]] = None
                        ) -> torch.Tensor:
    keep = torch.zeros_like(gain, dtype=torch.bool)
    if gain.numel() == 0:
        return keep
    for c in torch.unique(classes).tolist():
        cid = int(c)
        target = int(target_per_class.get(cid, 0))
        if target <= 0 or float(growth) <= 0:
            continue
        cap = int(math.ceil(float(growth) * target))
        if max_add_per_class is not None:
            cap = min(cap, int(max_add_per_class.get(cid, 0)))
        if cap <= 0:
            continue
        m = (classes == cid) & (gain > float(min_gain))
        idx = torch.nonzero(m, as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            continue
        vals = gain[idx]
        order = torch.argsort(-vals, stable=True)[:cap]
        keep[idx[order]] = True
    return keep


def choose_readd(gain: torch.Tensor, classes: torch.Tensor, *,
                 target_per_class: Mapping[int, int],
                 growth: float = 0.03,
                 min_gain: float = 0.0,
                 max_add_per_class: Optional[Mapping[int, int]] = None
                 ) -> torch.Tensor:
    """Boolean mask over the donor list: top-gain donors per class, capped at
    ``ceil(growth * target_c)`` (and optionally a cumulative
    ``max_add_per_class``).  Deterministic (stable argsort)."""
    return _top_gain_per_class(gain, classes, target_per_class,
                               growth=growth, min_gain=min_gain,
                               max_add_per_class=max_add_per_class)


def choose_removals(survivor_score: torch.Tensor, survivor_cls: torch.Tensor,
                    survivor_band: torch.Tensor, *,
                    n_remove_per_class: Mapping[int, int]) -> torch.Tensor:
    """Boolean mask over survivors: lowest-score non-band Gaussians per class."""
    remove = torch.zeros_like(survivor_score, dtype=torch.bool)
    for c, n in dict(n_remove_per_class).items():
        n = int(n)
        if n <= 0:
            continue
        m = (~survivor_band) & (survivor_cls == int(c))
        idx = torch.nonzero(m, as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            continue
        n = min(n, int(idx.numel()))
        order = torch.argsort(survivor_score[idx], stable=True)[:n]
        remove[idx[order]] = True
    return remove


def choose_swap(gain: torch.Tensor, classes: torch.Tensor,
                survivor_score: torch.Tensor, survivor_cls: torch.Tensor,
                survivor_band: torch.Tensor, *,
                target_per_class: Mapping[int, int],
                growth: float = 0.03, min_gain: float = 0.0,
                max_add_per_class: Optional[Mapping[int, int]] = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """Budget-neutral swap: readd donors and remove equally many survivors."""
    add = choose_readd(gain, classes, target_per_class=target_per_class,
                       growth=growth, min_gain=min_gain,
                       max_add_per_class=max_add_per_class)
    counts = {}
    for c in torch.unique(classes[add]).tolist():
        counts[int(c)] = int((classes[add] == int(c)).sum().item())
    remove = choose_removals(survivor_score, survivor_cls, survivor_band,
                             n_remove_per_class=counts)
    return add, remove


# --------------------------------------------------------------------------- #
# optional B1: mass redistribution                                             #
# --------------------------------------------------------------------------- #
def _nearest_survivor_voxel(xyz_d: torch.Tensor, cls_d: torch.Tensor,
                            xyz_s: torch.Tensor, cls_s: torch.Tensor,
                            *, voxel: float) -> torch.Tensor:
    """One nearby same-class survivor per deleted point (voxel approximation).

    Returns an index into ``xyz_s`` or ``-1`` when no survivor exists in the
    3x3x3 neighbourhood.
    """
    nearest = torch.full((int(xyz_d.shape[0]),), -1, dtype=torch.long,
                         device=xyz_d.device)
    for c in torch.unique(cls_d).tolist():
        md = cls_d == int(c)
        ms = cls_s == int(c)
        if not md.any() or not ms.any():
            continue
        sd = xyz_d[md]
        ss = xyz_s[ms]
        sidx = torch.nonzero(ms, as_tuple=False).squeeze(1)
        origin = torch.minimum(sd.min(dim=0).values, ss.min(dim=0).values)
        rel_s = torch.floor((ss - origin) / float(voxel)).to(torch.long)
        rel_d = torch.floor((sd - origin) / float(voxel)).to(torch.long)
        # Cover both sets; otherwise a far deleted point can alias into a
        # valid survivor cell in the packed key space.
        dims = torch.maximum(rel_s.max(dim=0).values,
                             rel_d.max(dim=0).values) + 1
        keys_s = (rel_s[:, 0] * dims[1] + rel_s[:, 1]) * dims[2] + rel_s[:, 2]
        keys_d = (rel_d[:, 0] * dims[1] + rel_d[:, 1]) * dims[2] + rel_d[:, 2]

        order = torch.argsort(keys_s, stable=True)
        sk = keys_s[order]
        si = sidx[order]
        uniq, inv = torch.unique(sk, return_inverse=True)
        # Any survivor in the cell is an acceptable target; ``inv`` maps every
        # survivor to its cell, so a scatter keeps one valid representative.
        first = torch.zeros(int(uniq.numel()), dtype=torch.long,
                            device=xyz_s.device)
        first[inv] = torch.arange(int(si.numel()), device=xyz_s.device)
        cell_survivor = si[first]

        found = torch.zeros_like(keys_d, dtype=torch.bool)
        resolved = torch.full_like(keys_d, -1)
        offsets = [(dx, dy, dz) for dx in (-1, 0, 1)
                   for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
        for dx, dy, dz in offsets:
            nk = keys_d + dx * dims[1] * dims[2] + dy * dims[2] + dz
            p = torch.searchsorted(uniq, nk)
            ok = (p < int(uniq.numel()))
            p_clamped = p.clamp_max(max(int(uniq.numel()) - 1, 0))
            ok = ok & (uniq[p_clamped] == nk) & (~found)
            if ok.any():
                resolved[ok] = cell_survivor[p_clamped[ok]]
                found = found | ok
            if bool(found.all()):
                break

        local = torch.nonzero(md, as_tuple=False).squeeze(1)
        nearest[local] = resolved
    return nearest


def redistribute_mass(*, xyz: torch.Tensor, alpha: torch.Tensor,
                      scaling: torch.Tensor, cls: torch.Tensor,
                      keep: torch.Tensor,
                      voxel: Optional[float] = None,
                      voxel_mult: float = 2.0,
                      eta_alpha: float = 0.5,
                      eta_scale: float = 0.25,
                      max_alpha: float = 0.99
                      ) -> tuple[torch.Tensor, torch.Tensor]:
    """Transfer coverage mass from deleted Gaussians to nearby survivors.

    Returns ``(alpha_new, scaling_new)``.  This is a cheap, training-free
    compensation for small gaps; it is intentionally conservative and only
    uses one same-class survivor within a 3x3x3 voxel neighbourhood.
    """
    keep = keep.reshape(-1).to(torch.bool)
    alpha = alpha.reshape(-1).to(torch.float32)
    scaling = scaling.to(torch.float32)
    cls = cls.reshape(-1).to(torch.long)
    if keep.all() or (~keep).sum() == 0:
        return alpha.clone(), scaling.clone()

    d_idx = torch.nonzero(~keep, as_tuple=False).squeeze(1)
    s_idx = torch.nonzero(keep, as_tuple=False).squeeze(1)
    if d_idx.numel() == 0 or s_idx.numel() == 0:
        return alpha.clone(), scaling.clone()

    if voxel is None:
        voxel = cov.auto_voxel(scaling, mult=voxel_mult)
    nearest_local = _nearest_survivor_voxel(
        xyz[d_idx], cls[d_idx], xyz[s_idx], cls[s_idx], voxel=float(voxel))
    ok = nearest_local >= 0
    if not ok.any():
        return alpha.clone(), scaling.clone()

    donor = d_idx[ok]
    target = s_idx[nearest_local[ok]]
    area_d = cov.footprint(scaling[donor], "area")
    area_s = cov.footprint(scaling[target], "area").clamp_min(1e-6)
    ratio = (area_d / area_s).clamp_max(10.0)

    delta_alpha = (float(eta_alpha) * alpha[donor] * ratio)
    alpha_new = alpha.clone()
    alpha_new.index_add_(0, target, delta_alpha)
    alpha_new.clamp_(0.0, float(max_alpha))

    delta_log = (1.0 + float(eta_scale) * ratio).log()
    log_mult = torch.zeros((int(alpha.numel()), 1), dtype=torch.float32,
                           device=alpha.device)
    log_mult.index_add_(0, target, delta_log.unsqueeze(1))
    log_mult.clamp_(max=math.log(4.0))
    scaling_new = scaling * log_mult.exp()
    return alpha_new, scaling_new


__all__ = [
    "select_recovery_views",
    "alpha_deficit",
    "score_donors",
    "choose_readd",
    "choose_removals",
    "choose_swap",
    "redistribute_mass",
]
