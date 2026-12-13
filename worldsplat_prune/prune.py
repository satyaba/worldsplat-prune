"""Post-reconstruction semantic-aware pruning operator (paper §3.3–§3.4).

Given a loaded (frozen) 3DGS model and the per-Gaussian :class:`VoteBundle`, this
decides **which Gaussians to delete** to hit a per-class retention budget while
preserving semantic structure. It is a pure planning step — it produces a keep
mask + a report; applying it (subsetting and writing a PLY) and scoring the
result are separate (see the ``prune_model.py`` driver).

Pipeline (paper §3.3):

1. **Band** — protect Gaussians with ``d_i < δ_i``. ``δ`` is a scalar (default
   0.04) or a class-conditioned table (ablation).
2. **Dead** — hard-remove ``α_i < ε`` or ``max_j s_ij > 0.1·S_e``, unless the
   Gaussian is band-protected.
3. **Score** — higher = keep:
   ``c_i = (α_i · Π_j s_ij) · (1 − λ(1 − ρ_i^γ))``.
4. **Per-class budget** (paper §3.4) — for class ``c`` with original count
   ``N_c`` and retention fraction ``f_c``:
   ``target_c = round(f_c·N_c)``;
   ``r_c = min(max(A_c − max(target_c, P_c), 0), C_c)``;
   delete the ``r_c`` lowest-scoring contested Gaussians of the class.
   ``A_c`` is alive, ``P_c`` band-protected, ``C_c = A_c \\ P_c`` the contested
   set. ``N_target = Σ_c target_c``.

``use_band``, ``use_purity``, ``strength`` (λ), ``curve`` (γ), ``band`` and the
class fraction table are the ablation surface. ``random_control`` replaces the
score by noise (the random structure bar).
"""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Optional, Union

import torch

# Hyperparameters fixed by the paper.
DEFAULT_BAND = 0.04          # normalized `d_i` threshold == 4 px at dt_norm=100
DEFAULT_EPSILON = 0.005      # alpha floor (the trainer's prune call)
DEFAULT_STRENGTH = 0.5       # λ, semantic strength
DEFAULT_CURVE = 1.0          # γ, purity curve
DEFAULT_EXTENT_FRAC = 0.1    # max(s) > 0.1 * cameras_extent -> dead
DEFAULT_KEEP_FRAC = 0.5      # f_0 for classes not listed
# Composite `(class, instance)` stride; keep in sync with
# ``worldsplat_prune.datasets.composite.COMPOSITE_STRIDE``. Defined here so this
# module stays a pure-torch import (no cv2/numpy via the dataset package).
DEFAULT_STRIDE = 10_000

# The band threshold δ: a scalar (default, all classes) or a `{class_id: δ}`
# table (ablation).
BandSpec = Union[float, Mapping[int, float]]


# --------------------------------------------------------------------------- #
# score                                                                         #
# --------------------------------------------------------------------------- #
def geometry_backbone(alpha: torch.Tensor, scaling: torch.Tensor) -> torch.Tensor:
    """``α · Π s`` — volume-weighted opacity. ``[N]``."""
    return alpha.reshape(-1).to(torch.float32) * scaling.to(torch.float32).prod(dim=-1)


def semantic_confidence(purity: torch.Tensor, strength: float = DEFAULT_STRENGTH,
                        curve: float = DEFAULT_CURVE) -> torch.Tensor:
    """Bounded ``conf = 1 − λ·(1 − ρ^γ) ∈ [1−λ, 1]``."""
    p = purity.reshape(-1).to(torch.float32).clamp(0.0, 1.0)
    return 1.0 - float(strength) * (1.0 - p.pow(float(curve)))


def score_gaussians(alpha, scaling, purity, *, strength=DEFAULT_STRENGTH,
                    curve=DEFAULT_CURVE, use_purity=True) -> torch.Tensor:
    """The keep-score: geometry, optionally times the confidence."""
    geom = geometry_backbone(alpha, scaling)
    if not use_purity:
        return geom
    return geom * semantic_confidence(purity, strength, curve)


# --------------------------------------------------------------------------- #
# band (δ)                                                                      #
# --------------------------------------------------------------------------- #
def parse_band_class(values) -> dict:
    """Parse ``--band_class`` tokens into a ``{class_id: δ}`` table.

    Each token is either a ``class:delta`` pair (repeatable) or the path of a
    JSON object ``{class_id: delta}``. A token that names an existing ``.json``
    file is always read as JSON; otherwise a ``class:delta`` pair is expected.
    """
    table: dict = {}
    for tok in values or []:
        tok = str(tok).strip()
        if not tok:
            continue
        if tok.lower().endswith(".json") or os.path.exists(tok):
            with open(tok, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, Mapping):
                raise ValueError(f"band_class JSON must be an object: {tok}")
            for k, v in data.items():
                table[int(k)] = float(v)
        else:
            if ":" not in tok:
                raise ValueError(
                    f"band_class token must be 'class:delta' or a JSON path: {tok!r}")
            k, v = tok.split(":", 1)
            table[int(k)] = float(v)
    return table


def band_delta(seg: torch.Tensor, table: Mapping[int, float], default: float,
               *, stride: int = DEFAULT_STRIDE, device=None) -> torch.Tensor:
    """Per-Gaussian δ ``[N]`` from a ``{class_id: δ}`` table.

    The class id is ``seg // stride`` (the class half of the composite id).
    Classes absent from ``table`` get ``default`` (the scalar δ).
    """
    if int(stride) <= 0:
        raise ValueError("stride must be positive")
    cls = torch.div(seg, int(stride), rounding_mode="floor")
    delta = torch.full(cls.shape, float(default), dtype=torch.float32,
                       device=device if device is not None else cls.device)
    for c, v in table.items():
        delta[cls == int(c)] = float(v)
    return delta


# --------------------------------------------------------------------------- #
# plan                                                                          #
# --------------------------------------------------------------------------- #
@dataclass
class PrunePlan:
    """The gate membership, the keep/delete decision and the count contract."""

    keep: torch.Tensor                        # bool [N]
    delete: torch.Tensor                      # bool [N]
    band: torch.Tensor                        # bool [N]
    dead: torch.Tensor                        # bool [N]
    protected: torch.Tensor                   # bool [N]
    contested: torch.Tensor                   # bool [N]
    score: torch.Tensor                       # float [N]
    n_before: int
    n_after: int
    k_dead: int
    k_contested: int
    n_protected: int
    n_target: int
    reachable_floor: bool
    reachable_ceiling: bool
    class_stats: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def report(self) -> dict:
        removed = self.n_before - self.n_after
        contested_share = self.k_contested / removed if removed else 0.0
        return {
            "n_before": self.n_before,
            "n_after": self.n_after,
            "n_target": self.n_target,
            "k_dead": self.k_dead,
            "k_contested": self.k_contested,
            "contested_share": contested_share,
            "effectively_geometry_only": self.k_contested == 0,
            "n_protected": self.n_protected,
            "n_band": int(self.band.sum().item()),
            "budget": "per_class",
            "reachable_floor": self.reachable_floor,
            "reachable_ceiling": self.reachable_ceiling,
            "removed": removed,
            "band": self.meta.get("band"),
            "band_class": self.meta.get("band_class", {}),
            "keep_frac": self.meta.get("keep_frac"),
            "keep_frac_class": self.meta.get("keep_frac_class", {}),
            "class_stats": self.class_stats,
        }


def _delete_lowest(mask: torch.Tensor, score: torch.Tensor, k: int) -> torch.Tensor:
    """Return a ``delete`` bool mask selecting the ``k`` lowest scores in ``mask``."""
    delete = torch.zeros_like(mask)
    if k <= 0:
        return delete
    idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
    if idx.numel() == 0:
        return delete
    k = min(int(k), int(idx.numel()))
    chosen = torch.topk(score[idx], k, largest=False).indices
    delete[idx[chosen]] = True
    return delete


def plan_pruning(alpha, scaling, *, boundary_dist, seg, purity,
                 extent: float,
                 keep_frac: float = DEFAULT_KEEP_FRAC,
                 keep_frac_class: Optional[Mapping[int, float]] = None,
                 band: BandSpec = DEFAULT_BAND,
                 epsilon: float = DEFAULT_EPSILON,
                 strength: float = DEFAULT_STRENGTH,
                 curve: float = DEFAULT_CURVE,
                 use_band: bool = True,
                 use_purity: bool = True,
                 dead_extent_frac: float = DEFAULT_EXTENT_FRAC,
                 random_control: bool = False,
                 seed: int = 0,
                 stride: int = DEFAULT_STRIDE) -> PrunePlan:
    """Plan a pruning pass (paper §3.3–§3.4). Pure tensors; device-agnostic.

    Parameters
    ----------
    alpha, scaling
        Loaded geometry: opacity ``α [N]`` (post-sigmoid) and scales ``s [N, 3]``
        (post-exp).
    boundary_dist, seg, purity
        The :class:`~worldsplat_prune.vote.VoteBundle` fields.
    extent
        ``scene.cameras_extent`` — the scale-prune reference.
    keep_frac, keep_frac_class
        Per-class retention fractions ``f_c``. Unlisted classes use
        ``keep_frac`` (default 0.5). An empty table is the uniform-budget
        ablation.
    band, epsilon, strength, curve
        Paper hyperparameters. ``band`` is a scalar δ (default) or a
        ``{class_id: δ}`` table (ablation).
    use_band, use_purity
        Control-matrix switches. ``False``/``False`` is the geometry-only
        control.
    random_control
        Replace the score by noise (the random structure bar).
    stride
        Composite-to-class divisor (``class = seg // stride``).
    """
    alpha = alpha.reshape(-1).to(torch.float32)
    scaling = scaling.to(torch.float32)
    d = boundary_dist.reshape(-1).to(torch.float32)
    seg = seg.reshape(-1)
    purity = purity.reshape(-1).to(torch.float32)
    N = int(alpha.shape[0])
    device = alpha.device

    # ---- (1) band gate --------------------------------------------------- #
    if isinstance(band, Mapping):
        band_table = {int(k): float(v) for k, v in band.items()}
        band_default = float(DEFAULT_BAND)
        delta = band_delta(seg, band_table, band_default, stride=stride,
                           device=device)
        band_mask = (d < delta) if use_band else torch.zeros(N, dtype=torch.bool,
                                                            device=device)
    else:
        band_table = {}
        band_default = float(band)
        band_mask = (d < band_default) if use_band else torch.zeros(
            N, dtype=torch.bool, device=device)
    protected = band_mask

    # ---- (2) dead gate --------------------------------------------------- #
    max_scale = scaling.max(dim=-1).values
    dead_raw = ((alpha < float(epsilon))
                | (max_scale > float(dead_extent_frac) * float(extent)))
    dead = dead_raw & ~band_mask                              # band overrides dead
    contested = (~protected) & (~dead)

    k_dead = int(dead.sum().item())
    n_protected = int((protected & ~dead).sum().item())
    alive = ~dead

    # ---- (3) score ------------------------------------------------------- #
    if random_control:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        score = torch.rand(N, generator=gen).to(device)
    else:
        score = score_gaussians(alpha, scaling, purity, strength=strength,
                                curve=curve, use_purity=use_purity)

    # ---- (4) per-class budget ------------------------------------------- #
    table = {int(k): float(v) for k, v in (keep_frac_class or {}).items()}
    cls = torch.div(seg, int(stride), rounding_mode="floor")
    keep = alive.clone()
    class_stats: list = []
    n_target = 0
    reachable_floor = True
    reachable_ceiling = True

    for c in torch.unique(cls):
        cid = int(c.item())
        m = cls == cid
        n_c = int(m.sum().item())
        if n_c == 0:
            continue
        frac = float(table.get(cid, keep_frac))
        target_c = int(round(frac * n_c))
        n_target += target_c

        alive_c = m & alive
        prot_c = m & protected & alive
        cont_c = alive_c & ~protected
        A_c = int(alive_c.sum().item())
        P_c = int(prot_c.sum().item())
        C_c = int(cont_c.sum().item())

        r_c = min(max(A_c - max(target_c, P_c), 0), C_c)
        if r_c > 0:
            keep[_delete_lowest(cont_c, score, r_c)] = False

        floor_breach = P_c > target_c
        ceiling_breach = A_c < target_c
        reachable_floor = reachable_floor and not floor_breach
        reachable_ceiling = reachable_ceiling and not ceiling_breach
        class_stats.append({
            "class_id": cid,
            "frac": frac,
            "n_original": n_c,
            "target": target_c,
            "alive": A_c,
            "protected": P_c,
            "contested": C_c,
            "deleted": r_c,
            "kept": int((keep & m).sum().item()),
            "floor_breach": bool(floor_breach),
            "ceiling_breach": bool(ceiling_breach),
        })

    k_contested = int((contested & ~keep).sum().item())
    n_after = int(keep.sum().item())
    delete_mask = ~keep

    return PrunePlan(
        keep=keep, delete=delete_mask, band=band_mask, dead=dead,
        protected=protected, contested=contested, score=score,
        n_before=N, n_after=n_after, k_dead=k_dead, k_contested=k_contested,
        n_protected=n_protected, n_target=n_target,
        reachable_floor=reachable_floor, reachable_ceiling=reachable_ceiling,
        class_stats=class_stats,
        meta={"use_band": use_band, "use_purity": use_purity,
              "strength": float(strength), "curve": float(curve),
              "band": band_default, "band_class": band_table,
              "keep_frac": float(keep_frac),
              "keep_frac_class": table,
              "epsilon": float(epsilon),
              "extent": float(extent), "stride": int(stride),
              "random_control": bool(random_control)})


def jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    """Jaccard of two boolean masks (the kept-set-movement diagnostic)."""
    a = a.reshape(-1).to(torch.bool)
    b = b.reshape(-1).to(torch.bool)
    union = int((a | b).sum().item())
    if union == 0:
        return 1.0
    return int((a & b).sum().item()) / union


__all__ = [
    "PrunePlan",
    "plan_pruning",
    "score_gaussians",
    "geometry_backbone",
    "semantic_confidence",
    "band_delta",
    "parse_band_class",
    "jaccard",
    "DEFAULT_BAND",
    "DEFAULT_EPSILON",
    "DEFAULT_STRENGTH",
    "DEFAULT_CURVE",
    "DEFAULT_KEEP_FRAC",
    "DEFAULT_STRIDE",
]
