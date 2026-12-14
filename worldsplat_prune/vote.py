"""Post-hoc, depth-aware label lifting onto 3D Gaussians — the class-vote pass.

The SegFormer/UAVid front-end (paper §3.1) produces a per-view class map ``L_v``
(a class-only composite id, ``0 == void``). This module re-projects those 2D maps
onto the Gaussian centres of an already-trained model and reduces them into a
per-Gaussian semantic signature consumed by the pruning operator.

Mechanism (paper §3.2–§3.3):

* membership — ``render`` (default): a Gaussian is a member of a view when the
  rasterizer gives it a footprint (``radii > 0``); ``project`` (preview/ablation):
  its centre lands inside the image rectangle;
* pixel lookup — the centre is projected through ``cam.full_proj_transform`` and
  ``L_v``/``dt`` are sampled at the nearest pixel;
* **occlusion** (default on) — a depth-aware lifting guard: a sample is dropped
  when the Gaussian is behind the visible surface at its pixel, i.e.
  ``1/z_g < (1 - depth_tol) * ref(p_g)``, where ``ref`` is the rasterizer's
  α-weighted inverse depth (or a per-pixel z-buffer of the centres under
  ``project``);
* **mask-margin** (default 0) — drop samples within ``mask_margin`` px of a
  class boundary;
* **geometry-edge term** (default on) — a second boundary distance from depth
  discontinuities: ``dt_geom`` is the distance to the nearest depth jump. The
  depth source is, in order, ``depth_dir`` files, an adapter ``load_depth``
  hook, or the rasterizer's rendered inverse depth. ``boundary_dist`` is
  ``min(d_class, d_geom) / dt_norm`` so a thin depth ridge can protect a
  Gaussian the class map leaves void;
* vote — ``majority`` (default): argmax over the per-Gaussian id histogram,
  ties -> void; ``first``: the first non-void id (view order deterministic,
  sorted by ``image_name``).

Output bundle (paper §3.2): ``seg``, ``purity``, ``boundary_dist``, ``n_views``
and ``meta``. Finalization: ``min_views`` (default 3) -> below it ``seg = 0``
and ``purity = 0``; never-seen (or seen only in void) -> ``seg = 0``,
``purity = 0``, ``boundary_dist = 1.0`` (conservative "interior", so the band
does not protect it).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence

import numpy as np
import torch

from . import semantic_utils as su

# Hyperparameters fixed by the paper.
DEFAULT_DT_NORM = 100.0      # px scaling for `d_i`: dt_norm px -> d_i = 1
DEFAULT_MIN_VIEWS = 3        # minimum views with a sample
DEFAULT_DEPTH_TOL = 0.02     # relative tolerance on inverse depth for occlusion
DEFAULT_EDGE_TOL = su.DEFAULT_EDGE_TOL
DEFAULT_EDGE_ABS_TOL = su.DEFAULT_EDGE_ABS_TOL
_OFFSET = 1 << 32            # packing base for (gaussian, label) keys
_DEPTH_EXTS = (".npy", ".png", ".tif", ".tiff", ".bmp")


# --------------------------------------------------------------------------- #
# bundle                                                                        #
# --------------------------------------------------------------------------- #
@dataclass
class VoteBundle:
    """Per-Gaussian semantic signature. All tensors are detached."""

    seg: torch.Tensor                     # long [N]
    purity: torch.Tensor                  # float [N]
    boundary_dist: torch.Tensor           # float [N]
    n_views: torch.Tensor                 # long [N]
    meta: dict = field(default_factory=dict)
    # Fraction of in-frame views where the Gaussian survives the occlusion /
    # mask filters (1.0 for never-seen Gaussians). Used by the coverage-aware
    # score; optional so older callers/tests remain valid.
    front_frac: Optional[torch.Tensor] = None

    @property
    def n_gaussians(self) -> int:
        return int(self.seg.shape[0])

    def summary(self) -> str:
        """One-line diagnostic (the 'is this scene usable at all' readout)."""
        m = self.meta
        occl = "occl" if m.get("occlusion") else "no-occl"
        edge = (f"edge={m.get('edge_source')}" if m.get("edge_term")
                else "edge=off")
        return (f"vote[{m.get('visibility')}/{m.get('vote')}/{occl}/{edge}] "
                f"N={self.n_gaussians} visible={m.get('n_visible')} "
                f"labeled={m.get('n_labeled')} "
                f"mean_purity={m.get('mean_purity'):.3f}")


# --------------------------------------------------------------------------- #
# camera order + projection                                                     #
# --------------------------------------------------------------------------- #
def order_cameras(cameras: Sequence[Any], order: str = "sorted") -> List[Any]:
    """Deterministic view order for the vote (``first`` depends on order)."""
    if order == "sorted":
        return sorted(cameras, key=lambda c: c.image_name)
    if order == "given":
        return list(cameras)
    raise ValueError(f"unknown camera order {order!r} (sorted|given)")


def project_centers(xyz: torch.Tensor, cam: Any):
    """Project Gaussian centres into ``cam`` pixels.

    Uses ``cam.full_proj_transform`` (4x4, world -> clip) exactly as the
    rasterizer does, then the perspective divide and the NDC -> pixel map.
    Returns ``(u, v, depth, in_bounds)``; ``u``/``v`` are float pixels,
    ``depth`` is the clip-space ``w`` (positive in front of the camera), and
    ``in_bounds`` is ``depth > 0`` **and** the centre inside the image.
    """
    M = cam.full_proj_transform.to(device=xyz.device, dtype=xyz.dtype)
    ones = xyz.new_ones((xyz.shape[0], 1))
    h = torch.cat([xyz, ones], dim=1)              # [N, 4]
    p = h @ M                                       # [N, 4]
    w = p[:, 3]
    in_front = w > 1e-6
    safe = torch.where(in_front, w, torch.ones_like(w))
    ndc = p[:, :3] / safe[:, None]
    W = float(cam.image_width)
    H = float(cam.image_height)
    u = (ndc[:, 0] * 0.5 + 0.5) * W
    v = (ndc[:, 1] * 0.5 + 0.5) * H
    in_bounds = in_front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u, v, w, in_bounds


def _pixel_index(u, v, W, H):
    """Clamped nearest-pixel flat index and a validity mask for ``(u, v)``."""
    ui = torch.round(u).long().clamp_(0, W - 1)
    vi = torch.round(v).long().clamp_(0, H - 1)
    return vi * W + ui


def _gather_flat(flat: torch.Tensor, idx: torch.Tensor, mask: torch.Tensor,
                 dtype: torch.dtype) -> torch.Tensor:
    """``flat[idx]`` where ``mask``; 0 elsewhere. Returns ``[N]`` of ``dtype``."""
    out = torch.zeros(idx.shape, dtype=dtype, device=idx.device)
    if mask.any():
        out[mask] = flat[idx[mask]].to(dtype)
    return out


def pixel_min_invdepth(u, v, w, mask, H: int, W: int) -> torch.Tensor:
    """Per-pixel **maximum inverse depth** (nearest surface) from centres.

    A cheap z-buffer over the projected Gaussian centres: for every pixel, the
    largest ``1/z`` among the masked Gaussians. Used as the occlusion reference
    under ``project`` visibility (or whenever a rendered depth map is
    unavailable). Returns a float ``[H, W]`` map (0 where no member projects).
    """
    Npix = H * W
    idx = _pixel_index(u, v, W, H)
    minz = torch.full((Npix,), float("inf"), dtype=torch.float32, device=u.device)
    if mask.any():
        minz.scatter_reduce_(0, idx[mask], w[mask].to(torch.float32), reduce="amin")
    invd = torch.where(torch.isfinite(minz),
                       1.0 / minz.clamp_min(1e-12),
                       torch.zeros_like(minz))
    return invd.reshape(H, W)


# --------------------------------------------------------------------------- #
# visibility                                                                    #
# --------------------------------------------------------------------------- #
class _RenderPipe:
    """Minimal stand-in for ``arguments.PipelineParams`` for ``render()``."""

    debug = False
    antialiasing = False
    compute_cov3D_python = False
    convert_SHs_python = False


def make_render_fn(gaussians, pipe=None, bg=None) -> Callable[[Any], tuple]:
    """Build the ``render``-visibility provider: ``cam -> (radii, invdepth)``.

    ``invdepth`` is the rasterizer's α-weighted inverse-depth map (``[H, W]``),
    used for the occlusion test and as the default geometry-edge depth source.
    Imported lazily so this module stays importable without the CUDA rasterizer.

    The vote only needs ``radii`` and rendered depth, **not** RGB.  Passing a
    constant ``override_color`` avoids ``GaussianModel.get_features()``, which
    otherwise concatenates the DC and SH-rest tensors into a fresh
    ``[N, 16, 3]`` tensor for every view.  On a large CityGaussian model that
    temporary is several GiB and is the dominant cause of OOMs during the vote.
    """
    from gaussian_renderer import render as _render

    if pipe is None:
        pipe = _RenderPipe()
    if bg is None:
        bg = torch.zeros(3, dtype=torch.float32, device=gaussians.get_xyz.device)

    xyz = gaussians.get_xyz
    flat_color = torch.zeros((xyz.shape[0], 3), dtype=xyz.dtype, device=xyz.device)

    @torch.no_grad()
    def fn(cam: Any):
        # override_color -> colors_precomp, so the renderer never materialises
        # the concatenated SH feature tensor.
        pkg = _render(cam, gaussians, pipe, bg, override_color=flat_color)
        return pkg["radii"], pkg.get("depth")

    return fn


# --------------------------------------------------------------------------- #
# depth source for the geometry-edge term                                       #
# --------------------------------------------------------------------------- #
def _resolve_depth_path(depth_dir, image_name: str) -> Optional[Path]:
    base = Path(depth_dir)
    stem = Path(image_name).stem
    for ext in _DEPTH_EXTS:
        p = base / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def _edge_depth_map(store, cam, ref_map, visibility: str, depth_dir,
                    H: int, W: int):
    """Return ``(depth[H, W] float32, source)`` for the edge term, or ``(None, None)``.

    Precedence: ``depth_dir`` > adapter ``load_depth`` > rendered inverse depth.
    """
    if depth_dir:
        p = _resolve_depth_path(depth_dir, cam.image_name)
        if p is not None:
            return su.resize_depth(su.read_depth(p), H, W), "file"

    load_depth = getattr(getattr(store, "adapter", None), "load_depth", None)
    if load_depth is not None:
        d = load_depth(cam.image_name)
        if d is not None:
            return su.resize_depth(d, H, W), "file"

    if visibility == "render" and ref_map is not None:
        ref = ref_map.detach().to(torch.float32).cpu().numpy()
        if ref.ndim == 3:
            ref = ref[0]
        depth = np.where(ref > 0, 1.0 / np.clip(ref, 1e-12, None), 0.0)
        return depth.astype(np.float32), "render"

    return None, None


# --------------------------------------------------------------------------- #
# reduction                                                                     #
# --------------------------------------------------------------------------- #
def _reduce_majority(vote_idx: torch.Tensor, vote_lab: torch.Tensor, n: int):
    """Argmax id per Gaussian (ties -> void). Returns ``(seg, topcount)``."""
    seg = torch.zeros(n, dtype=torch.long, device=vote_idx.device)
    topcount = torch.zeros(n, dtype=torch.long, device=vote_idx.device)
    if vote_idx.numel() == 0:
        return seg, topcount
    keys = vote_idx.to(torch.int64) * _OFFSET + vote_lab.to(torch.int64)
    uniq, counts = torch.unique(keys, return_counts=True)
    gi = uniq // _OFFSET
    gl = uniq % _OFFSET
    # per-gaussian maximum count, then the pair(s) that reach it
    maxc = torch.zeros(n, dtype=torch.long, device=gi.device)
    maxc.scatter_reduce_(0, gi, counts, reduce="amax")
    topcount = maxc
    is_max = counts == maxc[gi]
    n_max = torch.zeros(n, dtype=torch.long, device=gi.device)
    n_max.index_add_(0, gi, is_max.to(torch.long))
    # a gaussian is decided only when its top count is unique (no tie)
    winner = is_max & (n_max[gi] == 1)
    seg[gi[winner]] = gl[winner]
    return seg, topcount


# --------------------------------------------------------------------------- #
# main pass                                                                     #
# --------------------------------------------------------------------------- #
def vote_classes_over_views(gaussians, cameras, store, *,
                            visibility: str = "render",
                            vote: str = "majority",
                            dt_norm: float = DEFAULT_DT_NORM,
                            min_views: int = DEFAULT_MIN_VIEWS,
                            occlusion: bool = True,
                            depth_tol: float = DEFAULT_DEPTH_TOL,
                            mask_margin: float = 0.0,
                            edge_tol: float = DEFAULT_EDGE_TOL,
                            edge_abs_tol: float = DEFAULT_EDGE_ABS_TOL,
                            edge_occlusion_only: bool = False,
                            depth_dir: Optional[str] = None,
                            chunk: int = 200_000,
                            camera_order: str = "sorted",
                            empty_cache_every: int = 0,
                            label_stride: int = 0,
                            render_fn: Optional[Callable[[Any], Any]] = None,
                            pipe=None, bg=None) -> VoteBundle:
    """Recompute the per-Gaussian semantic signature from per-view maps.

    Parameters
    ----------
    gaussians
        A loaded ``GaussianModel`` (only ``get_xyz`` is read).
    cameras
        The view list the vote may see -- **train-only**.
    store
        A :class:`~worldsplat_prune.semantic_store.SemanticStore`; ``get``
        yields ``{"label", "dt"}`` on device.
    visibility
        ``"render"`` (default; footprint ``radii > 0``) or ``"project"``
        (preview/ablation; centre in frame).
    vote
        ``"majority"`` (default) or ``"first"`` (ablation).
    occlusion, depth_tol
        Depth-aware lifting guard (default on, τ = 0.02).
    mask_margin
        Drop samples within this many px of a class boundary (0 disables).
    edge_tol, edge_abs_tol, edge_occlusion_only
        Geometry-edge term (paper §3.3). ``edge_tol = 0`` disables it.
    depth_dir
        Optional per-view depth directory; overrides rendered depth.
    dt_norm, min_views
        Normalizer for ``d_i`` and the minimum support.
    chunk
        Gaussian-chunk size for the sample/accumulate step (memory bound).
    camera_order
        ``"sorted"`` (deterministic, default) or ``"given"``.
    empty_cache_every
        If > 0 and running on CUDA, call ``torch.cuda.empty_cache()`` every
        this many views. Used to limit allocator fragmentation on long scenes.
    label_stride
        Composite-id stride (``class = id // stride``).  When > 0, majority
        votes are grouped by **class** and the emitted id is the canonical
        class-only composite ``class * stride + 1``.  This bounds the histogram
        to the number of classes; instance-tagged maps would otherwise grow an
        ``N x K`` tensor with every new instance and OOM on large scenes.
        ``0`` keeps raw ids (used by the CPU unit tests and non-composite
        adapters).
    render_fn, pipe, bg
        For ``visibility="render"``: an injected ``cam -> (radii, invdepth)``
        provider (a bare ``radii`` tensor is also accepted), or a
        ``PipelineParams`` and background colour to build one.
    """
    if visibility not in ("render", "project"):
        raise ValueError(f"unknown visibility {visibility!r} (render|project)")
    if vote not in ("first", "majority"):
        raise ValueError(f"unknown vote {vote!r} (first|majority)")

    xyz_all = gaussians.get_xyz.detach()
    N = int(xyz_all.shape[0])
    device = xyz_all.device

    cams = order_cameras(cameras, camera_order)

    # O(N) streaming accumulators.
    tot = torch.zeros(N, dtype=torch.long, device=device)
    void = torch.zeros(N, dtype=torch.long, device=device)
    dt_sum = torch.zeros(N, dtype=torch.float32, device=device)
    edge_sum = torch.zeros(N, dtype=torch.float32, device=device)
    n_edge = torch.zeros(N, dtype=torch.long, device=device)
    top1 = torch.zeros(N, dtype=torch.long, device=device)
    top1_cnt = torch.zeros(N, dtype=torch.long, device=device)
    n_inframe = torch.zeros(N, dtype=torch.long, device=device)
    n_front = torch.zeros(N, dtype=torch.long, device=device)

    if visibility == "render" and render_fn is None:
        render_fn = make_render_fn(gaussians, pipe=pipe, bg=bg)

    # Majority votes are accumulated as a compact per-Gaussian histogram
    # (N x K, K = number of observed labels, ~9 for class-only maps) instead of
    # storing every (gaussian, label) sample for all views.  The old list +
    # torch.cat/torch.unique path was O(views * visible Gaussians) and OOMed on
    # long scenes.
    label_to_col: dict[int, int] = {}
    label_ids: list[int] = []
    counts = torch.zeros((N, 0), dtype=torch.int32, device=device)

    n_processed = 0
    n_occluded = 0
    n_masked = 0
    n_edge_views = 0
    edge_sources: set = set()
    edge_enabled = float(edge_tol) > 0.0

    for vi, cam in enumerate(cams):
        sem = store.get(cam.image_name, int(cam.image_height), int(cam.image_width))
        if sem is None:
            continue
        n_processed += 1
        label_map = sem["label"]
        dt_map = sem["dt"]
        H, W = int(label_map.shape[0]), int(label_map.shape[1])

        # Project every centre once per view (also the z-buffer for `project`).
        u_all, v_all, w_all, inb_all = project_centers(xyz_all, cam)

        if visibility == "render":
            with torch.no_grad():
                out = render_fn(cam)
            if isinstance(out, tuple):
                radii_all, invdepth = out
            else:
                radii_all, invdepth = out, None
            counted_all = radii_all > 0
        else:
            invdepth = None
            counted_all = inb_all

        # A sample has a pixel only where the centre is in frame.
        has_pixel_all = counted_all & inb_all

        # The rendered depth map is shared by the occlusion filter and the
        # geometry-edge term, so keep it even when occlusion is disabled.
        ref_map = None
        if invdepth is not None:
            ref_map = invdepth
            if ref_map.dim() == 3:                   # rasterizer returns [1,H,W]
                ref_map = ref_map[0]
            ref_map = ref_map.to(torch.float32)
        elif occlusion:
            ref_map = pixel_min_invdepth(u_all, v_all, w_all,
                                         has_pixel_all, H, W)

        # Geometry-edge distance transform (paper §3.3), once per view.
        edge_map = None
        if edge_enabled:
            depth_map, source = _edge_depth_map(
                store, cam, ref_map, visibility, depth_dir, H, W)
            if depth_map is not None:
                dtg, _ = su.geometry_distance_transform(
                    depth_map, edge_tol=edge_tol, abs_tol=edge_abs_tol,
                    occlusion_only=edge_occlusion_only)
                edge_map = torch.as_tensor(dtg, device=device)
                n_edge_views += 1
                edge_sources.add(source)

        flat_label = label_map.reshape(-1)
        flat_dt = dt_map.reshape(-1)
        flat_ref = ref_map.reshape(-1) if ref_map is not None else None
        flat_edge = edge_map.reshape(-1) if edge_map is not None else None

        for start in range(0, N, chunk):
            stop = min(start + chunk, N)
            u = u_all[start:stop]
            counted = counted_all[start:stop]
            if not counted.any():
                continue
            idx = _pixel_index(u, v_all[start:stop], W, H)
            sample_ok = counted & inb_all[start:stop]
            # Visibility denominator: in-frame members before any filter.
            n_inframe[start:stop] += sample_ok.to(torch.long)

            lab = _gather_flat(flat_label, idx, sample_ok, torch.long)
            if label_stride > 0:
                # Collapse (class, instance) composites to class-only ids
                # before voting.  Class-only input is unchanged; instance
                # input stops the histogram from growing without bound.
                cls = torch.where(lab > 0, lab // int(label_stride),
                                  torch.zeros_like(lab))
                lab = torch.where(cls > 0,
                                  cls * int(label_stride) + 1,
                                  torch.zeros_like(lab))
            dtv = _gather_flat(flat_dt, idx, sample_ok, torch.float32)

            if mask_margin > 0.0:
                # silhouettes are where front-end masks are generous; drop rim
                # samples rather than let background inherit the object id.
                rim = sample_ok & (dtv < mask_margin)
                if rim.any():
                    n_masked += int(rim.sum().item())
                    counted = counted & ~rim
                    sample_ok = sample_ok & ~rim
                if not counted.any():
                    continue

            if occlusion and flat_ref is not None:
                ref = _gather_flat(flat_ref, idx, sample_ok, torch.float32)
                gi = 1.0 / w_all[start:stop].clamp_min(1e-12)
                # behind the surface (smaller 1/z) -> occluded, dropped entirely
                occluded = sample_ok & (ref > 0) & (gi < ref * (1.0 - depth_tol))
                if occluded.any():
                    n_occluded += int(occluded.sum().item())
                    counted = counted & ~occluded
                    sample_ok = sample_ok & ~occluded
                if not counted.any():
                    continue

            # Visibility numerator: samples that survived mask + occlusion.
            n_front[start:stop] += counted.to(torch.long)
            tot[start:stop] += counted.to(torch.long)
            lab_sel = counted & (lab > 0)
            void_sel = counted & (lab == 0)
            void[start:stop] += void_sel.to(torch.long)
            dt_sum[start:stop] += torch.where(lab_sel, dtv, torch.zeros_like(dtv))

            if flat_edge is not None:
                # geometry edge term: finite where depth is valid
                dtg = _gather_flat(flat_edge, idx, sample_ok, torch.float32)
                gvalid = sample_ok & torch.isfinite(dtg)
                edge_sum[start:stop] += torch.where(gvalid, dtg,
                                                    torch.zeros_like(dtg))
                n_edge[start:stop] += gvalid.to(torch.long)

            if vote == "first":
                t1 = top1[start:stop]
                new = lab_sel & (t1 == 0)
                t1[new] = lab[new]
                match = lab_sel & (lab == t1)
                top1_cnt[start:stop] += match.to(torch.long)

            if vote == "majority" and lab_sel.any():
                gidx = torch.nonzero(lab_sel, as_tuple=False).squeeze(1) + start
                labels = lab[lab_sel].to(torch.long)
                for lab_val in torch.unique(labels).tolist():
                    if lab_val not in label_to_col:
                        label_to_col[lab_val] = len(label_ids)
                        label_ids.append(int(lab_val))
                        counts = torch.cat(
                            [counts, torch.zeros((N, 1), dtype=torch.int32,
                                                 device=device)], dim=1)
                    col = label_to_col[lab_val]
                    mask = labels == int(lab_val)
                    counts[gidx[mask], col] += 1

        if (int(empty_cache_every) > 0 and device.type == "cuda"
                and (vi + 1) % int(empty_cache_every) == 0):
            torch.cuda.empty_cache()

    n_lab = tot - void
    seen = tot > 0
    keep = tot >= int(min_views)

    # ---- vote reduction -------------------------------------------------- #
    if vote == "majority":
        if counts.shape[1] == 0:
            seg_raw = torch.zeros(N, dtype=torch.long, device=device)
            topcount = torch.zeros(N, dtype=torch.long, device=device)
        else:
            topcount, topcol = counts.max(dim=1)
            topcount = topcount.to(torch.long)
            # A Gaussian is decided only when its top count is unique; ties
            # and never-voted Gaussians remain void.
            is_max = counts == topcount.to(counts.dtype).unsqueeze(1)
            n_max = is_max.sum(dim=1)
            winner = (n_max == 1) & (topcount > 0)
            label_t = torch.tensor(label_ids, dtype=torch.long, device=device)
            seg_raw = torch.zeros(N, dtype=torch.long, device=device)
            seg_raw[winner] = label_t[topcol[winner]]
        numer = topcount.to(torch.float32)
    else:
        seg_raw = top1
        numer = top1_cnt.to(torch.float32)

    del counts  # free the N x K histogram before the downstream O(N) maps

    seg = torch.where(keep, seg_raw, torch.zeros_like(seg_raw))
    denom = tot.to(torch.float32).clamp_min(1.0)
    purity = torch.where(seg > 0, numer / denom, torch.zeros_like(denom))
    d_class = torch.where(n_lab > 0,
                          dt_sum / (n_lab.to(torch.float32) * float(dt_norm)),
                          torch.ones(N, dtype=torch.float32, device=device))
    d_class = d_class.clamp_(0.0, 1.0)
    edge_active = n_edge_views > 0
    if edge_active:
        # min(class-edge, geometry-edge): a thin depth ridge can protect a
        # Gaussian the class map leaves void.
        d_geom = torch.where(n_edge > 0,
                             edge_sum / (n_edge.to(torch.float32) * float(dt_norm)),
                             torch.ones(N, dtype=torch.float32, device=device))
        d = torch.minimum(d_class, d_geom).clamp_(0.0, 1.0)
    else:
        d = d_class

    # Front-surface visibility fraction; never-seen -> 1.0 (do not add an
    # extra penalty on top of the void purity/mask finalisation).
    front_frac = torch.where(
        n_inframe > 0,
        n_front.to(torch.float32) / n_inframe.clamp_min(1).to(torch.float32),
        torch.ones(N, dtype=torch.float32, device=device),
    )

    n_labeled = int((seg > 0).sum().item())
    n_seen = int(seen.sum().item())
    if not edge_sources:
        edge_source = "none"
    elif len(edge_sources) == 1:
        edge_source = next(iter(edge_sources))
    else:
        edge_source = "mixed"
    meta = {
        "visibility": visibility,
        "vote": vote,
        "occlusion": bool(occlusion),
        "depth_tol": float(depth_tol),
        "mask_margin": float(mask_margin),
        "edge_tol": float(edge_tol),
        "edge_abs_tol": float(edge_abs_tol),
        "edge_occlusion_only": bool(edge_occlusion_only),
        "edge_term": bool(edge_active),
        "edge_source": edge_source,
        "n_edge_views": int(n_edge_views),
        "camera_order": camera_order,
        "view_order": [c.image_name for c in cams],
        "n_views_processed": n_processed,
        "n_occluded": n_occluded,
        "n_masked": n_masked,
        "dt_norm": float(dt_norm),
        "min_views": int(min_views),
        "n_gaussians": N,
        "n_visible": n_seen,
        "n_labeled": n_labeled,
        "mean_purity": float(purity[seg > 0].mean()) if n_labeled else 0.0,
        "n_inframe_total": int(n_inframe.sum().item()),
        "n_front_total": int(n_front.sum().item()),
        "mean_front_frac": float(front_frac.mean().item()) if N else 0.0,
    }

    return VoteBundle(seg=seg, purity=purity, boundary_dist=d, n_views=tot,
                      meta=meta, front_frac=front_frac)


__all__ = [
    "VoteBundle",
    "vote_classes_over_views",
    "order_cameras",
    "project_centers",
    "pixel_min_invdepth",
    "make_render_fn",
    "DEFAULT_DT_NORM",
    "DEFAULT_MIN_VIEWS",
    "DEFAULT_DEPTH_TOL",
    "DEFAULT_EDGE_TOL",
    "DEFAULT_EDGE_ABS_TOL",
]
