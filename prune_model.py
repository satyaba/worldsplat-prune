"""Post-reconstruction pruning driver: label -> vote -> prune -> PLY.

Loads an already-trained 3DGS model, lifts the per-view SegFormer/UAVid classes
onto its Gaussians (:mod:`worldsplat_prune.vote`), plans a semantic-aware pruning
pass (:mod:`worldsplat_prune.prune`) and writes a pruned PLY (plus the plan
report) so :mod:`eval_worldsplat` can score it.

    # semantic per-class budget + depth edge term (defaults)
    python prune_model.py -m <model_dir> --label_adapter composite \
        --keep_frac 0.5 --keep_frac_class 1:0.9 --keep_frac_class 2:0.4 \
        --out_dir <model_dir>/pruned_semantic

    # geometry-only control (no band, no purity, no edge term)
    python prune_model.py -m <model_dir> --label_adapter composite \
        --keep_frac 0.5 --no_band --no_purity --edge_tol 0 \
        --out_dir <model_dir>/pruned_geom

    # structure bar
    python prune_model.py -m <model_dir> --label_adapter composite \
        --keep_frac 0.5 --random --edge_tol 0 --out_dir <model_dir>/pruned_random

    # plan only, no PLY
    python prune_model.py -m <model_dir> --label_adapter composite --dry_run
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from argparse import ArgumentParser

import numpy as np
import torch
from torch import nn

from arguments import ModelParams, PipelineParams, get_combined_args
from scene import Scene
from scene.gaussian_model import GaussianModel
from utils.general_utils import safe_state

from worldsplat_prune import export_lod
from worldsplat_prune import prune as prune_mod
from worldsplat_prune import semantic_utils as su
from worldsplat_prune import vote_cache as vc
from worldsplat_prune.datasets import get_adapter
from worldsplat_prune.semantic_store import SemanticStore
from worldsplat_prune.vote import vote_classes_over_views


def _fill_model_defaults(dataset) -> None:
    """Give a vanilla (upstream graphdeco) cfg_args the fields this fork reads.

    ``ModelParams`` is built with ``sentinel=True`` (defaults ``None``) on
    purpose, expecting ``cfg_args`` to supply them; when a checkpoint ships no
    ``cfg_args`` (like the CityGaussian zips) they would stay ``None``, so fill
    any ``None`` with the fork's defaults here.
    """
    for k, v in {"images": "images", "depths": "", "resolution": -1,
                 "white_background": False, "train_test_exp": False,
                 "eval": False, "data_device": "cuda", "sh_degree": 3}.items():
        if getattr(dataset, k, None) is None:
            setattr(dataset, k, v)


def _subset_model(src: GaussianModel, keep: torch.Tensor) -> GaussianModel:
    """A new ``GaussianModel`` holding only the kept Gaussians (for save_ply)."""
    out = GaussianModel(src.max_sh_degree)
    out.active_sh_degree = src.active_sh_degree
    out._xyz = nn.Parameter(src._xyz[keep].detach().clone())
    out._features_dc = nn.Parameter(src._features_dc[keep].detach().clone())
    out._features_rest = nn.Parameter(src._features_rest[keep].detach().clone())
    out._opacity = nn.Parameter(src._opacity[keep].detach().clone())
    out._scaling = nn.Parameter(src._scaling[keep].detach().clone())
    out._rotation = nn.Parameter(src._rotation[keep].detach().clone())
    return out


def _default_tag(a) -> str:
    kind = "random" if a.random else (
        "geom" if (a.no_band and a.no_purity) else
        ("coverage" if getattr(a, "method", "paper") == "coverage"
         else "semantic"))
    return f"pruned_{kind}_k{a.keep_frac:g}"


def _resolve_band(a):
    """The operator's ``band`` argument: a scalar δ, or a ``{class: δ}`` table.

    ``--band_class`` tokens (``class:delta`` pairs and/or a JSON path) build the
    table; when unset — or empty — the scalar ``--band`` (default 0.04) is used,
    so the scalar δ remains the method default and class-conditioned δ is an
    ablation.
    """
    tokens = getattr(a, "band_class", None)
    if tokens:
        table = prune_mod.parse_band_class(tokens)
        if table:
            return table
    return a.band


def _load_scene_no_images(dataset, iteration, load_features=True):
    """Load the Gaussians + a lightweight camera list from ``sparse/0``.

    The vote only needs camera poses/intrinsics, the label maps and the Gaussian
    centres — not the RGB frames. ``Scene`` loads every image onto the GPU, which
    is tens of GB for a multi-thousand-view scene, so this builds ``MiniCam``s
    straight from the COLMAP model instead.
    """
    import math
    from types import SimpleNamespace

    import numpy as np

    from utils.system_utils import searchForMaxIteration
    from utils.graphics_utils import getWorld2View2, getProjectionMatrix
    from scene.cameras import MiniCam
    from worldsplat_prune.prep import scene_io as sio

    gaussians = GaussianModel(dataset.sh_degree)
    pc_dir = os.path.join(dataset.model_path, "point_cloud")
    it = searchForMaxIteration(pc_dir) if iteration in (None, -1) else iteration
    gaussians.load_ply(os.path.join(pc_dir, f"iteration_{it}", "point_cloud.ply"),
                       load_features=load_features)

    scene_io = sio.load_colmap_scene(os.path.join(dataset.source_path, "sparse", "0"))
    cams, centers = [], []
    for c in scene_io.cameras:
        W, H = int(c.width), int(c.height)
        fovx = 2.0 * math.atan(0.5 * W / c.fx)
        fovy = 2.0 * math.atan(0.5 * H / c.fy)
        wvt = torch.tensor(getWorld2View2(c.R_wc.T, c.t_wc)).transpose(0, 1).cuda()
        proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx,
                                   fovY=fovy).transpose(0, 1).cuda()
        fpt = (wvt.unsqueeze(0).bmm(proj.unsqueeze(0))).squeeze(0)
        cam = MiniCam(W, H, fovy, fovx, 0.01, 100.0, wvt, fpt)
        cam.image_name = c.name
        cams.append(cam)
        centers.append(cam.camera_center.detach().cpu().numpy())
    centers = np.stack(centers)
    radius = float(np.linalg.norm(centers - centers.mean(0), axis=1).max())

    scene = SimpleNamespace(cameras_extent=radius, loaded_iter=int(it),
                            getTrainCameras=lambda: cams, getTestCameras=lambda: [])
    return gaussians, scene


def load_model_and_scene(dataset, iteration, a):
    """Load the frozen model + cameras without running the vote pass."""
    dataset.depths = ""
    _fill_model_defaults(dataset)

    if getattr(a, "no_images", False):
        # `--vote_only` never reads SH features: the renderer uses
        # override_color, so skip the multi-GB feature tensors entirely.
        gaussians, scene = _load_scene_no_images(
            dataset, iteration, load_features=not getattr(a, "vote_only", False))
    else:
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    cams = scene.getTrainCameras()
    if cams:
        c0 = cams[0]
        print(f"[prune] camera 0: {int(c0.image_width)}x{int(c0.image_height)} "
              f"| {len(cams)} train cameras")
    print(f"[prune] {gaussians.get_xyz.shape[0]} gaussians | "
          f"{len(cams)} train cameras | extent {scene.cameras_extent:.3f} | "
          f"sh_features={'loaded' if getattr(gaussians, '_features_dc', None) is not None else 'skipped'}")
    return gaussians, scene


def _model_ply_path(dataset, scene) -> str:
    return os.path.join(dataset.model_path, "point_cloud",
                        f"iteration_{int(scene.loaded_iter)}", "point_cloud.ply")


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", os.path.dirname(os.path.abspath(__file__)),
             "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def _runtime_meta() -> dict:
    """GPU / torch / git provenance stored in every prune report."""
    out = {"git_sha": _git_sha()}
    try:
        out["torch"] = torch.__version__
        out["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info()
            out["gpu_total_gib"] = round(total / 2 ** 30, 2)
    except Exception:
        pass
    return out


def _vote_params(a) -> dict:
    """The vote-pass arguments that determine the cached bundle."""
    return {
        "visibility": getattr(a, "visibility", "render"),
        "vote": getattr(a, "vote", "majority"),
        "dt_norm": float(getattr(a, "dt_norm", 100.0)),
        "min_views": int(getattr(a, "min_views", 3)),
        "occlusion": not bool(getattr(a, "no_occlusion", False)),
        "depth_tol": float(getattr(a, "depth_tol", 0.02)),
        "mask_margin": float(getattr(a, "mask_margin", 0.0)),
        "edge_tol": float(getattr(a, "edge_tol", su.DEFAULT_EDGE_TOL)),
        "edge_abs_tol": float(getattr(a, "edge_abs_tol", su.DEFAULT_EDGE_ABS_TOL)),
        "edge_occlusion_only": bool(getattr(a, "edge_occlusion_only", False)),
        "depth_dir": str(getattr(a, "depth_dir", "") or ""),
        "camera_order": "sorted",
        "label_adapter": str(getattr(a, "label_adapter", "composite") or "composite"),
        "label_dir": str(getattr(a, "label_dir", "") or ""),
        "no_images": bool(getattr(a, "no_images", False)),
    }


def _adapter_stride(dataset, a) -> int:
    """Composite stride of the active label adapter (0 = raw ids)."""
    try:
        adapter = get_adapter(a.label_adapter, dataset.source_path,
                              {"label_dir": a.label_dir or None})
        return int(getattr(adapter, "stride", 0) or 0)
    except Exception:
        return 0


def _vote_fingerprint(dataset, a, gaussians, scene) -> dict:
    """Identity of everything that contributes to a vote bundle."""
    label_dir = (getattr(a, "label_dir", None)
                 or os.path.join(dataset.source_path, "semantic_composite"))
    sparse_dir = os.path.join(dataset.source_path, "sparse", "0")
    cams = scene.getTrainCameras()
    depth_dir = getattr(a, "depth_dir", None)

    model = vc.file_identity(_model_ply_path(dataset, scene),
                             hash_contents=True, cache_hash=True)
    model = {k: model[k] for k in ("path", "size", "sha256")
             if k in model}
    model["n_gaussians"] = int(gaussians.get_xyz.shape[0])
    data = {
        "source_path": os.path.abspath(dataset.source_path),
        "sparse": vc.dir_identity(sparse_dir),
        "labels": vc.dir_identity(label_dir, suffixes=vc._LABEL_SUFFIXES),
    }
    if depth_dir:
        data["depth_dir"] = vc.dir_identity(depth_dir)
    cameras = {
        "n": len(cams),
        "names_digest": vc.digest_strings(c.image_name for c in cams),
    }
    vote = _vote_params(a)
    vote["label_stride"] = _adapter_stride(dataset, a)
    return vc.build_fingerprint(model=model, dataset=data, cameras=cameras,
                                vote=vote, git_sha=_git_sha())


def compute_vote_bundle(gaussians, scene, dataset, pipe, a):
    """Run the expensive per-view semantic vote once."""
    cams = scene.getTrainCameras()
    adapter = get_adapter(a.label_adapter, dataset.source_path,
                          {"label_dir": a.label_dir or None})
    store = SemanticStore(adapter, device="cuda")
    print(f"[prune] label adapter: {adapter.meta()}")
    stride = int(getattr(adapter, "stride", 0) or 0)

    bundle = vote_classes_over_views(
        gaussians, cams, store,
        visibility=a.visibility, vote=a.vote, dt_norm=a.dt_norm,
        min_views=a.min_views, occlusion=not a.no_occlusion,
        depth_tol=a.depth_tol, mask_margin=a.mask_margin,
        edge_tol=getattr(a, "edge_tol", su.DEFAULT_EDGE_TOL),
        edge_abs_tol=getattr(a, "edge_abs_tol", su.DEFAULT_EDGE_ABS_TOL),
        edge_occlusion_only=getattr(a, "edge_occlusion_only", False),
        depth_dir=getattr(a, "depth_dir", None),
        camera_order="sorted", empty_cache_every=10,
        label_stride=stride, pipe=pipe)
    print("[prune] " + bundle.summary())
    return bundle


def load_or_compute_bundle(gaussians, scene, dataset, pipe, a):
    """Load a matching cached vote bundle, or compute and persist a new one."""
    cache_dir = getattr(a, "vote_bundle_cache", None)
    if not cache_dir:
        return compute_vote_bundle(gaussians, scene, dataset, pipe, a)

    fp = _vote_fingerprint(dataset, a, gaussians, scene)
    if vc.is_valid(cache_dir, fp):
        arrays = vc.load_arrays(cache_dir)
        n = int(gaussians.get_xyz.shape[0])
        if int(arrays["seg"].shape[0]) != n:
            raise RuntimeError(
                f"vote cache {cache_dir} has {arrays['seg'].shape[0]} rows but "
                f"the model has {n} Gaussians; refusing to reuse it")
        meta = vc.load_meta(cache_dir)
        bundle = vc.arrays_to_bundle(arrays, meta,
                                     device=gaussians.get_xyz.device)
        bundle.meta = dict(meta)
        bundle.meta["cache"] = {"dir": str(cache_dir), "key": fp["key"],
                                "hit": True}
        print(f"[prune] vote cache hit: {cache_dir} (key {fp['key'][:12]})")
        print("[prune] " + bundle.summary())
        return bundle

    print(f"[prune] vote cache miss: {cache_dir} (key {fp['key'][:12]})")
    bundle = compute_vote_bundle(gaussians, scene, dataset, pipe, a)
    vc.save_arrays(cache_dir, vc.bundle_arrays(bundle), bundle.meta, fp)
    bundle.meta = dict(bundle.meta)
    bundle.meta["cache"] = {"dir": str(cache_dir), "key": fp["key"],
                            "hit": False}
    print(f"[prune] vote cache written: {cache_dir}")
    return bundle


def load_and_vote(dataset, iteration, pipe, a):
    """Load the frozen model and compute (or reuse) the vote bundle.

    Shared by the single-budget driver :func:`run` and the LOD-family exporter
    (:mod:`worldsplat_prune.export_lod`), so both plan from the *same* bundle —
    the operator is called identically and metrics stay comparable.
    Returns ``(gaussians, scene, bundle)``.
    """
    gaussians, scene = load_model_and_scene(dataset, iteration, a)
    bundle = load_or_compute_bundle(gaussians, scene, dataset, pipe, a)
    return gaussians, scene, bundle


def _plan_kwargs(a) -> dict:
    """The operator kwargs shared by the single-budget run and the LOD family."""
    return dict(
        epsilon=a.epsilon, strength=a.strength, curve=a.curve,
        use_band=(not a.no_band) and (not a.random),
        use_purity=(not a.no_purity), random_control=a.random,
        seed=a.seed, band=_resolve_band(a),
        keep_frac_class=getattr(a, "keep_frac_class", None),
        geom=getattr(a, "score_geom", "volume"),
        visibility_weight=getattr(a, "visibility_weight", 0.0),
        visibility_floor=getattr(a, "visibility_floor", 0.2),
        redundancy_mode=getattr(a, "redundancy", "off"),
        redundancy_kappa=getattr(a, "redundancy_kappa", 0.5),
        voxel=getattr(a, "voxel", None),
        voxel_mult=getattr(a, "voxel_mult", 2.0),
        stratify=getattr(a, "stratify", "off"),
        strata_voxel=getattr(a, "strata_voxel", None),
        strata_mult=getattr(a, "strata_mult", 4.0))


def run(dataset, iteration, pipe, a, out_dir=None) -> dict:
    gaussians, scene, bundle = load_and_vote(dataset, iteration, pipe, a)

    plan_kwargs = _plan_kwargs(a)
    plan_kwargs.update(xyz=gaussians.get_xyz,
                       visibility=getattr(bundle, "front_frac", None))
    plan = prune_mod.plan_pruning(
        gaussians.get_opacity, gaussians.get_scaling,
        boundary_dist=bundle.boundary_dist, seg=bundle.seg, purity=bundle.purity,
        extent=scene.cameras_extent, keep_frac=a.keep_frac, **plan_kwargs)

    report = plan.report()
    report["vote"] = {k: bundle.meta.get(k) for k in
                      ("visibility", "vote", "occlusion", "min_views",
                       "edge_term", "n_edge_views", "edge_source",
                       "n_visible", "n_labeled", "mean_purity")}
    if bundle.meta.get("cache"):
        report["vote_cache"] = bundle.meta["cache"]
    report["runtime"] = _runtime_meta()
    print(f"[prune] plan: {report}")

    if not a.dry_run:
        out_dir = str(out_dir or a.out_dir or
                      os.path.join(dataset.model_path, _default_tag(a)))
        os.makedirs(os.path.join(out_dir, "point_cloud",
                                 f"iteration_{scene.loaded_iter}"), exist_ok=True)
        pruned = _subset_model(gaussians, plan.keep)
        pruned.save_ply(os.path.join(out_dir, "point_cloud",
                                     f"iteration_{scene.loaded_iter}", "point_cloud.ply"))
        # a valid model dir needs the trained cfg for eval_worldsplat to read
        cfg_src = os.path.join(dataset.model_path, "cfg_args")
        if os.path.exists(cfg_src):
            shutil.copyfile(cfg_src, os.path.join(out_dir, "cfg_args"))
        if getattr(a, "save_indices", True):
            keep_idx = torch.nonzero(plan.keep, as_tuple=False).squeeze(1)
            np.save(os.path.join(out_dir, "keep_indices.npy"),
                    keep_idx.detach().cpu().numpy())
            np.save(os.path.join(out_dir, "keep_mask.npy"),
                    plan.keep.detach().cpu().numpy())
            if getattr(a, "save_vote_bundle", True):
                payload = {
                    "seg": bundle.seg.detach().cpu().numpy(),
                    "purity": bundle.purity.detach().cpu().numpy(),
                    "boundary_dist": bundle.boundary_dist.detach().cpu().numpy(),
                    "n_views": bundle.n_views.detach().cpu().numpy(),
                }
                if getattr(bundle, "front_frac", None) is not None:
                    payload["front_frac"] = bundle.front_frac.detach().cpu().numpy()
                np.savez_compressed(os.path.join(out_dir, "vote_bundle.npz"),
                                    **payload)
            elif bundle.meta.get("cache"):
                # Recovery needs the per-Gaussian vote; point it at the shared
                # cache instead of duplicating a potentially large npz per arm.
                vc.atomic_write_json(os.path.join(out_dir, "vote_bundle_ref.json"),
                                     bundle.meta["cache"])
        with open(os.path.join(out_dir, "prune_report.json"), "w") as f:
            json.dump(report, f, indent=2)
        print(f"[prune] wrote {out_dir} "
              f"({plan.n_after} gaussians, iteration {scene.loaded_iter})")
        report["out_dir"] = out_dir

    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[prune] wrote {a.json_out}")
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description="WorldSplat-Prune post-reconstruction pruning")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--no_images", action="store_true",
                        help="build cameras from sparse/0 (MiniCam) instead of "
                             "loading every RGB frame via Scene; needed for "
                             "multi-thousand-view scenes")
    # label source
    parser.add_argument("--label_adapter", default=None, type=str,
                        help="worldsplat_prune/datasets adapter (default: composite)")
    parser.add_argument("--label_dir", default=None, type=str)
    # vote pass
    parser.add_argument("--visibility", default=None, type=str,
                        choices=["render", "project"])
    parser.add_argument("--vote", default=None, type=str,
                        choices=["first", "majority"])
    parser.add_argument("--dt_norm", default=None, type=float)
    parser.add_argument("--min_views", default=None, type=int)
    parser.add_argument("--no_occlusion", action="store_true")
    parser.add_argument("--depth_tol", default=None, type=float)
    parser.add_argument("--mask_margin", default=None, type=float)
    # depth / geometry-edge term
    parser.add_argument("--edge_tol", default=None, type=float,
                        help="relative depth-discontinuity threshold for the "
                             "geometry edge term (0 = off; default 0.05)")
    parser.add_argument("--edge_abs_tol", default=None, type=float,
                        help="absolute depth-discontinuity floor (default 0.02)")
    parser.add_argument("--edge_occlusion_only", action="store_true",
                        help="mark only the near side of depth jumps (occlusion edges)")
    parser.add_argument("--depth_dir", default=None, type=str,
                        help="per-view depth directory (npy/png/tif); overrides "
                             "rendered depth for the edge term")
    # pruning
    parser.add_argument("--keep_frac", default=prune_mod.DEFAULT_KEEP_FRAC,
                        type=float,
                        help="default per-class retention fraction f_0")
    parser.add_argument("--keep_frac_class", default=None, action="append",
                        metavar="CLASS:FRAC",
                        help="per-class retention fraction (repeatable "
                             "'class:frac' pairs and/or a JSON path); unlisted "
                             "classes use --keep_frac")
    parser.add_argument("--band", default=None, type=float)
    parser.add_argument("--band_class", default=None, action="append",
                        metavar="CLASS:DELTA",
                        help="class-conditioned δ (repeatable 'class:delta' pairs "
                             "and/or a JSON path); unspecified classes keep δ=0.04")
    parser.add_argument("--epsilon", default=None, type=float)
    parser.add_argument("--strength", default=None, type=float)
    parser.add_argument("--curve", default=None, type=float)
    # coverage-aware selection (opt-in; `paper` is the default)
    parser.add_argument("--method", default=None, choices=["paper", "coverage"],
                        help="paper = original volume score; coverage = "
                             "footprint + visibility + redundancy + strata")
    parser.add_argument("--score_geom", default=None, choices=["volume", "area"],
                        help="geometric score term (default: volume for paper, "
                             "area for coverage)")
    parser.add_argument("--visibility_weight", default=None, type=float,
                        help="weight of the vote's front-surface fraction "
                             "(0 disables; coverage default 1)")
    parser.add_argument("--visibility_floor", default=None, type=float,
                        help="floor for the visibility multiplier (default 0.2)")
    parser.add_argument("--redundancy", default=None, choices=["off", "voxel"],
                        help="local redundancy penalty (coverage default voxel)")
    parser.add_argument("--redundancy_kappa", default=None, type=float,
                        help="redundancy penalty strength (default 0.5)")
    parser.add_argument("--voxel_mult", default=None, type=float,
                        help="auto voxel = voxel_mult * median(largest scale) "
                             "(default 2.0)")
    parser.add_argument("--voxel", default=None, type=float,
                        help="explicit redundancy voxel size in world units")
    parser.add_argument("--stratify", default=None, choices=["off", "voxel"],
                        help="per-cell budget allocation (coverage default voxel)")
    parser.add_argument("--strata_mult", default=None, type=float,
                        help="strata voxel = strata_mult * redundancy voxel "
                             "(default 4.0)")
    parser.add_argument("--strata_voxel", default=None, type=float,
                        help="explicit stratification cell size in world units")
    parser.add_argument("--no_save_indices", action="store_true",
                        help="do not write keep_indices.npy/keep_mask.npy "
                             "(recovery needs them)")
    parser.add_argument("--no_band", action="store_true")
    parser.add_argument("--no_purity", action="store_true")
    parser.add_argument("--random", action="store_true",
                        help="random structure bar (random score; band protect off)")
    parser.add_argument("--seed", default=0, type=int)
    # output
    parser.add_argument("--out_dir", default=None, type=str)
    parser.add_argument("--export_family", action="store_true",
                        help="write a LOD family (all --budgets) + lod_manifest.json")
    parser.add_argument("--budgets", default=None, type=str,
                        help="comma-separated keep fractions for --export_family "
                             "(default 0.25,0.5,0.75)")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--json_out", default=None, type=str)
    parser.add_argument("--vote_bundle_cache", default=None, type=str,
                        help="directory for a persistent vote bundle; reuse it "
                             "across selection arms that share vote settings")
    parser.add_argument("--vote_only", action="store_true",
                        help="compute/load the vote bundle and exit (requires "
                             "--vote_bundle_cache); writes no pruned PLY")
    parser.add_argument("--no_save_vote_bundle", action="store_true",
                        help="do not write vote_bundle.npz per arm; write a "
                             "vote_bundle_ref.json pointing at --vote_bundle_cache")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)

    # fill vote/prune defaults where the CLI left them None
    def _d(name, val):
        cur = getattr(args, name, None)
        if cur is None:
            setattr(args, name, val)
        return getattr(args, name)

    _d("visibility", "render"); _d("vote", "majority"); _d("dt_norm", 100.0)
    _d("min_views", 3); _d("depth_tol", 0.02); _d("mask_margin", 0.0)
    _d("edge_tol", su.DEFAULT_EDGE_TOL)
    _d("edge_abs_tol", su.DEFAULT_EDGE_ABS_TOL)
    _d("band", prune_mod.DEFAULT_BAND); _d("epsilon", prune_mod.DEFAULT_EPSILON)
    _d("strength", prune_mod.DEFAULT_STRENGTH); _d("curve", prune_mod.DEFAULT_CURVE)
    _d("method", "paper")
    if args.method == "coverage":
        _d("score_geom", "area")
        _d("visibility_weight", 1.0)
        _d("redundancy", "voxel")
        _d("stratify", "voxel")
    else:
        _d("score_geom", "volume")
        _d("visibility_weight", 0.0)
        _d("redundancy", "off")
        _d("stratify", "off")
    _d("visibility_floor", 0.2)
    _d("redundancy_kappa", 0.5)
    _d("voxel_mult", 2.0)
    _d("strata_mult", 4.0)
    args.save_indices = not args.no_save_indices
    args.save_vote_bundle = not args.no_save_vote_bundle
    args.label_adapter = args.label_adapter or "composite"
    args.keep_frac_class = prune_mod.parse_band_class(args.keep_frac_class) or None

    safe_state(args.quiet)
    if args.vote_only:
        if not args.vote_bundle_cache:
            parser.error("--vote_only requires --vote_bundle_cache DIR")
        dataset = model.extract(args)
        gaussians, scene = load_model_and_scene(dataset, args.iteration, args)
        bundle = load_or_compute_bundle(gaussians, scene, dataset,
                                        pipeline.extract(args), args)
        print(f"[prune] vote-only finished: {len(bundle.seg)} gaussians -> "
              f"{args.vote_bundle_cache}")
    elif args.export_family:
        budgets = tuple(float(x) for x in
                        (args.budgets or "0.25,0.5,0.75").split(",") if x.strip())
        out_dir = args.out_dir or os.path.join(args.model_path, "lod_family")
        print(f"Exporting LOD family for {args.model_path} at {budgets}")
        export_lod.export_lod_family(
            model.extract(args), args.iteration, pipeline.extract(args), args,
            out_dir=out_dir, budgets=budgets)
    else:
        print("Pruning " + args.model_path)
        run(model.extract(args), args.iteration, pipeline.extract(args), args,
            out_dir=args.out_dir)
