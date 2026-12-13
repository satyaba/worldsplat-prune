"""Training-free recovery for a pruned WorldSplat-Prune model.

The original frozen model is the teacher.  We render a small, deterministic set
of views, find pixels where the pruned model lost alpha (holes), and re-add a
few deleted Gaussians whose projections fall in those holes.  The default
``grow`` budget allows at most ``--recover_growth`` extra Gaussians; ``swap``
keeps the count fixed by removing equally many redundant survivors.

No gradients and no retraining.  Label maps are optional: they are only used to
select views and report per-class hole rates.

    python recover_model.py -m <base_model_dir> \
        --pruned_dir <base_model_dir>/pruned_coverage \
        --source_path <DATASET_DIR> --no_images \
        --out_dir <base_model_dir>/pruned_coverage_rec \
        --recover_classes 2,3,4 --recover_views 24
"""

from __future__ import annotations

import json
import math
import os
import shutil
from argparse import ArgumentParser
from types import SimpleNamespace

import numpy as np
import torch

from arguments import ModelParams, PipelineParams, get_combined_args
from scene import Scene
from scene.gaussian_model import GaussianModel
from utils.general_utils import safe_state

from prune_model import (_fill_model_defaults, _load_scene_no_images,
                         _subset_model)
from worldsplat_prune import coverage as cov
from worldsplat_prune import prune as prune_mod
from worldsplat_prune import recovery as rec
from worldsplat_prune.datasets import get_adapter
from worldsplat_prune.semantic_store import SemanticStore


# --------------------------------------------------------------------------- #
# model / render helpers                                                        #
# --------------------------------------------------------------------------- #
def _scaled_cam(cam, factor: float):
    """Copy a camera with scaled image dimensions (same FoV / transform)."""
    if abs(float(factor) - 1.0) < 1e-9:
        return cam
    out = SimpleNamespace()
    for attr in ("world_view_transform", "full_proj_transform", "camera_center",
                 "FoVx", "FoVy", "image_name", "viewmat", "Ks"):
        if hasattr(cam, attr):
            setattr(out, attr, getattr(cam, attr))
    out.image_width = max(1, int(round(float(cam.image_width) * float(factor))))
    out.image_height = max(1, int(round(float(cam.image_height) * float(factor))))
    if hasattr(cam, "Ks"):
        K = cam.Ks.detach().clone().to(torch.float32)
        K[0, 0] *= float(factor)
        K[1, 1] *= float(factor)
        K[0, 2] *= float(factor)
        K[1, 2] *= float(factor)
        out.Ks = K
    return out


def _render_alpha_depth(cam, gaussians, pipe, keep=None):
    """Render alpha (white splats on black) and camera-space depth."""
    from gaussian_renderer import render as _render

    device = gaussians.get_xyz.device
    n = int(gaussians.get_xyz.shape[0])
    ones = torch.ones((n, 3), dtype=torch.float32, device=device)
    bg = torch.zeros(3, dtype=torch.float32, device=device)
    saved = None
    try:
        if keep is not None:
            saved = gaussians._opacity.data.clone()
            gaussians._opacity.data[~keep] = -20.0
        with torch.no_grad():
            out = _render(cam, gaussians, pipe, bg, override_color=ones)
        alpha = out["render"][0].detach().to(torch.float32)
        depth = out.get("depth")
        if depth is not None:
            d = depth.detach().to(torch.float32)
            if d.dim() == 3:
                d = d[0]
            z = torch.where(d > 0, 1.0 / d.clamp_min(1e-12),
                            torch.zeros_like(d))
        else:
            z = None
    finally:
        if saved is not None:
            gaussians._opacity.data.copy_(saved)
    return alpha, z


def _load_keep(pruned_dir: str, n: int, device) -> torch.Tensor:
    path = os.path.join(pruned_dir, "keep_indices.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} is missing; re-run prune_model.py with index saving "
            f"(default) so recovery can map kept rows back to the original PLY")
    idx = np.load(path).astype(np.int64).reshape(-1)
    keep = torch.zeros(int(n), dtype=torch.bool, device=device)
    if idx.size:
        keep[torch.from_numpy(idx).to(device)] = True
    return keep


def _load_vote(pruned_dir: str) -> dict:
    path = os.path.join(pruned_dir, "vote_bundle.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} is missing; re-run prune_model.py so recovery can read "
            f"the per-Gaussian class/visibility signature")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _class_targets(report: dict) -> dict:
    return {int(s["class_id"]): int(s["target"])
            for s in report.get("class_stats", [])}


def _resolve_classes(report: dict, args) -> list[int]:
    if getattr(args, "recover_classes", None):
        return sorted({int(x) for x in str(args.recover_classes).split(",")
                       if x.strip()})
    stats = report.get("class_stats", [])
    out = [int(s["class_id"]) for s in stats
           if int(s["class_id"]) != 0
           and float(s["frac"]) <= float(args.recover_max_frac)]
    if not out:
        out = [int(s["class_id"]) for s in stats if int(s["class_id"]) != 0]
    return sorted(out)


def _store(args, dataset):
    try:
        adapter = get_adapter(args.label_adapter or "composite",
                              dataset.source_path,
                              {"label_dir": args.label_dir or None})
        return SemanticStore(adapter, device="cuda")
    except Exception as e:  # labels are optional for recovery
        print(f"[recover] labels unavailable ({e}); per-class hole stats disabled")
        return None


def _class_hole_rates(deficits, cams, store, classes, tau) -> dict:
    """Per-class alpha-deficit rates over the selected views."""
    if store is None or not classes:
        return {}
    hits = {int(c): 0.0 for c in classes}
    total = {int(c): 0.0 for c in classes}
    for d, cam in zip(deficits, cams):
        sem = store.get(cam.image_name, int(cam.image_height), int(cam.image_width))
        if sem is None:
            continue
        label = sem["label"]
        if label.dim() == 3:
            label = label[0]
        cls = torch.div(label.to(torch.long), prune_mod.DEFAULT_STRIDE,
                        rounding_mode="floor").cpu()
        d_cpu = d.detach().cpu()
        for c in classes:
            m = cls == int(c)
            if not bool(m.any()):
                continue
            hits[int(c)] += float((d_cpu[m] > float(tau)).to(torch.float32).sum().item())
            total[int(c)] += float(m.sum().item())
    return {c: (hits[c] / total[c] if total[c] else None) for c in classes}


# --------------------------------------------------------------------------- #
# main                                                                          #
# --------------------------------------------------------------------------- #
def run(dataset, iteration, pipe, a) -> dict:
    dataset.depths = ""
    _fill_model_defaults(dataset)

    if getattr(a, "no_images", False):
        gaussians, scene = _load_scene_no_images(dataset, iteration)
    else:
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    cams = scene.getTrainCameras()
    n_before = int(gaussians.get_xyz.shape[0])
    print(f"[recover] base: {n_before} gaussians | {len(cams)} train cameras")

    with open(os.path.join(a.pruned_dir, "prune_report.json"), encoding="utf-8") as f:
        report = json.load(f)
    keep = _load_keep(a.pruned_dir, n_before, gaussians.get_xyz.device)
    vote = _load_vote(a.pruned_dir)
    seg = torch.from_numpy(vote["seg"]).to(torch.long).to(gaussians.get_xyz.device)
    cls = torch.div(seg, prune_mod.DEFAULT_STRIDE, rounding_mode="floor")
    boundary = torch.from_numpy(vote["boundary_dist"]).to(torch.float32).to(
        gaussians.get_xyz.device)

    classes = _resolve_classes(report, a)
    targets = _class_targets(report)
    cls_t = torch.tensor(classes, dtype=torch.long, device=cls.device)
    deleted = torch.nonzero(~keep, as_tuple=False).squeeze(1)
    if deleted.numel() and classes:
        deleted = deleted[torch.isin(cls[deleted], cls_t)]
    n_after_initial = int(keep.sum().item())
    print(f"[recover] classes={classes} kept={n_after_initial} "
          f"reserve={int(deleted.numel())}")

    store = _store(a, dataset)
    if getattr(a, "recover_mode", "readd") == "redistribute":
        view_idx = []
    else:
        view_idx = rec.select_recovery_views(
            cams, int(a.recover_views), store=store, classes=classes)
    views = [cams[i] for i in view_idx]
    scaled_views = [_scaled_cam(c, float(a.recover_resolution)) for c in views]
    print(f"[recover] views={view_idx} (~{len(scaled_views)} selected)")

    rounds = int(max(1, a.recover_rounds))
    round_reports = []
    prev_mass = None
    added_by_class = {int(c): 0 for c in classes}

    if getattr(a, "recover_mode", "readd") in ("readd", "both"):
        alpha_orig, depths = [], []
        for cam in scaled_views:
            al, z = _render_alpha_depth(cam, gaussians, pipe, keep=None)
            alpha_orig.append(al.detach().cpu())
            depths.append(z.detach().cpu() if z is not None else None)

        for r in range(rounds):
            deficits = []
            hole_hits = 0.0
            hole_pixels = 0.0
            hole_mass = 0.0
            for i, cam in enumerate(scaled_views):
                alpha, _ = _render_alpha_depth(cam, gaussians, pipe, keep=keep)
                d, st = rec.alpha_deficit(alpha_orig[i], alpha.detach().cpu(),
                                          tau=float(a.recover_hole_tau))
                deficits.append(d)
                hole_mass += st["mass"]
                hole_hits += float((d > float(a.recover_hole_tau)).sum().item())
                hole_pixels += float(d.numel())
            hole_rate = hole_hits / max(hole_pixels, 1.0)
            per_class = _class_hole_rates(
                deficits, scaled_views, store, classes, a.recover_hole_tau)

            if prev_mass is not None and hole_mass >= prev_mass * 0.99:
                round_reports.append({
                    "round": r, "hole_mass": float(hole_mass),
                    "hole_rate": float(hole_rate), "added": 0, "removed": 0,
                    "n_after": int(keep.sum().item()),
                    "per_class_hole_rate": per_class, "stopped": True})
                break

            added = removed = 0
            remaining = {}
            for c in classes:
                cap = int(math.ceil(float(a.recover_growth)
                                    * int(targets.get(int(c), 0))))
                remaining[int(c)] = max(0, cap - added_by_class.get(int(c), 0))
            if deleted.numel():
                gain = rec.score_donors(
                    xyz=gaussians.get_xyz, scaling=gaussians.get_scaling,
                    alpha=gaussians.get_opacity, deleted_idx=deleted,
                    views=scaled_views, deficits=deficits, depths=depths,
                    hole_tau=float(a.recover_hole_tau), depth_tol=0.05)
                d_classes = cls[deleted]
                if a.recover_budget == "swap":
                    surv = torch.nonzero(keep, as_tuple=False).squeeze(1)
                    surv_score = (gaussians.get_opacity.reshape(-1)[surv]
                                  * cov.footprint(gaussians.get_scaling[surv],
                                                  "area"))
                    band_val = report.get("band", prune_mod.DEFAULT_BAND)
                    if isinstance(band_val, dict):
                        band_val = prune_mod.DEFAULT_BAND
                    surv_band = boundary[surv] < float(band_val)
                    add_m, rem_m = rec.choose_swap(
                        gain, d_classes, surv_score, cls[surv], surv_band,
                        target_per_class=targets, growth=float(a.recover_growth),
                        min_gain=float(a.recover_min_gain),
                        max_add_per_class=remaining)
                    add_idx = deleted[add_m]
                    rem_idx = surv[rem_m]
                    keep[add_idx] = True
                    keep[rem_idx] = False
                    added = int(add_idx.numel())
                    removed = int(rem_idx.numel())
                else:
                    add_m = rec.choose_readd(
                        gain, d_classes, target_per_class=targets,
                        growth=float(a.recover_growth),
                        min_gain=float(a.recover_min_gain),
                        max_add_per_class=remaining)
                    add_idx = deleted[add_m]
                    keep[add_idx] = True
                    added = int(add_idx.numel())
                if add_idx.numel():
                    for c in torch.unique(cls[add_idx]).tolist():
                        added_by_class[int(c)] = (
                            added_by_class.get(int(c), 0)
                            + int((cls[add_idx] == int(c)).sum().item()))
                deleted = torch.nonzero(~keep, as_tuple=False).squeeze(1)
                if deleted.numel() and classes:
                    deleted = deleted[torch.isin(cls[deleted], cls_t)]

            round_reports.append({
                "round": r, "hole_mass": float(hole_mass),
                "hole_rate": float(hole_rate), "added": added,
                "removed": removed, "n_after": int(keep.sum().item()),
                "per_class_hole_rate": per_class})
            prev_mass = hole_mass
            if added == 0 and removed == 0:
                break

    if getattr(a, "recover_mode", "readd") in ("redistribute", "both"):
        alpha_new, scaling_new = rec.redistribute_mass(
            xyz=gaussians.get_xyz, alpha=gaussians.get_opacity,
            scaling=gaussians.get_scaling, cls=cls, keep=keep,
            eta_alpha=float(a.recover_eta_alpha),
            eta_scale=float(a.recover_eta_scale))
        with torch.no_grad():
            logits = torch.logit(alpha_new.clamp(1e-6, 1.0 - 1e-6))
            gaussians._opacity.data.copy_(logits.reshape_as(gaussians._opacity))
            gaussians._scaling.data.copy_(
                torch.log(scaling_new.clamp_min(1e-12)))

    n_final = int(keep.sum().item())
    out = {
        "classes": classes,
        "views": [int(i) for i in view_idx],
        "rounds": round_reports,
        "counts": {
            "n_before_initial": n_before,
            "n_after_initial": n_after_initial,
            "n_final": n_final,
            "growth": ((n_final - n_after_initial) / n_after_initial
                       if n_after_initial else 0.0),
        },
        "selection": {
            "recover_views": int(a.recover_views),
            "resolution": float(a.recover_resolution),
            "rounds": rounds,
            "budget": a.recover_budget,
            "growth": float(a.recover_growth),
            "hole_tau": float(a.recover_hole_tau),
            "mode": a.recover_mode,
        },
        "per_class": {
            str(c): {
                "target": int(targets.get(c, 0)),
                "hole_rate_before": (round_reports[0].get(
                    "per_class_hole_rate", {}).get(c)
                    if round_reports else None),
                "hole_rate_last": (round_reports[-1].get(
                    "per_class_hole_rate", {}).get(c)
                    if round_reports else None),
            }
            for c in classes
        },
    }

    if not a.dry_run:
        os.makedirs(os.path.join(a.out_dir, "point_cloud",
                                 f"iteration_{scene.loaded_iter}"),
                    exist_ok=True)
        pruned = _subset_model(gaussians, keep)
        pruned.save_ply(os.path.join(a.out_dir, "point_cloud",
                                     f"iteration_{scene.loaded_iter}",
                                     "point_cloud.ply"))
        cfg_src = os.path.join(dataset.model_path, "cfg_args")
        if os.path.exists(cfg_src):
            shutil.copyfile(cfg_src, os.path.join(a.out_dir, "cfg_args"))
        keep_idx = torch.nonzero(keep, as_tuple=False).squeeze(1)
        np.save(os.path.join(a.out_dir, "keep_indices.npy"),
                keep_idx.detach().cpu().numpy())
        np.save(os.path.join(a.out_dir, "keep_mask.npy"),
                keep.detach().cpu().numpy())
        np.savez_compressed(os.path.join(a.out_dir, "vote_bundle.npz"), **vote)
        with open(os.path.join(a.out_dir, "recovery_report.json"), "w",
                  encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"[recover] wrote {a.out_dir} ({n_final} gaussians, "
              f"growth {out['counts']['growth']:.3f})")

    if getattr(a, "json_out", None):
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    parser = ArgumentParser(description="Training-free recovery for a pruned "
                                        "WorldSplat-Prune model")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--pruned_dir", required=True, type=str)
    parser.add_argument("--out_dir", required=True, type=str)
    parser.add_argument("--no_images", action="store_true")
    parser.add_argument("--label_adapter", default=None, type=str)
    parser.add_argument("--label_dir", default=None, type=str)
    parser.add_argument("--recover_classes", default=None, type=str,
                        help="comma list, e.g. 2,3,4; default auto frac <= max")
    parser.add_argument("--recover_max_frac", default=0.4, type=float)
    parser.add_argument("--recover_views", default=24, type=int)
    parser.add_argument("--recover_resolution", default=0.5, type=float)
    parser.add_argument("--recover_rounds", default=3, type=int)
    parser.add_argument("--recover_budget", default="grow",
                        choices=["grow", "swap"])
    parser.add_argument("--recover_growth", default=0.03, type=float)
    parser.add_argument("--recover_hole_tau", default=0.1, type=float)
    parser.add_argument("--recover_min_gain", default=0.0, type=float)
    parser.add_argument("--recover_mode", default="readd",
                        choices=["readd", "redistribute", "both"])
    parser.add_argument("--recover_eta_alpha", default=0.5, type=float)
    parser.add_argument("--recover_eta_scale", default=0.25, type=float)
    parser.add_argument("--backend", default="inria", choices=["inria", "gsplat"])
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--json_out", default=None, type=str)
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    if not args.label_adapter:
        args.label_adapter = "composite"
    safe_state(args.quiet)
    print("Recovering " + args.model_path)
    run(model.extract(args), args.iteration, pipeline.extract(args), args)
