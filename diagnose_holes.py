"""Measure alpha-deficit (holes) of a pruned/recovered model vs the original.

This is a direct diagnostic for the coverage/recovery experiments: it renders
a small set of views for the original and target models, then reports, per
semantic class, the fraction of pixels whose alpha dropped below the original.

    python diagnose_holes.py -m <base_model_dir> \
        --target_dir <base_model_dir>/pruned_coverage \
        --source_path <DATASET_DIR> --no_images \
        --classes 2,3,4 --json_out holes.json
"""

from __future__ import annotations

import json
import os
from argparse import ArgumentParser

import numpy as np
import torch

from arguments import ModelParams, PipelineParams, get_combined_args
from scene.gaussian_model import GaussianModel
from utils.general_utils import safe_state
from utils.system_utils import searchForMaxIteration

from prune_model import _fill_model_defaults, _load_scene_no_images
from recover_model import (_class_hole_rates, _render_alpha_depth,
                           _scaled_cam, _store)
from worldsplat_prune import recovery as rec


def run(dataset, iteration, pipe, a) -> dict:
    dataset.depths = ""
    _fill_model_defaults(dataset)

    if a.no_images:
        gaussians, scene = _load_scene_no_images(dataset, iteration)
    else:
        from scene import Scene
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration,
                      shuffle=False)
    cams = scene.getTrainCameras()

    pc_dir = os.path.join(a.target_dir, "point_cloud")
    it = int(searchForMaxIteration(pc_dir)) if iteration in (None, -1) else int(iteration)
    target = GaussianModel(dataset.sh_degree)
    target.load_ply(os.path.join(pc_dir, f"iteration_{it}", "point_cloud.ply"))
    print(f"[holes] original={gaussians.get_xyz.shape[0]} "
          f"target={target.get_xyz.shape[0]}")

    classes = [int(x) for x in str(a.classes).split(",") if x.strip()] \
        if a.classes else []
    store = _store(a, dataset)
    view_idx = rec.select_recovery_views(cams, int(a.views), store=store,
                                         classes=classes)
    views = [_scaled_cam(cams[i], float(a.resolution)) for i in view_idx]

    alpha_o, alpha_t = [], []
    for cam in views:
        ao, _ = _render_alpha_depth(cam, gaussians, pipe, keep=None)
        at, _ = _render_alpha_depth(cam, target, pipe, keep=None)
        alpha_o.append(ao.detach().cpu())
        alpha_t.append(at.detach().cpu())

    deficits = []
    mass = hits = pixels = 0.0
    sum_o = sum_t = 0.0
    for o, t in zip(alpha_o, alpha_t):
        d, st = rec.alpha_deficit(o, t, tau=float(a.hole_tau))
        deficits.append(d)
        mass += st["mass"]
        hits += float((d > float(a.hole_tau)).sum().item())
        pixels += float(d.numel())
        sum_o += float(o.sum().item())
        sum_t += float(t.sum().item())

    per_class = _class_hole_rates(deficits, views, store, classes,
                                  a.hole_tau)
    out = {
        "original": a.model_path,
        "target": a.target_dir,
        "views": [int(i) for i in view_idx],
        "hole_tau": float(a.hole_tau),
        "hole_rate": hits / max(pixels, 1.0),
        "mean_deficit": mass / max(pixels, 1.0),
        "integrated_deficit": mass,
        "coverage_ratio": (sum_t / sum_o) if sum_o > 0 else None,
        "per_class_hole_rate": per_class,
    }
    print(f"[holes] rate={out['hole_rate']:.4f} "
          f"coverage_ratio={out['coverage_ratio']}")
    if per_class:
        print("[holes] per-class: " + " ".join(
            f"c{c}:{v:.4f}" if v is not None else f"c{c}:n/a"
            for c, v in per_class.items()))
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    parser = ArgumentParser(description="Alpha-deficit hole diagnostic")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--target_dir", required=True, type=str)
    parser.add_argument("--no_images", action="store_true")
    parser.add_argument("--label_adapter", default=None, type=str)
    parser.add_argument("--label_dir", default=None, type=str)
    parser.add_argument("--classes", default=None, type=str)
    parser.add_argument("--views", default=24, type=int)
    parser.add_argument("--resolution", default=0.5, type=float)
    parser.add_argument("--hole_tau", default=0.1, type=float)
    parser.add_argument("--json_out", default=None, type=str)
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    if not args.label_adapter:
        args.label_adapter = "composite"
    safe_state(args.quiet)
    print("Diagnosing " + args.model_path)
    run(model.extract(args), args.iteration, pipeline.extract(args), args)
