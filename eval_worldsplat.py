"""WorldSplat-Prune on-the-fly photometric evaluation.

Renders the train/test views of a trained model and reports, per split:

* global **PSNR / SSIM / LPIPS** and the final **Gaussian count**, and
* **boundary-restricted** and **interior** PSNR (and LPIPS) over a dilated
  semantic-boundary band.

This is the metric code path used by ``experiments.metrics`` for *every*
method: WorldSplat-Prune models and upstream-graphdeco PLYs alike (a vanilla PLY simply
loads with no WorldSplat-Prune buffers). The RGB rasterization is stock 3DGS, so the
numbers are directly comparable across methods.

The band/interior split is dataset-driven: it is computed from the class maps
under ``<source_path>/semantic_composite`` through the same
``worldsplat_prune`` adapter the pruner uses. If the labels are absent (or the
model was trained on a scene without them) the band/interior metrics are omitted
and only the global metrics are reported.

    python eval_worldsplat.py -m <model_path> --iteration <N> --json_out <file.json>
    python eval_worldsplat.py -m <model_path> --boundary_band 4 --skip_train
"""

from __future__ import annotations

import json
import math
import os
from argparse import ArgumentParser
from collections import defaultdict

import cv2
import numpy as np
import torch
from PIL import Image

from arguments import ModelParams, PipelineParams, get_combined_args
from scene import Scene
from scene.gaussian_model import GaussianModel
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import ssim

# Class adapter + geometry (same code the pruner uses).
try:
    from worldsplat_prune import semantic_utils as su
    from worldsplat_prune.datasets import get_adapter
    from worldsplat_prune.semantic_store import SemanticStore
    LABELS_AVAILABLE = True
except Exception as _e:  # pragma: no cover - defensive
    LABELS_AVAILABLE = False
    _LABELS_IMPORT_ERROR = _e

# LPIPS net used to match the repo's canonical `metrics.py` (vgg, [0,1] inputs).
DEFAULT_LPIPS_NET = "vgg"


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def _psnr_masked(pred: torch.Tensor, gt: torch.Tensor, mask=None) -> float:
    d = (pred - gt) ** 2
    if mask is not None:
        if mask.sum() == 0:
            return float("nan")
        d = d[:, mask]
    mse = d.mean().item()
    return 10.0 * math.log10(1.0 / max(mse, 1e-12))


def _band_mask(label: np.ndarray, px: int) -> np.ndarray:
    b = su.boundary_mask(label).astype(np.uint8)
    if px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
        b = cv2.dilate(b, k)
    return b.astype(bool)


def _mean(xs) -> float | None:
    vals = [x for x in xs if x == x]  # drop NaN
    return float(np.mean(vals)) if vals else None


def _fill_model_defaults(dataset) -> None:
    """Give a vanilla (upstream graphdeco) cfg_args the fields this fork reads.

    ``ModelParams`` is sentinel (defaults ``None``) expecting ``cfg_args`` to
    supply them; CityGaussian zips ship none, so fill any ``None`` here.
    """
    defaults = {
        "images": "images",
        "depths": "",
        "resolution": -1,
        "white_background": False,
        "train_test_exp": False,
        "eval": False,
        "data_device": "cuda",
        "sh_degree": 3,
    }
    for k, v in defaults.items():
        if getattr(dataset, k, None) is None:
            setattr(dataset, k, v)


# --------------------------------------------------------------------------- #
# evaluation                                                                   #
# --------------------------------------------------------------------------- #
def _render_gsplat(v, gaussians, bg, sh_degree, features=None):
    """gsplat RGB render ``[3,H,W]`` (same contract as ``render(...)['render']``).

    ``features`` is the concatenated SH tensor.  It is passed in by the caller
    so the expensive ``get_features()`` cat happens once per model, not once
    per view (a several-GiB temporary on large CityGaussian models).
    """
    import math
    from gsplat import rasterization

    H, W = int(v.image_height), int(v.image_width)
    vm = getattr(v, "viewmat", None)
    if vm is None:                                # graphdeco Camera
        vm = torch.eye(4, device="cuda")
        vm[:3, :3] = torch.as_tensor(v.R, dtype=torch.float32, device="cuda").T
        vm[:3, 3] = torch.as_tensor(v.T, dtype=torch.float32, device="cuda")
    ks = getattr(v, "Ks", None)
    if ks is None:
        fx = 0.5 * W / math.tan(0.5 * v.FoVx)
        fy = 0.5 * H / math.tan(0.5 * v.FoVy)
        ks = torch.tensor([[fx, 0.0, W / 2.0],
                           [0.0, fy, H / 2.0],
                           [0.0, 0.0, 1.0]], dtype=torch.float32, device="cuda")

    if features is None:
        features = gaussians.get_features
    rc, ra, _ = rasterization(
        gaussians.get_xyz, gaussians.get_rotation, gaussians.get_scaling,
        gaussians.get_opacity.reshape(-1), features,
        vm[None], ks[None], W, H, sh_degree=sh_degree, backgrounds=None)
    a = ra[0]
    if a.dim() == 2:
        a = a[..., None]
    rgb = rc[0] + (1.0 - a) * bg
    return rgb.clamp(0.0, 1.0).permute(2, 0, 1)


def _load_gt(v, images_dir, device):
    """On-demand GT frame ``[3,H,W]`` resized to the camera resolution."""
    p = os.path.join(images_dir, v.image_name)
    im = Image.open(p).convert("RGB").resize((int(v.image_width), int(v.image_height)))
    arr = torch.from_numpy(np.asarray(im)).float().div_(255.0)
    return arr.permute(2, 0, 1).to(device)


def _load_eval_scene_no_images(dataset, iteration):
    """Gaussians + ``MiniCam`` cameras from ``sparse/0`` (no RGB loaded up-front)."""
    import math
    from types import SimpleNamespace
    from utils.system_utils import searchForMaxIteration
    from utils.graphics_utils import getWorld2View2, getProjectionMatrix
    from scene.cameras import MiniCam
    from worldsplat_prune.prep import scene_io as sio

    gaussians = GaussianModel(dataset.sh_degree)
    pc_dir = os.path.join(dataset.model_path, "point_cloud")
    it = searchForMaxIteration(pc_dir) if iteration in (None, -1) else iteration
    gaussians.load_ply(os.path.join(pc_dir, f"iteration_{it}", "point_cloud.ply"))

    scene = sio.load_colmap_scene(os.path.join(dataset.source_path, "sparse", "0"))
    cams, centers = [], []
    for c in scene.cameras:
        W, H = int(c.width), int(c.height)
        fovx = 2.0 * math.atan(0.5 * W / c.fx)
        fovy = 2.0 * math.atan(0.5 * H / c.fy)
        wvt = torch.tensor(getWorld2View2(c.R_wc.T, c.t_wc)).transpose(0, 1).cuda()
        proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx,
                                   fovY=fovy).transpose(0, 1).cuda()
        fpt = (wvt.unsqueeze(0).bmm(proj.unsqueeze(0))).squeeze(0)
        cam = MiniCam(W, H, fovy, fovx, 0.01, 100.0, wvt, fpt)
        cam.image_name = c.name
        vm = torch.eye(4, device="cuda")
        vm[:3, :3] = torch.as_tensor(c.R_wc, dtype=torch.float32, device="cuda")
        vm[:3, 3] = torch.as_tensor(c.t_wc, dtype=torch.float32, device="cuda")
        cam.viewmat = vm
        cam.Ks = torch.tensor([[c.fx, 0.0, W / 2.0],
                               [0.0, c.fy, H / 2.0],
                               [0.0, 0.0, 1.0]], dtype=torch.float32, device="cuda")
        cams.append(cam)
        centers.append(cam.camera_center.detach().cpu().numpy())
    centers = np.stack(centers)
    radius = float(np.linalg.norm(centers - centers.mean(0), axis=1).max())
    return gaussians, SimpleNamespace(
        loaded_iter=int(it), cameras_extent=radius,
        getTrainCameras=lambda: cams, getTestCameras=lambda: [])


def evaluate_split(gaussians, scene, dataset, pipe, views, name, store,
                   boundary_band, lpips_criterion, bg, *,
                   backend="inria", images_dir=None, per_class=True,
                   per_class_lpips=False, classes=None):
    psnrs, ssims, lpipss = [], [], []
    psnrs_b, lpipss_b, psnrs_i, lpipss_i = [], [], [], []
    psnr_class = defaultdict(list)
    lpips_class = defaultdict(list)
    pixels_class = defaultdict(int)
    n_band = 0

    with torch.no_grad():
        # Materialise the SH concatenation once; the renderer otherwise
        # rebuilds an [N, 16, 3] temporary for every view.
        gsplat_features = (gaussians.get_features if backend == "gsplat" else None)
        for v in views:
            if backend == "gsplat":
                img = _render_gsplat(v, gaussians, bg, gaussians.max_sh_degree,
                                     features=gsplat_features)
            else:
                from gaussian_renderer import render as _render   # lazy: Inria ext
                img = _render(v, gaussians, pipe, bg)["render"]
            img = img.clamp(0.0, 1.0)
            orig = getattr(v, "original_image", None)
            if orig is not None:
                gt = orig[:3].clamp(0.0, 1.0)
            else:                                   # no_images: load GT on demand
                gt = _load_gt(v, images_dir, img.device).clamp(0.0, 1.0)

            if getattr(dataset, "train_test_exp", False):
                half = img.shape[-1] // 2
                img = img[..., half:]
                gt = gt[..., half:]

            psnrs.append(_psnr_masked(img, gt))
            ssims.append(ssim(img, gt).item())
            lpipss.append(lpips_criterion(img[None], gt[None]).item())

            if store is None:
                continue
            H, W = int(v.image_height), int(v.image_width)
            sem = store.get(v.image_name, H, W)
            if sem is None:
                continue
            label_np = sem["label"].cpu().numpy()
            dt_np = sem["dt"].cpu().numpy()
            band = _band_mask(label_np, boundary_band)
            if band.any():
                n_band += 1
                bt = torch.as_tensor(band, device=img.device)
                inv = ~bt
                psnrs_b.append(_psnr_masked(img, gt, bt))
                psnrs_i.append(_psnr_masked(img, gt, inv))
                # zero the complement in BOTH images so LPIPS sees only the region
                lpipss_b.append(lpips_criterion((img * bt)[None], (gt * bt)[None]).item())
                lpipss_i.append(lpips_criterion((img * inv)[None], (gt * inv)[None]).item())

            if per_class:
                cls_np = (label_np // 10000).astype(np.int64)
                if classes is None:
                    class_ids = sorted(set(np.unique(cls_np).tolist()) - {0})
                else:
                    class_ids = [int(c) for c in classes if int(c) != 0]
                for c in class_ids:
                    mask = (cls_np == int(c)) & (dt_np > boundary_band)
                    if not mask.any():
                        continue
                    mt = torch.as_tensor(mask, device=img.device)
                    psnr_class[int(c)].append(_psnr_masked(img, gt, mt))
                    pixels_class[int(c)] += int(mask.sum())
                    if per_class_lpips:
                        lpips_class[int(c)].append(
                            lpips_criterion((img * mt)[None], (gt * mt)[None]).item())

    metrics = {
        "num_views": len(views),
        "psnr": _mean(psnrs),
        "ssim": _mean(ssims),
        "lpips": _mean(lpipss),
        "psnr_boundary": _mean(psnrs_b),
        "lpips_boundary": _mean(lpipss_b),
        "psnr_interior": _mean(psnrs_i),
        "lpips_interior": _mean(lpipss_i),
        "num_band_views": n_band,
    }
    if psnrs:
        metrics["psnr_p10"] = float(np.percentile(psnrs, 10))
        metrics["psnr_min"] = float(np.min(psnrs))
    for c, vals in psnr_class.items():
        metrics[f"psnr_class_{c}"] = _mean(vals)
        metrics[f"pixels_class_{c}"] = int(pixels_class[c])
        if per_class_lpips:
            metrics[f"lpips_class_{c}"] = _mean(lpips_class[c])

    def _f(x):
        return "n/a" if x is None else f"{x:.3f}"

    print(f"\n[{name}] {len(views)} views | PSNR {_f(metrics['psnr'])} | "
          f"SSIM {_f(metrics['ssim'])} | LPIPS {_f(metrics['lpips'])}")
    if n_band:
        print(f"  boundary: PSNR {_f(metrics['psnr_boundary'])} | LPIPS {_f(metrics['lpips_boundary'])} "
              f"| interior: PSNR {_f(metrics['psnr_interior'])} | LPIPS {_f(metrics['lpips_interior'])} "
              f"({n_band}/{len(views)} views with labels)")
    if per_class and psnr_class:
        parts = [f"c{c}:{_f(metrics[f'psnr_class_{c}'])}"
                 for c in sorted(psnr_class)]
        print("  per-class PSNR: " + " ".join(parts))
    return metrics


def run(dataset, iteration, pipe, skip_train, skip_test, boundary_band,
        json_out=None, lpips_net=DEFAULT_LPIPS_NET,
        adapter_name="composite", label_dir="",
        backend="inria", no_images=False,
        per_class=True, per_class_lpips=False, classes=None):
    # HLOC/COLMAP scenes here have no depth: force depth mode off.
    dataset.depths = ""
    _fill_model_defaults(dataset)

    if no_images:
        gaussians, scene = _load_eval_scene_no_images(dataset, iteration)
    else:
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

    bg = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0],
                      dtype=torch.float32, device="cuda")

    # Semantic labels (band/interior) — optional; a scene without
    # semantic_composite simply reports global metrics.
    store = None
    if LABELS_AVAILABLE:
        try:
            adapter = get_adapter(adapter_name, dataset.source_path,
                                  {"label_dir": label_dir or None})
            store = SemanticStore(adapter, device="cuda")
            print(f"[eval] label adapter: {adapter.meta()}")
        except Exception as e:
            print(f"[eval] no semantic labels ({e}); band/interior metrics disabled")
    else:
        print(f"[eval] WorldSplat-Prune import failed ({_LABELS_IMPORT_ERROR}); "
              f"band/interior metrics disabled")

    splits = {}
    if not skip_train:
        splits["train"] = scene.getTrainCameras()
    if not skip_test:
        splits["test"] = scene.getTestCameras()

    results = {
        "run_dir": os.path.abspath(dataset.model_path),
        "iteration": int(scene.loaded_iter),
        "gaussians": int(gaussians.get_xyz.shape[0]),
        "lpips_net": lpips_net,
        "splits": {},
    }

    for name, cams in splits.items():
        if not cams:
            print(f"[{name}] no cameras; skipped")
            continue
        # Rebuild the criterion per split so it is tagged with the chosen net.
        criterion = _make_lpips(lpips_net)
        results["splits"][name] = evaluate_split(
            gaussians, scene, dataset, pipe, cams, name, store, boundary_band,
            criterion, bg, backend=backend,
            images_dir=os.path.join(dataset.source_path, dataset.images),
            per_class=per_class, per_class_lpips=per_class_lpips,
            classes=classes)

    print(f"[eval] gaussians: {results['gaussians']}")
    if json_out:
        with open(json_out, "w") as f:
            json.dump(results, f, indent=1)
        print(f"[eval] wrote {json_out}")
    return results


def _make_lpips(net_type):
    """Instantiate the LPIPS module once (avoids a new VGG per call)."""
    from lpipsPyTorch.modules.lpips import LPIPS

    class _Criterion:
        def __init__(self, net):
            self.net = LPIPS(net, "0.1").to("cuda").eval()

        @torch.no_grad()
        def __call__(self, a, b):
            return self.net(a, b)

    return _Criterion(net_type)


if __name__ == "__main__":
    parser = ArgumentParser(description="WorldSplat-Prune photometric + boundary-restricted evaluation")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--boundary_band", default=4, type=int,
                        help="dilation half-width (px) of the boundary band")
    parser.add_argument("--json_out", default="", type=str, help="write metrics JSON here")
    parser.add_argument("--lpips_net", default=DEFAULT_LPIPS_NET, type=str,
                        choices=["alex", "vgg", "squeeze"])
    parser.add_argument("--backend", default="inria", choices=["inria", "gsplat"],
                        help="RGB rasterizer for evaluation")
    parser.add_argument("--no_images", action="store_true",
                        help="build cameras from sparse/0 (MiniCam) and load GT "
                             "frames on demand instead of loading every image")
    parser.add_argument("--no_per_class", action="store_true",
                        help="disable per-class interior PSNR")
    parser.add_argument("--per_class_lpips", action="store_true",
                        help="also compute per-class LPIPS (slower)")
    parser.add_argument("--classes", default=None, type=str,
                        help="comma-separated class ids for per-class metrics "
                             "(default: all present, excluding void)")
    # Label source for the band/interior split. Defaults are None so
    # get_combined_args lets the values saved in cfg_args at train time win;
    # fall back to the composite (class-only) adapter when neither source is
    # present.
    parser.add_argument("--label_adapter", default=None, type=str,
                        help="label adapter name (worldsplat_prune/datasets)")
    parser.add_argument("--label_dir", default=None, type=str,
                        help="per-view label directory (defaults per adapter)")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    print("Evaluating " + args.model_path)
    safe_state(args.quiet)
    adapter_name = getattr(args, "label_adapter", None)
    label_dir = getattr(args, "label_dir", None)
    classes = None
    if getattr(args, "classes", None):
        classes = [int(x) for x in str(args.classes).split(",") if x.strip()]
    run(model.extract(args), args.iteration, pipeline.extract(args),
        args.skip_train, args.skip_test, args.boundary_band,
        args.json_out or None, args.lpips_net,
        adapter_name=adapter_name or "composite",
        label_dir=label_dir or "",
        backend=args.backend, no_images=args.no_images,
        per_class=not args.no_per_class,
        per_class_lpips=args.per_class_lpips, classes=classes)
