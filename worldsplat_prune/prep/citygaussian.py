"""Bridge a CityGaussian pretrained model into the layout WorldSplat-Prune needs.

The HuggingFace CityGaussian checkpoints (e.g. ``SciArt.zip`` on
``TeslaYang123/CityGaussian``) ship **only**::

    <scene>/cameras.json
    <scene>/point_cloud/iteration_<N>/point_cloud.ply

-- no images, no COLMAP ``sparse/0`` and no ``cfg_args``. This module rebuilds
the missing pieces from what *is* there, so ``prune_model.py`` can run (route B
in the SciArt discussion):

* ``cameras.json`` -> ``sparse/0/cameras.txt`` + ``images.txt`` (COLMAP text).
  ``camera_to_JSON`` (``utils/camera_utils.py``) is an exact, invertible
  transform, so the round trip is lossless -- ``tests/test_citygaussian.py``
  proves it against :func:`worldsplat_prune.prep.scene_io.load_colmap_scene`.
* the Gaussian PLY -> ``sparse/0/points3D.txt`` + ``points3D.ply``. The initial
  SfM cloud is *not* used once a trained model is loaded, but the loader demands
  a points file, and the pseudo-label filter lifts votes onto these 3-D anchors -- the
  Gaussian centres are a sensible substitute when the COLMAP points are gone.
* a ``cfg_args`` stub so ``get_combined_args`` finds a file.

It also *verifies* that the raw images line up with ``cameras.json``:

* :func:`check_raw_images` -- fast, CPU-only: filenames exist, aspect ratios
  match the intrinsics;
* :func:`verify_render_vs_raw` -- renders each camera from the pretrained model
  and compares with the raw image (PSNR/SSIM), so a pose/naming mismatch is
  obvious (a matching view renders near-identically; a wrong one does not).

Pure parts (JSON/Ply/text IO) stay numpy/PIL-only (Ply is imported lazily); the
render path imports torch/CUDA lazily (Colab/GPU-time).

    python -m worldsplat_prune.prep.citygaussian --mode all \\
        --model_dir /content/scene/sciart_c9_r4 \\
        --images_dir /content/data/sciart/images \\
        --source_path /content/data/sciart
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from PIL import Image

# SH DC -> RGB (utils/sh_utils.py C0); kept local so this module needs no torch.
_SH_C0 = 0.28209479177387814


# --------------------------------------------------------------------------- #
# cameras.json                                                                #
# --------------------------------------------------------------------------- #
def load_cameras_json(model_dir: str | Path) -> list[dict]:
    """Load ``<model_dir>/cameras.json`` (a list; a dict is accepted too)."""
    path = Path(model_dir) / "cameras.json"
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = list(data.values())
    required = {"img_name", "width", "height", "position", "rotation", "fx", "fy"}
    for i, c in enumerate(data):
        missing = required - set(c)
        if missing:
            raise ValueError(f"cameras.json[{i}] missing {sorted(missing)}")
    return data


def rotmat2qvec(R: np.ndarray) -> np.ndarray:
    """World-to-camera rotation -> COLMAP quaternion (w, x, y, z).

    Mirrors ``scene/colmap_loader.py`` (copied so this module never imports the
    ``scene`` package, which pulls in torch).
    """
    R = np.asarray(R, dtype=np.float64)
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([
        [Rxx - Ryy - Rzz, 0, 0, 0],
        [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
        [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


def pose_from_json(entry: dict) -> tuple[np.ndarray, np.ndarray]:
    """``cameras.json`` entry -> graphdeco ``(R, T)`` (i.e. ``camera.R/T``).

    ``camera_to_JSON`` stores the **camera-to-world** rotation and centre, so
    inverting gives ``R = rotation`` and ``T = -R^T @ position``.
    """
    rot = np.asarray(entry["rotation"], dtype=np.float64)
    pos = np.asarray(entry["position"], dtype=np.float64)
    R = rot.T                     # `rotation` is c2w; graphdeco stores R_wc
    T = -(R @ pos)                # t_wc = -R_wc @ C
    return R, T


def fov_from_focal(focal: float, pixels: int) -> float:
    return 2.0 * math.atan(0.5 * pixels / float(focal))


def _image_name(img_name: str, ext: str) -> str:
    """Append ``ext`` only when ``img_name`` has no suffix of its own."""
    return img_name if Path(img_name).suffix or not ext else f"{img_name}{ext}"


def cameras_json_to_sparse(cameras: Sequence[dict], sparse_dir: str | Path,
                           *, image_prefix: str = "",
                           image_suffix: str = "",
                           resolution: int = 1) -> dict:
    """Write COLMAP text ``cameras.txt`` + ``images.txt`` from cameras.json.

    One COLMAP camera is emitted per distinct ``(fx, fy, w, h)``, one image per
    entry (principal point assumed centred, as graphdeco only stores FoVx/FoVy).
    Returns a small summary dict.
    """
    sparse_dir = Path(sparse_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    cam_lines = ["# Camera list (rebuilt from cameras.json)"]
    img_lines = ["# Image list (rebuilt from cameras.json)"]
    cam_ids: dict = {}
    next_cam = 1

    for image_id, entry in enumerate(sorted(cameras, key=lambda c: c["img_name"]), start=1):
        k = max(int(resolution), 1)
        w = max(1, round(int(entry["width"]) / k))
        h = max(1, round(int(entry["height"]) / k))
        fx, fy = float(entry["fx"]) / k, float(entry["fy"]) / k
        key = (round(fx, 6), round(fy, 6), w, h)
        if key not in cam_ids:
            cam_ids[key] = next_cam
            cam_lines.append(
                f"{next_cam} PINHOLE {w} {h} "
                f"{fx:.10f} {fy:.10f} {w / 2.0:.10f} {h / 2.0:.10f}")
            next_cam += 1
        cid = cam_ids[key]

        rot = np.asarray(entry["rotation"], dtype=np.float64)
        pos = np.asarray(entry["position"], dtype=np.float64)
        R_wc = rot.T
        t_wc = -R_wc @ pos
        q = rotmat2qvec(R_wc)
        name = f"{image_prefix}{_image_name(entry['img_name'], image_suffix)}"
        pose = " ".join(f"{v:.10f}" for v in q) + " " + \
            " ".join(f"{v:.10f}" for v in t_wc)
        img_lines.append(f"{image_id} {pose} {cid} {name}")
        img_lines.append("")   # points2D line (empty)

    (sparse_dir / "cameras.txt").write_text("\n".join(cam_lines) + "\n")
    (sparse_dir / "images.txt").write_text("\n".join(img_lines) + "\n")
    return {"n_images": len(cameras), "n_cameras": next_cam - 1,
            "sparse_dir": str(sparse_dir)}


# --------------------------------------------------------------------------- #
# points3D from the Gaussian PLY                                              #
# --------------------------------------------------------------------------- #
def _max_iteration(model_dir: Path) -> int:
    iters = []
    for d in (model_dir / "point_cloud").glob("iteration_*"):
        try:
            iters.append(int(d.name.split("_")[-1]))
        except ValueError:
            continue
    if not iters:
        raise FileNotFoundError(f"no point_cloud/iteration_* under {model_dir}")
    return max(iters)


def gaussian_ply_to_points(ply_path: str | Path, *,
                           max_points: Optional[int] = None,
                           seed: int = 0):
    """Read a graphdeco Gaussian PLY -> ``(xyz [P,3] f4, rgb [P,3] u1)``.

    Only the centres and the SH DC term (colour) are read; ``max_points``
    subsamples (preferring the most opaque Gaussians).
    """
    from plyfile import PlyData  # lazy

    v = PlyData.read(str(ply_path))["vertex"]
    names = set(v.data.dtype.names or ())
    xyz = np.stack([np.asarray(v["x"]), np.asarray(v["y"]),
                    np.asarray(v["z"])], axis=1).astype(np.float32)
    if {"f_dc_0", "f_dc_1", "f_dc_2"} <= names:
        dc = np.stack([np.asarray(v[f"f_dc_{i}"]) for i in range(3)], axis=1)
        rgb = np.clip(0.5 + _SH_C0 * dc, 0.0, 1.0) * 255.0
    else:
        rgb = np.full((xyz.shape[0], 3), 255.0)
    rgb = rgb.astype(np.uint8)

    if max_points is not None and 0 < int(max_points) < xyz.shape[0]:
        n = int(max_points)
        if "opacity" in names:
            order = np.argsort(-np.asarray(v["opacity"]))[:n]
        else:
            order = np.random.default_rng(seed).choice(xyz.shape[0], n, replace=False)
        xyz, rgb = xyz[order], rgb[order]
    return xyz, rgb


def write_points3D(xyz: np.ndarray, rgb: np.ndarray, sparse_dir: str | Path):
    """Write ``points3D.txt`` (COLMAP text) and ``points3D.ply`` for the loader."""
    from plyfile import PlyData, PlyElement  # lazy

    sparse_dir = Path(sparse_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    n = xyz.shape[0]
    ids = np.arange(1, n + 1, dtype=np.float64)[:, None]
    err = np.zeros((n, 1), dtype=np.float64)
    table = np.hstack([ids, xyz.astype(np.float64), rgb.astype(np.float64), err])
    with open(sparse_dir / "points3D.txt", "w") as fid:
        fid.write("# 3D point list (rebuilt from Gaussian centres)\n")
        np.savetxt(fid, table, fmt="%d %.6f %.6f %.6f %d %d %d %.1f")

    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"),
             ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
             ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    arr = np.zeros(xyz.shape[0], dtype=dtype)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["red"], arr["green"], arr["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(sparse_dir / "points3D.ply"))
    return sparse_dir / "points3D.ply"


def build_sparse_from_cameras_json(model_dir: str | Path, *,
                                   out_dir: str | Path | None = None,
                                   iteration: Optional[int] = None,
                                   max_points: Optional[int] = None,
                                   image_prefix: str = "",
                                   image_suffix: str = "",
                                   resolution: int = 1) -> dict:
    """Rebuild ``sparse/0/`` {cameras,images,points3D}.txt/ply from a checkpoint.

    ``out_dir`` defaults to ``model_dir`` (so the checkpoint becomes a runnable
    ``--source_path``); pass a separate dir to keep the checkpoint pristine.
    ``image_suffix`` (e.g. ``".jpg"``) makes the written image names match files
    that carry an extension (``000000`` -> ``000000.jpg``). ``resolution`` > 1
    scales the written intrinsics/size down to match downscaled renders.
    """
    model_dir = Path(model_dir)
    out_dir = Path(out_dir) if out_dir is not None else model_dir
    sparse = out_dir / "sparse" / "0"

    cameras = load_cameras_json(model_dir)
    summary = cameras_json_to_sparse(cameras, sparse, image_prefix=image_prefix,
                                     image_suffix=image_suffix,
                                     resolution=resolution)

    if iteration is None:
        iteration = _max_iteration(model_dir)
    ply = model_dir / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    xyz, rgb = gaussian_ply_to_points(ply, max_points=max_points)
    write_points3D(xyz, rgb, sparse)

    summary.update({"out_dir": str(out_dir), "iteration": int(iteration),
                    "n_points": int(xyz.shape[0]), "points_ply": str(ply)})
    return summary


# --------------------------------------------------------------------------- #
# cfg_args stub                                                               #
# --------------------------------------------------------------------------- #
def write_cfg_args(model_dir: str | Path, *, source_path: str | Path,
                   sh_degree: int = 3, resolution: int = 1,
                   images: str = "images", white_background: bool = False,
                   eval: bool = False, train_test_exp: bool = False,
                   data_device: str = "cuda") -> Path:
    """Write a minimal ``cfg_args`` (a Python ``Namespace(...)`` repr).

    ``get_combined_args`` reads this file with ``open()``; without it (the
    shipped zips have none) it raises ``FileNotFoundError``.
    """
    model_dir = Path(model_dir)
    text = (
        "Namespace("
        f"source_path={str(source_path)!r}, model_path={str(model_dir)!r}, "
        f"images={images!r}, depths='', resolution={int(resolution)}, "
        f"white_background={bool(white_background)}, eval={bool(eval)}, "
        f"train_test_exp={bool(train_test_exp)}, data_device={data_device!r}, "
        f"sh_degree={int(sh_degree)})\n")
    path = model_dir / "cfg_args"
    path.write_text(text)
    return path


# --------------------------------------------------------------------------- #
# verification                                                                #
# --------------------------------------------------------------------------- #
def check_raw_images(images_dir: str | Path, cameras: Sequence[dict], *,
                     aspect_tol: float = 0.02, max_report: int = 20) -> dict:
    """Fast CPU check that raw images correspond to ``cameras.json`` entries.

    Checks existence and that the image aspect ratio matches the intrinsics
    (``width``/``height``). A size mismatch is a warning (the loader will
    resize); a *missing* file or aspect mismatch means the naming/pose pairing
    is wrong.
    """
    images_dir = Path(images_dir)
    rows = []
    n_missing = n_aspect_bad = 0
    for c in cameras:
        p = images_dir / c["img_name"]
        exp_w, exp_h = int(c["width"]), int(c["height"])
        if not p.exists():
            n_missing += 1
            rows.append({"name": c["img_name"], "status": "missing"})
            continue
        with Image.open(p) as im:
            w, h = im.size
        aspect = w / h
        exp_aspect = exp_w / exp_h
        aspect_ok = abs(aspect - exp_aspect) <= aspect_tol * exp_aspect
        if not aspect_ok:
            n_aspect_bad += 1
        rows.append({"name": c["img_name"], "status": "ok" if aspect_ok else "aspect",
                     "size": [w, h], "expected": [exp_w, exp_h],
                     "aspect_ok": aspect_ok})
    return {"n_images": len(cameras), "n_missing": n_missing,
            "n_aspect_bad": n_aspect_bad, "images_dir": str(images_dir),
            "rows": rows[:max_report]}


def _psnr(a, b) -> float:
    import torch
    mse = torch.mean((a - b) ** 2).item()
    return 100.0 if mse <= 0 else float(-10.0 * math.log10(mse))


def verify_render_vs_raw(model_dir: str | Path, images_dir: str | Path, *,
                         iteration: Optional[int] = None, sh_degree: int = 3,
                         white_background: bool = False,
                         max_views: Optional[int] = None, device: str = "cuda",
                         separate_sh: bool = False) -> dict:
    """Render each camera from the pretrained model and compare to the raw image.

    A correct image<->pose pairing renders (near-)identically; a mismatched name
    or pose gives a low PSNR. Returns per-view PSNR/SSIM and a summary; needs
    CUDA + the CityGaussian rasterizer.
    """
    import torch
    from types import SimpleNamespace
    from scene.gaussian_model import GaussianModel
    from scene.cameras import Camera
    from gaussian_renderer import render

    model_dir, images_dir = Path(model_dir), Path(images_dir)
    cameras = sorted(load_cameras_json(model_dir), key=lambda c: c["img_name"])
    if max_views is not None:
        cameras = cameras[:int(max_views)]
    if iteration is None:
        iteration = _max_iteration(model_dir)

    gaussians = GaussianModel(sh_degree)
    gaussians.load_ply(str(model_dir / "point_cloud"
                           / f"iteration_{iteration}" / "point_cloud.ply"))

    pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False,
                           debug=False, antialiasing=False)
    bg = torch.tensor([1.0, 1.0, 1.0] if white_background else [0.0, 0.0, 0.0],
                      dtype=torch.float32, device=device)
    try:
        from utils.loss_utils import ssim as _ssim
    except Exception:                                   # pragma: no cover
        _ssim = None

    rows = []
    with torch.no_grad():
        for c in cameras:
            w, h = int(c["width"]), int(c["height"])
            with Image.open(images_dir / c["img_name"]) as im:
                image = im.convert("RGB")
            R, T = pose_from_json(c)
            fovx = fov_from_focal(c["fx"], w)
            fovy = fov_from_focal(c["fy"], h)
            cam = Camera(resolution=(w, h), colmap_id=int(c.get("id", 0)),
                         R=R, T=T, FoVx=fovx, FoVy=fovy, depth_params=None,
                         image=image, invdepthmap=None, image_name=c["img_name"],
                         uid=int(c.get("id", 0)), data_device=device)
            rendered = render(cam, gaussians, pipe, bg,
                              separate_sh=separate_sh)["render"]
            gt = cam.original_image[0:3]
            psnr = _psnr(rendered, gt)
            ssim = float(_ssim(rendered[None], gt[None]).item()) if _ssim else None
            rows.append({"name": c["img_name"], "psnr": psnr, "ssim": ssim})

    psnrs = [r["psnr"] for r in rows]
    return {"model_dir": str(model_dir), "images_dir": str(images_dir),
            "iteration": int(iteration), "n_views": len(rows),
            "psnr_mean": float(np.mean(psnrs)) if psnrs else 0.0,
            "psnr_min": float(np.min(psnrs)) if psnrs else 0.0,
            "rows": rows}


def stage_pixsfm_images(raw_images_dir: str | Path, pixsfm_dir: str | Path,
                        out_dir: str | Path, *, cameras: Optional[Sequence[dict]] = None,
                        splits: Sequence[str] = ("train", "val"),
                        image_ext: str = "", overwrite: bool = False) -> dict:
    """Undistort + rename raw photos to the names ``cameras.json`` expects.

    Mirrors CityGaussian/MegaNeRF ``copy_images.py``: reads
    ``<pixsfm_dir>/mappings.txt`` (``raw_name,metadata_name``), loads the PixSfM
    camera in ``<pixsfm_dir>/{train,val}/metadata/<metadata_name>`` (keys
    ``intrinsics`` ``[fx,fy,cx,cy]``, ``distortion``, ``H``, ``W``), undistorts
    the raw photo and writes ``<out_dir>/<name>``. With ``cameras``, ``<name>``
    is the matching ``cameras.json`` ``img_name`` (extension included); else
    ``<stem><raw_ext>``. Needs ``cv2`` + ``torch`` (lazy) — Colab/GPU-time.
    """
    import cv2                                                     # lazy
    import torch                                                   # lazy

    raw_images_dir, pixsfm_dir, out_dir = (
        Path(raw_images_dir), Path(pixsfm_dir), Path(out_dir))
    mappings = pixsfm_dir / "mappings.txt"
    if not mappings.exists():
        raise FileNotFoundError(f"no mappings.txt under {pixsfm_dir}")

    # Resolve raw photos whether unzipped flat or nested (index by relative
    # path, basename, and lowercased basename).
    raw_index: dict = {}
    for p in Path(raw_images_dir).rglob("*"):
        if p.is_file():
            raw_index.setdefault(p.relative_to(raw_images_dir).as_posix(), p)
            raw_index.setdefault(p.name, p)
            raw_index.setdefault(p.name.lower(), p)

    name_for: dict = {}
    if cameras is not None:
        for c in cameras:
            name_for[Path(c["img_name"]).stem] = c["img_name"]

    out_dir.mkdir(parents=True, exist_ok=True)
    n_written = n_skipped = 0
    for line in mappings.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        raw_name, meta_name = [t.strip() for t in line.split(",")]
        meta_path = None
        for split in splits:
            cand = pixsfm_dir / split / "metadata" / meta_name
            if cand.exists():
                meta_path = cand
                break
        if meta_path is None:
            raise FileNotFoundError(
                f"metadata for {meta_name!r} not found under {pixsfm_dir}")

        stem = Path(meta_name).stem
        out_name = _image_name(name_for.get(stem, f"{stem}{Path(raw_name).suffix}"),
                               image_ext)
        dst = out_dir / out_name
        if dst.exists() and not overwrite:
            n_skipped += 1
            continue

        meta = torch.load(meta_path, map_location="cpu")
        k = meta["intrinsics"]
        K = np.array([[float(k[0]), 0.0, float(k[2])],
                      [0.0, float(k[1]), float(k[3])],
                      [0.0, 0.0, 1.0]])
        src = (raw_index.get(raw_name)
               or raw_index.get(Path(raw_name).name)
               or raw_index.get(Path(raw_name).name.lower()))
        if src is None:
            raise FileNotFoundError(
                f"raw image {raw_name!r} not found under {raw_images_dir}")
        distorted = cv2.imread(str(src))
        if distorted is None:
            raise FileNotFoundError(f"raw image unreadable: {src}")
        undistorted = cv2.undistort(distorted, K, meta["distortion"].numpy())
        cv2.imwrite(str(dst), undistorted)
        n_written += 1
    return {"n_written": n_written, "n_skipped": n_skipped,
            "out_dir": str(out_dir), "pixsfm_dir": str(pixsfm_dir)}


def render_dataset_views(model_dir: str | Path, out_dir: str | Path, *,
                         cameras: Optional[Sequence[dict]] = None,
                         iteration: Optional[int] = None, sh_degree: int = 3,
                         image_ext: str = ".jpg", white_background: bool = False,
                         resolution: int = 1, max_views: Optional[int] = None,
                         view_range: Optional[Sequence[int]] = None,
                         skip_existing: bool = True, backend: str = "inria",
                         device: str = "cuda", separate_sh: bool = False,
                         quality: int = 95) -> dict:
    """Render every ``cameras.json`` view from the checkpoint (route C).

    Writes ``<out_dir>/<img_name><image_ext>``. Needs CUDA + a rasterizer.

    ``backend``: ``"inria"`` (the Graphdeco rasterizer this repo uses) or
    ``"gsplat"`` (nerfstudio-project ``gsplat``; lighter forward pass, may avoid
    OOM — the camera is passed as ``viewmat``/``Ks``).

    Large scenes OOM at full resolution, so:
    * ``resolution`` > 1 renders at ``size / resolution`` — use the *same* value
      in :func:`build_sparse_from_cameras_json` (it scales the intrinsics down);
    * ``view_range=(start, stop)`` renders a slice and ``skip_existing`` skips
      already-rendered files, so you can chunk across sessions.
    """
    import torch
    from scene.gaussian_model import GaussianModel

    if backend not in ("inria", "gsplat"):
        raise ValueError(f"backend must be 'inria' or 'gsplat', got {backend!r}")

    model_dir, out_dir = Path(model_dir), Path(out_dir)
    if cameras is None:
        cameras = load_cameras_json(model_dir)
    cameras = sorted(cameras, key=lambda c: c["img_name"])
    if view_range is not None:
        cameras = cameras[int(view_range[0]):int(view_range[1])]
    elif max_views is not None:
        cameras = cameras[:int(max_views)]
    if iteration is None:
        iteration = _max_iteration(model_dir)
    k = max(int(resolution), 1)

    gaussians = GaussianModel(sh_degree)
    gaussians.load_ply(str(model_dir / "point_cloud"
                           / f"iteration_{iteration}" / "point_cloud.ply"))
    bg = torch.tensor([1.0, 1.0, 1.0] if white_background else [0.0, 0.0, 0.0],
                      dtype=torch.float32, device=device)
    out_dir.mkdir(parents=True, exist_ok=True)

    if backend == "inria":
        from types import SimpleNamespace
        from scene.cameras import Camera
        from gaussian_renderer import render
        pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False,
                               debug=False, antialiasing=False)
    else:
        from gsplat import rasterization

    n_written = n_skipped = 0
    with torch.no_grad():
        for c in cameras:
            w, h = int(c["width"]), int(c["height"])
            W, H = max(1, round(w / k)), max(1, round(h / k))
            dst = out_dir / _image_name(c["img_name"], image_ext)
            if skip_existing and dst.exists():
                n_skipped += 1
                continue
            R, T = pose_from_json(c)           # R = camera-to-world, T = t_wc
            if backend == "gsplat":
                # gsplat wants a world-to-camera viewmat + OpenCV intrinsics.
                vm = torch.eye(4, dtype=torch.float32, device=device)
                vm[:3, :3] = torch.as_tensor(R.T, dtype=torch.float32, device=device)
                vm[:3, 3] = torch.as_tensor(T, dtype=torch.float32, device=device)
                Ks = torch.tensor(
                    [[c["fx"] / k, 0.0, W / 2.0],
                     [0.0, c["fy"] / k, H / 2.0],
                     [0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
                rc, ra, _ = rasterization(
                    gaussians.get_xyz, gaussians.get_rotation, gaussians.get_scaling,
                    gaussians.get_opacity.reshape(-1), gaussians.get_features,
                    vm[None], Ks[None], W, H, sh_degree=sh_degree,
                    backgrounds=None)
                alpha = ra[0]
                if alpha.dim() == 2:
                    alpha = alpha[..., None]
                rgb = rc[0] + (1.0 - alpha) * bg
                arr = (rgb.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype("uint8")
            else:
                cam = Camera(resolution=(W, H), colmap_id=int(c.get("id", 0)), R=R, T=T,
                             FoVx=fov_from_focal(c["fx"], w), FoVy=fov_from_focal(c["fy"], h),
                             depth_params=None, image=Image.new("RGB", (W, H)),
                             invdepthmap=None, image_name=c["img_name"],
                             uid=int(c.get("id", 0)), data_device=device)
                rendered = render(cam, gaussians, pipe, bg,
                                  separate_sh=separate_sh)["render"]
                arr = (rendered.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
                       * 255.0).astype("uint8")
            img = Image.fromarray(arr)
            if dst.suffix.lower() in (".jpg", ".jpeg"):
                img.save(dst, quality=int(quality))
            else:
                img.save(dst)
            n_written += 1
            del arr, img
            torch.cuda.empty_cache()
    return {"n_written": n_written, "n_skipped": n_skipped, "out_dir": str(out_dir),
            "image_ext": image_ext, "resolution": k, "backend": backend,
            "iteration": int(iteration)}


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #
def _main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Rebuild/verify a CityGaussian checkpoint for WorldSplat-Prune")
    ap.add_argument("--mode", required=True,
                    choices=["sparse", "cfg", "check", "verify", "stage",
                             "render", "all"])
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--images_dir", default=None)
    ap.add_argument("--source_path", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--raw_images_dir", default=None,
                    help="stage: raw UrbanScene3D photos")
    ap.add_argument("--pixsfm_dir", default=None,
                    help="stage: MegaNeRF sci-art-pixsfm dir (mappings.txt + metadata/)")
    ap.add_argument("--iteration", type=int, default=None)
    ap.add_argument("--sh_degree", type=int, default=3)
    ap.add_argument("--resolution", type=int, default=1)
    ap.add_argument("--render_resolution", type=int, default=1,
                    help="downscale factor for render/sparse (route C); e.g. 4")
    ap.add_argument("--backend", default="inria", choices=["inria", "gsplat"],
                    help="render backend (render mode)")
    ap.add_argument("--max_points", type=int, default=None)
    ap.add_argument("--max_views", type=int, default=None)
    ap.add_argument("--image_prefix", default="")
    ap.add_argument("--image_ext", default=".jpg",
                    help="image suffix used by sparse/render/stage (e.g. .jpg)")
    args = ap.parse_args(argv)

    source_path = args.source_path or args.out_dir or args.model_dir
    out = {}

    if args.mode in ("sparse", "all"):
        out["sparse"] = build_sparse_from_cameras_json(
            args.model_dir, out_dir=args.out_dir, iteration=args.iteration,
            max_points=args.max_points, image_prefix=args.image_prefix,
            image_suffix=args.image_ext, resolution=args.render_resolution)
    if args.mode in ("cfg", "all"):
        out["cfg_args"] = str(write_cfg_args(
            args.model_dir, source_path=source_path, sh_degree=args.sh_degree,
            resolution=args.resolution))
    if args.mode == "stage" or (args.mode == "all" and args.raw_images_dir
                                and args.pixsfm_dir and args.images_dir):
        if not (args.raw_images_dir and args.pixsfm_dir and args.images_dir):
            ap.error("--raw_images_dir --pixsfm_dir --images_dir are required for stage")
        out["stage"] = stage_pixsfm_images(
            args.raw_images_dir, args.pixsfm_dir, args.images_dir,
            cameras=load_cameras_json(args.model_dir), image_ext=args.image_ext)
    if args.mode == "render" or (args.mode == "all" and args.images_dir):
        if not args.images_dir:
            ap.error("--images_dir (output dir) is required for render")
        out["render"] = render_dataset_views(
            args.model_dir, args.images_dir, iteration=args.iteration,
            sh_degree=args.sh_degree, image_ext=args.image_ext,
            resolution=args.render_resolution, max_views=args.max_views,
            backend=args.backend)
    if args.mode in ("check", "all"):
        if not args.images_dir:
            ap.error("--images_dir is required for --mode check/verify")
        out["check"] = check_raw_images(
            args.images_dir, load_cameras_json(args.model_dir))
    if args.mode in ("verify", "all"):
        if not args.images_dir:
            ap.error("--images_dir is required for --mode check/verify")
        out["verify"] = verify_render_vs_raw(
            args.model_dir, args.images_dir, iteration=args.iteration,
            sh_degree=args.sh_degree, max_views=args.max_views)

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "load_cameras_json", "rotmat2qvec", "pose_from_json", "fov_from_focal",
    "cameras_json_to_sparse", "gaussian_ply_to_points", "write_points3D",
    "build_sparse_from_cameras_json", "write_cfg_args", "check_raw_images",
    "stage_pixsfm_images", "render_dataset_views", "verify_render_vs_raw",
]
