"""GauU-Scene ingestion — CityGaussianV2 checkpoint -> Inria model dir (T1, spec §6).

Torch-free scaffold (mirrors :mod:`worldsplat_prune.prep.scene_io`): turns a
pre-trained CityGaussianV2 GauU checkpoint (a ``gs-lightning`` export) into the
Inria/GRAPHDECO layout ``prune_model.py`` / ``eval_worldsplat.py`` consume::

    <model_dir>/
      point_cloud/iteration_<N>/point_cloud.ply   # from `ckpt2ply`
      cameras.json                                # COLMAP loader, --eval (llffhold=8)
      input.ply                                   # COLMAP points3D + colors
      cfg_args                                    # eval-able Namespace
      lidar/reference.ply                         # aligned LiDAR (T5 / geometry-edge term)

The *scene* lives at ``<DATASET_ROOT>/gauu/<scene>`` (``images/`` +
``sparse/0`` + ``semantic_composite/``). ``cfg_args.source_path`` points there, so
:class:`scene.Scene` reads the COLMAP model directly; ``cameras.json`` /
``input.ply`` are convenience artifacts for the evaluator. Labels are class-only
composite maps (T2, :mod:`worldsplat_prune.frontend.segformer`) consumed by the
existing ``--label_adapter composite`` path — **no new adapter** (class-only).

Nothing here imports torch: dataset prep stays CPU-testable
(``tests/test_ingest_gauu.py``). The heavy ``ckpt2ply`` step belongs to
CityGaussianV2 / gs-lightning and runs in the companion notebook
(``Ingest_GauU.ipynb``, Colab/GPU); pass its output with ``--src_point_cloud``
(a ``point_cloud/iteration_*`` tree) or a single ``--ckpt_ply``.

    python -m worldsplat_prune.prep.ingest_gauu \\
        --scene_dir  "$DATASET_ROOT/gauu/upper_campus" \\
        --model_dir  "$HOME_DIR/output/gauu_upper_campus" \\
        --src_point_cloud /content/CityGaussianV2/outputs/upper_campus/point_cloud \\
        --lidar      "$DATASET_ROOT/gauu/upper_campus/lidar/reference.ply" \\
        --downsample 3.4175
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from PIL import Image

from ..semantic_utils import IMAGE_EXTS
from . import scene_io as sio

# CityGaussianV2 GauU: drone imagery is rectified -> PINHOLE, no distortion.
EXPECTED_CAMERA_MODEL = "PINHOLE"

# `utils/image_downsample.py --factor 3.4175` (gs-lightning) shrinks the
# 5472x3648 frames to ~1600 px wide, matching the Inria loader's 1.6K cap.
DEFAULT_DOWNSAMPLE_FACTOR = 3.4175
DEFAULT_SH_DEGREE = 3
DEFAULT_LLFFHOLD = 8
DEFAULT_SPARSE_SUBDIR = "sparse/0"


# --------------------------------------------------------------------------- #
# images                                                                        #
# --------------------------------------------------------------------------- #
def _lanczos():
    """LANCZOS filter across Pillow versions (``Image.Resampling`` >= 9.1)."""
    return getattr(getattr(Image, "Resampling", Image), "LANCZOS")


def list_images(images_dir: str | Path, exts=IMAGE_EXTS) -> List[Path]:
    """Sorted image paths directly under ``images_dir`` (non-recursive)."""
    images_dir = Path(images_dir)
    if not images_dir.exists():
        return []
    return sorted(p for p in images_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in exts)


def downsample_images(scene_dir: str | Path, factor: float, *,
                      images_subdir: str = "images",
                      out_subdir: Optional[str] = None,
                      exts=IMAGE_EXTS, overwrite: bool = False) -> dict:
    """Resize ``<scene>/images`` by ``factor`` (LANCZOS), in place or to a sibling.

    ``out_subdir=None`` (default) writes **in place** (the gs-lightning
    convention); give a name (e.g. ``"images_down"``) to keep the originals.
    Images already at the target size are skipped unless ``overwrite``.
    """
    factor = float(factor)
    if factor <= 0:
        raise ValueError(f"factor must be > 0 (got {factor})")
    scene_dir = Path(scene_dir)
    src = scene_dir / images_subdir
    dst = (scene_dir / out_subdir) if out_subdir else src
    dst.mkdir(parents=True, exist_ok=True)

    n_in = n_written = n_skipped = 0
    for p in list_images(src, exts):
        n_in += 1
        with Image.open(p) as im:
            w, h = im.size
            target = (max(1, round(w / factor)), max(1, round(h / factor)))
            if target == (w, h) and not overwrite:
                n_skipped += 1
                continue
            resized = im.resize(target, _lanczos())
        out = dst / p.name
        resized.save(out)
        n_written += 1
    return {"factor": factor, "n_images": n_in, "n_written": n_written,
            "n_skipped": n_skipped, "out_dir": str(dst)}


# --------------------------------------------------------------------------- #
# cameras.json (replicates scene/scene.dataset_readers + utils.camera_utils)    #
# --------------------------------------------------------------------------- #
def _camera_entry(cid: int, cam: "sio.Camera") -> dict:
    """One ``cameras.json`` record for a COLMAP camera (exact repo semantics).

    Mirrors ``utils.camera_utils.camera_to_JSON``: with the repo's
    ``R = qvec2rotmat(qvec)^T`` and ``T = tvec``, the JSON ``rotation`` is
    ``qvec2rotmat(qvec)^T`` and the ``position`` is ``-rotation @ tvec``; the
    PINHOLE focal lengths are returned verbatim (``fov2focal(FovX, W) == fx``).
    """
    q = np.asarray(cam.R_wc, dtype=np.float64)          # qvec2rotmat(qvec)
    t = np.asarray(cam.t_wc, dtype=np.float64)          # tvec
    rot = q.T
    pos = -(rot @ t)
    return {
        "id": int(cid),
        "img_name": Path(cam.name).stem,
        "width": int(cam.width),
        "height": int(cam.height),
        "position": [float(x) for x in pos.tolist()],
        "rotation": [[float(x) for x in row] for row in rot.tolist()],
        "fy": float(cam.fy),
        "fx": float(cam.fx),
    }


def build_cameras_json(scene_dir: str | Path, *,
                       sparse_subdir: str = DEFAULT_SPARSE_SUBDIR,
                       eval: bool = True, llffhold: int = DEFAULT_LLFFHOLD) -> List[dict]:
    """Build the ``cameras.json`` payload from a COLMAP scene (torch-free).

    Split matches ``readColmapSceneInfo(..., eval=True)``: names sorted, every
    ``llffhold``-th is test; the list is ordered ``test_cameras + train_cameras``.
    """
    scene_dir = Path(scene_dir)
    scene = sio.load_colmap_scene(scene_dir / sparse_subdir)

    names = sorted(c.name for c in scene.cameras)
    test_names = set(names[::llffhold]) if (eval and llffhold) else set()
    by_stem = sorted(scene.cameras, key=lambda c: Path(c.name).stem)
    test = [c for c in by_stem if c.name in test_names]
    train = [c for c in by_stem if c.name not in test_names]

    entries: List[dict] = []
    for cid, cam in enumerate(test + train):
        entries.append(_camera_entry(cid, cam))
    return entries


def write_cameras_json(model_dir: str | Path, entries: Sequence[dict]) -> Path:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / "cameras.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(list(entries), f)
    return path


# --------------------------------------------------------------------------- #
# input.ply (COLMAP points3D -> binary PLY; matches repo `storePly`)            #
# --------------------------------------------------------------------------- #
def write_point_cloud_ply(path: str | Path, xyz: np.ndarray, rgb: np.ndarray) -> Path:
    """Write an ``x y z red green blue`` binary-little-endian PLY."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    rgb = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
    n = int(xyz.shape[0])
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    with open(path, "wb") as f:
        f.write(header)
        for i in range(n):
            f.write(struct.pack("<fffBBB", *xyz[i].tolist(), *rgb[i].tolist()))
    return path


def build_input_ply(scene_dir: str | Path, out_path: str | Path, *,
                    sparse_subdir: str = DEFAULT_SPARSE_SUBDIR) -> Path:
    """COLMAP ``points3D`` + colors -> ``out_path`` (the model dir's input.ply)."""
    scene = sio.load_colmap_scene(Path(scene_dir) / sparse_subdir)
    return write_point_cloud_ply(out_path, scene.xyz, scene.rgb)


# --------------------------------------------------------------------------- #
# cfg_args                                                                      #
# --------------------------------------------------------------------------- #
def make_cfg_args(source_path: str | Path, model_path: str | Path, *,
                  sh_degree: int = DEFAULT_SH_DEGREE, images: str = "images",
                  eval: bool = True, resolution: int = -1,
                  white_background: bool = False, train_test_exp: bool = False,
                  data_device: str = "cuda") -> argparse.Namespace:
    """An eval-able ``cfg_args`` Namespace the driver/evaluator can read."""
    return argparse.Namespace(
        sh_degree=int(sh_degree), source_path=str(source_path),
        model_path=str(model_path), images=images, depths="", resolution=int(resolution),
        white_background=bool(white_background), train_test_exp=bool(train_test_exp),
        data_device=data_device, eval=bool(eval))


def write_cfg_args(model_dir: str | Path, ns: argparse.Namespace) -> Path:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / "cfg_args"
    with open(path, "w", encoding="utf-8") as f:
        f.write(repr(ns))
    return path


def read_cfg_args(model_dir: str | Path) -> argparse.Namespace:
    """Parse a ``cfg_args`` file back into a Namespace (for verification)."""
    text = (Path(model_dir) / "cfg_args").read_text(encoding="utf-8")
    return eval(text, {"Namespace": argparse.Namespace})  # noqa: S307 (trusted, local)


# --------------------------------------------------------------------------- #
# point cloud (ckpt2ply output) + LiDAR                                         #
# --------------------------------------------------------------------------- #
def find_point_cloud(src: str | Path) -> tuple:
    """Resolve ``src`` to ``(ply_path, iteration)``; picks the max iteration.

    ``src`` may be a single ``point_cloud.ply`` or a directory holding
    ``iteration_<N>/point_cloud.ply`` (the Inria / gs-lightning layout).
    """
    src = Path(src)
    if src.is_file():
        # iteration from the parent dir name if it looks like iteration_<N>
        parent = src.parent.name
        it = int(parent.split("_")[-1]) if parent.startswith("iteration_") else 0
        return src, it
    if src.is_dir():
        cands = sorted(src.glob("iteration_*/point_cloud.ply"),
                       key=lambda p: int(p.parent.name.split("_")[-1]))
        if not cands:
            # maybe point_cloud.ply directly under src
            direct = src / "point_cloud.ply"
            if direct.exists():
                return direct, 0
            raise FileNotFoundError(f"no point_cloud.ply under {src}")
        best = cands[-1]
        return best, int(best.parent.name.split("_")[-1])
    raise FileNotFoundError(f"point cloud source not found: {src}")


def copy_point_cloud(src: str | Path, model_dir: str | Path) -> int:
    """Copy a PLY into ``<model_dir>/point_cloud/iteration_<N>/point_cloud.ply``.

    Returns the iteration ``N``. Validates the PLY magic so a truncated
    ``ckpt2ply`` export fails loudly instead of at eval time.
    """
    ply, it = find_point_cloud(src)
    with open(ply, "rb") as f:
        if f.read(3) != b"ply":
            raise ValueError(f"not a PLY file: {ply}")
    dst = Path(model_dir) / "point_cloud" / f"iteration_{int(it)}" / "point_cloud.ply"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ply, dst)
    return int(it)


def copy_lidar(lidar_src: str | Path, model_dir: str | Path, *,
               subdir: str = "lidar", name: str = "reference.ply") -> bool:
    """Keep the aligned LiDAR cloud at ``<model_dir>/lidar/reference.ply`` (T5)."""
    lidar_src = Path(lidar_src)
    if not lidar_src.exists():
        return False
    dst = Path(model_dir) / subdir / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(lidar_src, dst)
    return True


# --------------------------------------------------------------------------- #
# orchestration                                                                 #
# --------------------------------------------------------------------------- #
def ingest_gauu(scene_dir: str | Path, model_dir: str | Path, *,
                src_point_cloud: Optional[str] = None,
                ckpt_ply: Optional[str] = None,
                sh_degree: int = DEFAULT_SH_DEGREE,
                eval: bool = True, llffhold: int = DEFAULT_LLFFHOLD,
                images_subdir: str = "images",
                sparse_subdir: str = DEFAULT_SPARSE_SUBDIR,
                downsample_factor: Optional[float] = None,
                downsample_out_subdir: Optional[str] = None,
                lidar_src: Optional[str] = None,
                expect_camera_model: str = EXPECTED_CAMERA_MODEL) -> dict:
    """Assemble an eval-able Inria model dir for a GauU scene (T1).

    Steps: (optional) downsample images; copy the ``ckpt2ply`` point cloud;
    write ``cameras.json`` + ``input.ply`` from COLMAP; write ``cfg_args``
    (``source_path`` -> ``scene_dir``, ``eval=True``); copy the LiDAR reference.
    Returns a summary dict with the resolved paths + camera model.
    """
    scene_dir = Path(scene_dir).resolve()
    model_dir = Path(model_dir).resolve()
    model_dir.mkdir(parents=True, exist_ok=True)

    if not (scene_dir / sparse_subdir / "cameras.bin").exists() and \
       not (scene_dir / sparse_subdir / "cameras.txt").exists():
        raise FileNotFoundError(f"no COLMAP model at {scene_dir / sparse_subdir}")
    if not (scene_dir / images_subdir).exists():
        raise FileNotFoundError(f"no images at {scene_dir / images_subdir}")

    # camera model check (the rasterizer needs PINHOLE/SIMPLE_PINHOLE)
    scene = sio.load_colmap_scene(scene_dir / sparse_subdir)
    models = sorted({c.model for c in scene.cameras})
    if expect_camera_model and models and all(
            m != expect_camera_model for m in models):
        raise ValueError(
            f"camera model(s) {models} != {expect_camera_model}; "
            "undistort via convert.py before ingesting")

    summary: dict = {"scene_dir": str(scene_dir), "model_dir": str(model_dir),
                     "camera_model": models, "n_cameras": len(scene.cameras)}

    if downsample_factor:
        summary["downsample"] = downsample_images(
            scene_dir, downsample_factor, images_subdir=images_subdir,
            out_subdir=downsample_out_subdir)

    ply_src = ckpt_ply or src_point_cloud
    if ply_src:
        summary["iteration"] = copy_point_cloud(ply_src, model_dir)
    else:
        summary["iteration"] = None

    entries = build_cameras_json(scene_dir, sparse_subdir=sparse_subdir,
                                 eval=eval, llffhold=llffhold)
    write_cameras_json(model_dir, entries)
    summary["n_cameras_json"] = len(entries)
    summary["n_test_cameras"] = (len(range(0, len(entries), max(1, llffhold)))
                                 if eval else 0)

    build_input_ply(scene_dir, model_dir / "input.ply", sparse_subdir=sparse_subdir)
    summary["input_ply"] = str(model_dir / "input.ply")

    ns = make_cfg_args(scene_dir, model_dir, sh_degree=sh_degree,
                       images=images_subdir, eval=eval)
    write_cfg_args(model_dir, ns)
    summary["cfg_args"] = str(model_dir / "cfg_args")

    summary["lidar"] = copy_lidar(lidar_src, model_dir) if lidar_src else False
    return summary


# --------------------------------------------------------------------------- #
# CLI                                                                           #
# --------------------------------------------------------------------------- #
def _main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Ingest a pre-trained CityGaussianV2 GauU model into an "
                    "Inria model dir (T1)")
    ap.add_argument("--scene_dir", required=True,
                    help="<DATASET_ROOT>/gauu/<scene> (images/ + sparse/0/)")
    ap.add_argument("--model_dir", required=True,
                    help="output Inria model dir (point_cloud/ + cfg_args)")
    ap.add_argument("--src_point_cloud", default=None,
                    help="ckpt2ply output dir (point_cloud/iteration_*/...)")
    ap.add_argument("--ckpt_ply", default=None,
                    help="a single point_cloud.ply (alternative to --src_point_cloud)")
    ap.add_argument("--lidar", default=None,
                    help="aligned LiDAR cloud -> <model_dir>/lidar/reference.ply")
    ap.add_argument("--downsample", type=float, default=None,
                    help=f"image downsample factor (e.g. {DEFAULT_DOWNSAMPLE_FACTOR})")
    ap.add_argument("--downsample_out_subdir", default=None,
                    help="write downsampled images here (default: in place)")
    ap.add_argument("--images_subdir", default="images")
    ap.add_argument("--sparse_subdir", default=DEFAULT_SPARSE_SUBDIR)
    ap.add_argument("--sh_degree", type=int, default=DEFAULT_SH_DEGREE)
    ap.add_argument("--no_eval", action="store_true",
                    help="disable the llffhold=8 test split (eval=False)")
    ap.add_argument("--llffhold", type=int, default=DEFAULT_LLFFHOLD)
    args = ap.parse_args(argv)

    summary = ingest_gauu(
        args.scene_dir, args.model_dir,
        src_point_cloud=args.src_point_cloud, ckpt_ply=args.ckpt_ply,
        sh_degree=args.sh_degree, eval=not args.no_eval, llffhold=args.llffhold,
        images_subdir=args.images_subdir, sparse_subdir=args.sparse_subdir,
        downsample_factor=args.downsample,
        downsample_out_subdir=args.downsample_out_subdir, lidar_src=args.lidar)
    print(json.dumps(summary, indent=2))
    print("\nnext: python prune_model.py -m "
          f'"{summary["model_dir"]}" --label_adapter composite --dry_run')
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "EXPECTED_CAMERA_MODEL",
    "DEFAULT_DOWNSAMPLE_FACTOR",
    "DEFAULT_SH_DEGREE",
    "DEFAULT_LLFFHOLD",
    "DEFAULT_SPARSE_SUBDIR",
    "list_images",
    "downsample_images",
    "build_cameras_json",
    "write_cameras_json",
    "write_point_cloud_ply",
    "build_input_ply",
    "make_cfg_args",
    "write_cfg_args",
    "read_cfg_args",
    "find_point_cloud",
    "copy_point_cloud",
    "copy_lidar",
    "ingest_gauu",
]
