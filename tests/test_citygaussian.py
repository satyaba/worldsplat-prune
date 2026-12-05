"""Tests for the CityGaussian -> WorldSplat-Prune bridge (route B, SciArt).

CPU-only: cameras.json <-> COLMAP text round trip and the raw-image check are
pure (numpy/PIL); the GPU render-and-compare path is not exercised here.

    pytest tests/test_citygaussian.py
    python tests/test_citygaussian.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worldsplat_prune.prep import citygaussian as cg
from worldsplat_prune.prep import scene_io as sio


def _entry(img_name, R_wc, t_wc, *, w=64, h=48, fx=50.0, fy=50.0, uid=0):
    """Build a cameras.json entry the way ``camera_to_JSON`` writes it."""
    rot = R_wc.T                      # camera-to-world rotation
    pos = -R_wc.T @ t_wc              # camera centre
    return {"id": uid, "img_name": img_name, "width": w, "height": h,
            "position": pos.tolist(), "rotation": rot.tolist(),
            "fx": fx, "fy": fy}


def _rot_y(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def test_pose_from_json_inverts_camera_to_json():
    R_wc = _rot_y(0.7)
    t_wc = np.array([0.1, -0.2, 0.3])
    entry = _entry("a.png", R_wc, t_wc)
    R, T = cg.pose_from_json(entry)
    assert np.allclose(R, R_wc)          # graphdeco camera.R == rotation
    assert np.allclose(T, t_wc)
    assert np.allclose(-R.T @ T, np.asarray(entry["position"]))


def test_cameras_json_round_trips_through_colmap(tmp_path):
    R_wc = _rot_y(-0.4)
    t_wc = np.array([0.05, 0.1, -0.9])
    entry = _entry("seq/0001.png", R_wc, t_wc, w=80, h=60, fx=70.0, fy=68.0)

    sparse = tmp_path / "sparse" / "0"
    summary = cg.cameras_json_to_sparse([entry], sparse)
    assert summary["n_images"] == 1 and summary["n_cameras"] == 1
    (sparse / "points3D.txt").write_text("1 0 0 0 255 255 255 0.0\n")

    scene = sio.load_colmap_scene(sparse)
    cam = scene.by_stem["0001"]
    assert np.allclose(cam.R_wc, R_wc)
    assert np.allclose(cam.t_wc, t_wc)
    assert np.allclose(-cam.R_wc.T @ cam.t_wc,
                       np.asarray(entry["position"]))   # centre recovered
    assert (cam.width, cam.height) == (80, 60)
    assert cam.fx == 70.0 and cam.fy == 68.0
    assert cam.cx == 40.0 and cam.cy == 30.0
    assert cam.name == "seq/0001.png"


def test_cameras_json_to_sparse_dedupes_intrinsics(tmp_path):
    entries = [_entry(f"img{i}.png", _rot_y(0.1 * i), np.array([0.0, 0.0, 5.0]))
               for i in range(3)]
    summary = cg.cameras_json_to_sparse(entries, tmp_path / "sparse" / "0")
    assert summary["n_images"] == 3 and summary["n_cameras"] == 1  # same fx/fy/wh


def test_check_raw_images_flags_missing_and_aspect(tmp_path):
    images = tmp_path / "images"
    (images / "sub").mkdir(parents=True)
    Image.fromarray(np.zeros((48, 64, 3), np.uint8)).save(images / "a.png")
    Image.fromarray(np.zeros((48, 32, 3), np.uint8)).save(images / "sub" / "c.png")

    cameras = [
        _entry("a.png", _rot_y(0.0), np.array([0, 0, 5.0])),          # ok
        _entry("missing.png", _rot_y(0.0), np.array([0, 0, 5.0])),    # missing
        _entry("sub/c.png", _rot_y(0.0), np.array([0, 0, 5.0])),      # aspect bad
    ]
    summary = cg.check_raw_images(images, cameras)
    assert summary["n_missing"] == 1
    assert summary["n_aspect_bad"] == 1
    by_name = {r["name"]: r for r in summary["rows"]}
    assert by_name["a.png"]["aspect_ok"] is True
    assert by_name["sub/c.png"]["aspect_ok"] is False


def test_write_cfg_args_is_evaluable(tmp_path):
    from argparse import Namespace
    path = cg.write_cfg_args(tmp_path, source_path="/data/sciart", sh_degree=3)
    ns = eval(path.read_text())          # same eval() get_combined_args does
    assert isinstance(ns, Namespace)
    assert ns.source_path == "/data/sciart"
    assert ns.sh_degree == 3 and ns.images == "images"


if __name__ == "__main__":
    import inspect
    import tempfile
    import traceback
    import pathlib

    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                with tempfile.TemporaryDirectory() as d:
                    if len(inspect.signature(fn).parameters):
                        fn(pathlib.Path(d))
                    else:
                        fn()
                print(f"PASS {name}")
            except Exception:
                failures += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    sys.exit(1 if failures else 0)
