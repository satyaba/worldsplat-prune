"""Tests for GauU ingestion (``worldsplat_prune.prep.ingest_gauu``, T1).

CPU-only: the module is torch-free (numpy/PIL + the COLMAP readers in
``prep.scene_io``). We synthesise a tiny *text* COLMAP scene so nothing external
is required.

    pytest tests/test_ingest_gauu.py
    python tests/test_ingest_gauu.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worldsplat_prune.prep import ingest_gauu as ig


# --------------------------------------------------------------------------- #
# a synthetic text-COLMAP scene                                                 #
# --------------------------------------------------------------------------- #
def _write_colmap(sparse: "os.PathLike", n_cams: int, *, model: str = "PINHOLE") -> None:
    sparse.mkdir(parents=True, exist_ok=True)
    params = {"PINHOLE": "50 50 32 24", "SIMPLE_PINHOLE": "50 32 24"}[model]
    with open(sparse / "cameras.txt", "w") as f:
        f.write("# Camera list\n")
        f.write(f"1 {model} 64 48 {params}\n")
    with open(sparse / "images.txt", "w") as f:
        f.write("# Image list\n")
        for i in range(n_cams):
            f.write(f"{i + 1} 1 0 0 0 0 0 0 1 img_{i:03d}.jpg\n")
            f.write("\n")
    with open(sparse / "points3D.txt", "w") as f:
        f.write("# 3D points\n")
        for i in range(5):
            f.write(f"{i + 1} {i}.0 {i}.5 0.0 255 0 0 0.5\n")


def _make_scene(root, n_cams=4, *, model="PINHOLE", size=(64, 48)):
    scene = root / "scene"
    _write_colmap(scene / "sparse" / "0", n_cams, model=model)
    (scene / "images").mkdir(parents=True, exist_ok=True)
    for i in range(n_cams):
        Image.new("RGB", size, (i * 10 % 255, 20, 30)).save(
            scene / "images" / f"img_{i:03d}.jpg")
    return scene


def _make_point_cloud(root, iterations=(7000, 30000)):
    pc = root / "ckpt" / "point_cloud"
    for it in iterations:
        d = pc / f"iteration_{it}"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "point_cloud.ply", "wb") as f:
            f.write(b"ply\nend_header\n")     # minimal magic the copier validates
    return pc


# --------------------------------------------------------------------------- #
# cameras.json                                                                  #
# --------------------------------------------------------------------------- #
def test_build_cameras_json_split_and_fields(tmp_path):
    scene = _make_scene(tmp_path, n_cams=4)
    entries = ig.build_cameras_json(scene, eval=True, llffhold=8)
    assert len(entries) == 4
    assert [e["id"] for e in entries] == [0, 1, 2, 3]
    for e in entries:
        assert set(e) == {"id", "img_name", "width", "height", "position",
                          "rotation", "fy", "fx"}
        assert e["width"] == 64 and e["height"] == 48
        assert abs(e["fx"] - 50.0) < 1e-6 and abs(e["fy"] - 50.0) < 1e-6
        rot = np.array(e["rotation"])
        assert rot.shape == (3, 3)
        # rotation must be orthonormal (a real rotation matrix)
        assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-6)
    # llffhold=8 -> sorted index 0 is test and comes first
    assert entries[0]["img_name"] == "img_000"
    # no eval -> all train, ids still sequential
    train_only = ig.build_cameras_json(scene, eval=False)
    assert len(train_only) == 4


def test_write_and_read_cameras_json(tmp_path):
    scene = _make_scene(tmp_path, n_cams=2)
    entries = ig.build_cameras_json(scene)
    model_dir = tmp_path / "model"
    path = ig.write_cameras_json(model_dir, entries)
    assert path.exists()
    assert json.loads(path.read_text()) == entries


def test_camera_model_mismatch_raises(tmp_path):
    scene = _make_scene(tmp_path, n_cams=2, model="SIMPLE_PINHOLE")
    model_dir = tmp_path / "model"
    # ckpt ply so ingest reaches the model check (load itself succeeds)
    pc = _make_point_cloud(tmp_path)
    try:
        ig.ingest_gauu(scene, model_dir, src_point_cloud=pc)
    except ValueError as e:
        assert "PINHOLE" in str(e)
    else:  # pragma: no cover
        raise AssertionError("expected a PINHOLE camera-model error")


# --------------------------------------------------------------------------- #
# ckpt / downsample / input.ply                                                 #
# --------------------------------------------------------------------------- #
def test_find_and_copy_point_cloud_picks_max_iteration(tmp_path):
    pc = _make_point_cloud(tmp_path, iterations=(7000, 30000))
    ply, it = ig.find_point_cloud(pc)
    assert it == 30000 and ply.name == "point_cloud.ply"
    got = ig.copy_point_cloud(pc, tmp_path / "model")
    assert got == 30000
    assert (tmp_path / "model" / "point_cloud" / "iteration_30000"
            / "point_cloud.ply").exists()


def test_copy_point_cloud_rejects_non_ply(tmp_path):
    bad = tmp_path / "point_cloud.ply"
    bad.write_bytes(b"not a ply")
    try:
        ig.copy_point_cloud(bad, tmp_path / "model")
    except ValueError as e:
        assert "PLY" in str(e)
    else:  # pragma: no cover
        raise AssertionError("expected a not-a-PLY error")


def test_downsample_images_in_place_and_sibling(tmp_path):
    scene = _make_scene(tmp_path, n_cams=1, size=(100, 80))
    sib = ig.downsample_images(scene, 2.0, out_subdir="images_down")
    assert sib["n_written"] == 1
    assert Image.open(scene / "images_down" / "img_000.jpg").size == (50, 40)
    # originals untouched in the sibling mode
    assert Image.open(scene / "images" / "img_000.jpg").size == (100, 80)
    # in-place overwrites the original
    ig.downsample_images(scene, 2.0)
    assert Image.open(scene / "images" / "img_000.jpg").size == (50, 40)
    # factor 1.0 -> target == current size -> skipped
    rep = ig.downsample_images(scene, 1.0)
    assert rep["n_skipped"] == 1 and rep["n_written"] == 0


def test_build_input_ply_header_and_count(tmp_path):
    scene = _make_scene(tmp_path, n_cams=2)
    out = tmp_path / "input.ply"
    ig.build_input_ply(scene, out)
    head = out.read_bytes()[:400]
    assert head.startswith(b"ply\n")
    assert b"element vertex 5" in head
    assert b"end_header" in head


# --------------------------------------------------------------------------- #
# cfg_args                                                                      #
# --------------------------------------------------------------------------- #
def test_cfg_args_roundtrip(tmp_path):
    ns = ig.make_cfg_args("/ds/gauu/upper_campus", "/out/model", sh_degree=3,
                          eval=True)
    path = ig.write_cfg_args(tmp_path / "model", ns)
    assert path.exists()
    back = ig.read_cfg_args(tmp_path / "model")
    assert back.source_path == "/ds/gauu/upper_campus"
    assert back.sh_degree == 3 and back.eval is True and back.images == "images"
    assert back.train_test_exp is False and back.data_device == "cuda"


# --------------------------------------------------------------------------- #
# end-to-end                                                                    #
# --------------------------------------------------------------------------- #
def test_ingest_gauu_end_to_end(tmp_path):
    scene = _make_scene(tmp_path, n_cams=4)
    pc = _make_point_cloud(tmp_path)
    lidar = scene / "lidar" / "reference.ply"
    lidar.parent.mkdir(parents=True, exist_ok=True)
    lidar.write_bytes(b"ply\nend_header\n")
    model_dir = tmp_path / "out" / "gauu_upper_campus"

    summary = ig.ingest_gauu(scene, model_dir, src_point_cloud=pc,
                             lidar_src=lidar)
    assert summary["iteration"] == 30000
    assert summary["n_cameras"] == 4 and summary["n_cameras_json"] == 4
    assert summary["camera_model"] == ["PINHOLE"] and summary["lidar"] is True
    assert (model_dir / "cameras.json").exists()
    assert (model_dir / "input.ply").exists()
    assert (model_dir / "cfg_args").exists()
    assert (model_dir / "point_cloud" / "iteration_30000" / "point_cloud.ply").exists()
    assert (model_dir / "lidar" / "reference.ply").exists()
    # cfg_args points back at the scene (Scene reads COLMAP from there)
    ns = ig.read_cfg_args(model_dir)
    assert os.path.normpath(ns.source_path) == os.path.normpath(str(scene))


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
