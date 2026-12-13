"""Tests for the UAVid SegFormer class-only front-end (T2) and the [D31]
pseudo-label filter.

CPU-only: the writer and the filter are pure (numpy/PIL + prep.scene_io); the
mmseg/torch inference is not exercised here.

    pytest tests/test_frontend_segformer.py
    python tests/test_frontend_segformer.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worldsplat_prune.frontend import segformer as sf
from worldsplat_prune.prep.train_uavid_segformer import (
    filter_pseudo_labels,
    prepare_uavid_labels,
    write_segformer_config,
)
from worldsplat_prune.datasets.composite import (
    COMPOSITE_STRIDE,
    CompositeLabelAdapter,
    write_composite_map,
)


# --------------------------------------------------------------------------- #
# class table + class-only composite encoding                                   #
# --------------------------------------------------------------------------- #
def test_uavid_classes_and_ids():
    assert len(sf.UAVID_CLASSES) == 8 and sf.NUM_CLASSES == 8
    assert sf.UAVID_CLASS_IDS["building"] == 1
    assert sf.UAVID_CLASS_IDS["clutter"] == 8
    assert sorted(sf.UAVID_CLASS_IDS.values()) == list(range(1, 9))


def test_to_composite_roundtrips_class_only():
    class_map = np.array([[0, 1, 2, 8], [3, 5, 7, 0]], dtype=np.int32)
    comp = sf.to_composite(class_map)
    assert comp.dtype == np.int32
    cls = np.where(comp > 0, comp // COMPOSITE_STRIDE, 0)
    inst = np.where(comp > 0, comp % COMPOSITE_STRIDE, 0)
    assert cls.tolist() == class_map.tolist()
    # class-only: instance == 1 wherever labelled, 0 in void
    assert inst[class_map > 0].tolist() == [1] * int((class_map > 0).sum())
    assert inst[class_map == 0].tolist() == [0] * int((class_map == 0).sum())
    assert int(comp.max()) == 8 * COMPOSITE_STRIDE + 1


def test_to_composite_stride_matches_adapter():
    assert sf.CLASS_ONLY_STRIDE == COMPOSITE_STRIDE


# --------------------------------------------------------------------------- #
# writer                                                                        #
# --------------------------------------------------------------------------- #
def _fake_infer(rgb: np.ndarray) -> np.ndarray:
    h, w, _ = rgb.shape
    m = (np.arange(w)[None, :] % 8) + 1          # classes 1..8 across columns
    m = np.repeat(m, h, axis=0).astype(np.int32)
    m[:, :2] = 0                                  # a void band
    return m


def test_write_class_maps_and_adapter_reads_them(tmp_path):
    ds = tmp_path / "gauu_scene"
    (ds / "images").mkdir(parents=True)
    for i in range(3):
        Image.fromarray(np.full((6, 8, 3), i * 20, dtype=np.uint8)).save(
            ds / "images" / f"img_{i:03d}.jpg")

    summary = sf.write_class_maps(ds, _fake_infer)
    assert summary["n_images"] == 3 and summary["n_written"] == 3
    assert (ds / "semantic_composite" / "img_000.npy").exists()

    # the existing composite adapter consumes them unchanged (no new adapter)
    adapter = CompositeLabelAdapter(ds)
    ids = adapter.load("img_000")
    cls = np.where(ids > 0, ids // COMPOSITE_STRIDE, 0)
    inst = np.where(ids > 0, ids % COMPOSITE_STRIDE, 0)
    assert int(ids.max()) == 8 * COMPOSITE_STRIDE + 1
    assert set(np.unique(cls).tolist()) <= set(range(0, 9))
    assert inst[cls > 0].tolist() == [1] * int((cls > 0).sum())

    # skip existing unless overwrite
    rep = sf.write_class_maps(ds, _fake_infer)
    assert rep["n_skipped"] == 3 and rep["n_written"] == 0


# --------------------------------------------------------------------------- #
# mmseg config writer                                                           #
# --------------------------------------------------------------------------- #
def test_write_segformer_config(tmp_path):
    p = write_segformer_config(tmp_path / "uavid_segformer.py",
                               data_root="/data/uavid", max_iters=1234,
                               val_interval=100)
    text = p.read_text()
    assert "num_classes = 8" in text
    # b5 is a full config, not a (non-existent) ``_base_/models`` file
    assert "segformer_mit-b5_8xb2-160k_ade20k-512x512.py" in text
    assert "_base_/models/segformer_mit-b5.py" not in text
    assert "type='BaseSegDataset'" in text
    assert "reduce_zero_label=True" in text
    assert "metainfo = dict(classes=" in text
    assert "img_suffix = '.png'" in text
    assert "scale=(2048, 1024)" in text
    assert "ratio_range=(0.5, 2.0)" in text
    assert "end=1234" in text
    assert "interval=100" in text
    assert "PhotoMetricDistortion" in text
    assert "max_iters=1234" in text


def test_write_segformer_config_rejects_mismatch(tmp_path):
    try:
        write_segformer_config(tmp_path / "c.py", num_classes=7)
    except ValueError as e:
        assert "num_classes" in str(e)
    else:  # pragma: no cover
        raise AssertionError("expected a num_classes mismatch error")


def test_write_segformer_config_rejects_palette_mismatch(tmp_path):
    try:
        write_segformer_config(tmp_path / "c.py", palette=[[0, 0, 0]])
    except ValueError as e:
        assert "palette" in str(e)
    else:  # pragma: no cover
        raise AssertionError("expected a palette mismatch error")


# --------------------------------------------------------------------------- #
# UAVid label preparation (layout normalisation + RGB -> repo ids)              #
# --------------------------------------------------------------------------- #
def test_prepare_uavid_labels(tmp_path):
    colours = {"a": (128, 0, 0), "b": (0, 0, 0)}  # building -> 1, clutter -> 8
    # Official zips appear both as Train/Val and as uavid_train/uavid_val.
    layouts = [
        (("Train", "Val"), ("Images", "Labels")),
        (("uavid_train", "uavid_val"), ("images", "labels")),
    ]
    for n, (splits, dirs) in enumerate(layouts):
        src = tmp_path / f"uavid{n}"
        for split, seq in zip(splits, ("seq1", "seq2")):
            img_dir = src / split / seq / dirs[0]
            lbl_dir = src / split / seq / dirs[1]
            img_dir.mkdir(parents=True)
            lbl_dir.mkdir(parents=True)
            for stem, colour in colours.items():
                Image.fromarray(np.full((4, 5, 3), 10, dtype=np.uint8)).save(
                    img_dir / f"{stem}.png")
                label = np.broadcast_to(
                    np.array(colour, dtype=np.uint8), (4, 5, 3)).copy()
                Image.fromarray(label).save(lbl_dir / f"{stem}.png")

        summary = prepare_uavid_labels(src)
        assert summary["splits"]["train"]["images"] == 2
        assert summary["splits"]["val"]["images"] == 2
        assert [p.name for p in sorted((src / "images" / "train").glob("*.png"))] == [
            "train_seq1_a.png", "train_seq1_b.png"]
        assert [p.name for p in sorted((src / "images" / "val").glob("*.png"))] == [
            "val_seq2_a.png", "val_seq2_b.png"]
        assert [p.name for p in sorted((src / "annotations" / "train").glob("*.png"))] == [
            "train_seq1_a.png", "train_seq1_b.png"]

        a = np.asarray(Image.open(src / "annotations" / "train" / "train_seq1_a.png"))
        b = np.asarray(Image.open(src / "annotations" / "train" / "train_seq1_b.png"))
        assert a.dtype == np.uint8 and a.shape == (4, 5)
        assert set(np.unique(a).tolist()) == {1}
        assert set(np.unique(b).tolist()) == {8}

        # idempotent: nothing is rewritten on a second pass
        again = prepare_uavid_labels(src)
        assert again["splits"]["train"]["images"] == 0
        assert again["splits"]["train"]["skipped"] == 2
        assert again["splits"]["val"]["skipped"] == 2


def test_prepare_uavid_labels_downscales(tmp_path):
    src = tmp_path / "uavid"
    img_dir = src / "Train" / "seq1" / "Images"
    lbl_dir = src / "Train" / "seq1" / "Labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    Image.fromarray(np.full((30, 40, 3), 10, dtype=np.uint8)).save(img_dir / "a.png")
    label = np.broadcast_to(np.array((128, 0, 0), np.uint8), (30, 40, 3)).copy()
    Image.fromarray(label).save(lbl_dir / "a.png")

    summary = prepare_uavid_labels(src, splits=("train",), resize_long_side=20)
    assert summary["resize_long_side"] == 20
    img = np.asarray(Image.open(src / "images" / "train" / "train_seq1_a.png"))
    lbl = np.asarray(Image.open(src / "annotations" / "train" / "train_seq1_a.png"))
    assert img.shape[:2] == (15, 20)          # 40x30 -> 20x15, aspect kept
    assert lbl.shape == (15, 20)              # image and label stay aligned
    assert set(np.unique(lbl).tolist()) == {1}  # nearest-neighbour keeps class ids


# --------------------------------------------------------------------------- #
# inference offset: mmseg 0..N-1 -> front-end 1..N                              #
# --------------------------------------------------------------------------- #
def test_segmenter_predict_offsets_to_repo_ids():
    import types

    class _Result:
        class pred_sem_seg:
            data = np.array([[0, 1, 7]], dtype=np.int64)

    fake = types.ModuleType("mmseg.apis")
    fake.inference_model = lambda model, rgb: _Result()
    old_mmseg = sys.modules.get("mmseg")
    old_apis = sys.modules.get("mmseg.apis")
    sys.modules["mmseg"] = types.ModuleType("mmseg")
    sys.modules["mmseg"].apis = fake
    sys.modules["mmseg.apis"] = fake
    try:
        seg = sf.SegFormerSegmenter("cfg", "ckpt")
        seg._model = object()  # skip init_model
        out = seg.predict(np.zeros((1, 3, 3), dtype=np.uint8))
    finally:
        if old_mmseg is None:
            sys.modules.pop("mmseg", None)
        else:
            sys.modules["mmseg"] = old_mmseg
        if old_apis is None:
            sys.modules.pop("mmseg.apis", None)
        else:
            sys.modules["mmseg.apis"] = old_apis
    assert out.tolist() == [1, 2, 8]


# --------------------------------------------------------------------------- #
# pseudo-label filter ([D31]) — lift -> majority -> reproject                   #
# --------------------------------------------------------------------------- #
def _write_text_colmap(sparse):
    sparse.mkdir(parents=True, exist_ok=True)
    (sparse / "cameras.txt").write_text(
        "# cams\n1 PINHOLE 64 48 50 50 32 24\n")
    lines = ["# images"]
    for i in range(3):
        lines.append(f"{i + 1} 1 0 0 0 0 0 0 1 img_{i:03d}.jpg")
        lines.append("")
    (sparse / "images.txt").write_text("\n".join(lines) + "\n")
    # points in front of the camera (z = 10) so they project to valid pixels
    pts = ["# points"]
    for i in range(6):
        pts.append(f"{i + 1} {0.1 * i} {0.1 * i} 10.0 255 0 0 0.5")
    (sparse / "points3D.txt").write_text("\n".join(pts) + "\n")


def test_filter_pseudo_labels_writes_consistent_composites(tmp_path):
    scene = tmp_path / "scene"
    _write_text_colmap(scene / "sparse" / "0")
    labels = scene / "semantic_composite"
    labels.mkdir(parents=True, exist_ok=True)
    # a constant class-3 map on every view -> consensus class 3
    for i in range(3):
        m = np.full((48, 64), 3 * COMPOSITE_STRIDE + 1, dtype=np.int32)
        write_composite_map(labels / f"img_{i:03d}.npy", m)

    out = tmp_path / "pseudo"
    summary = filter_pseudo_labels(scene, labels, out, min_votes=1, radius=1)
    assert summary["n_views_written"] == 3
    assert summary["n_labeled_points"] > 0
    for i in range(3):
        ids = np.load(out / f"img_{i:03d}.npy")
        cls = np.where(ids > 0, ids // COMPOSITE_STRIDE, 0)
        inst = np.where(ids > 0, ids % COMPOSITE_STRIDE, 0)
        assert set(np.unique(cls).tolist()) <= {0, 3}
        assert inst[cls > 0].tolist() == [1] * int((cls > 0).sum())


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
