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
    write_segformer_config,
)
from worldsplat_prune.datasets.composite import (
    COMPOSITE_STRIDE,
    CompositeLabelAdapter,
    decode,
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
    cls, inst = decode(comp)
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
    cls, inst = adapter.load_class_instance("img_000")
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
                               data_root="/data/uavid", max_iters=1234)
    text = p.read_text()
    assert "num_classes = 8" in text
    assert "segformer_mit-b5" in text
    assert "PhotoMetricDistortion" in text
    assert "max_iters=1234" in text


def test_write_segformer_config_rejects_mismatch(tmp_path):
    try:
        write_segformer_config(tmp_path / "c.py", num_classes=7)
    except ValueError as e:
        assert "num_classes" in str(e)
    else:  # pragma: no cover
        raise AssertionError("expected a num_classes mismatch error")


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
        cls, inst = decode(ids)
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
