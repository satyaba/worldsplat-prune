"""Tests for the class-only composite labels.

Covers the pure encoding (:mod:`worldsplat_prune.datasets.composite`) and the
``CompositeLabelAdapter`` (int32 ``.npy`` above the 16-bit range, and integer
images). No GPU / torch required.

    pytest tests/test_composite.py
    python tests/test_composite.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worldsplat_prune.datasets import get_adapter
from worldsplat_prune.datasets import composite as comp


# --------------------------------------------------------------------------- #
# pure encoding                                                                 #
# --------------------------------------------------------------------------- #
def test_encode_class_only_and_instance_ids():
    cls = np.array([[0, 1, 2], [3, 1, 0]], dtype=np.int32)
    inst = np.array([[0, 1, 1], [1, 1, 0]], dtype=np.int32)   # 0 only where class is 0
    ids = comp.encode(cls, inst)
    assert ids.dtype == np.int32
    assert ids[0, 0] == 0 and ids[1, 2] == 0
    assert ids[0, 1] == 1 * comp.COMPOSITE_STRIDE + 1
    assert ids[0, 2] == 2 * comp.COMPOSITE_STRIDE + 1


def test_encode_rejects_instance_overflow():
    try:
        comp.encode([1], [comp.COMPOSITE_STRIDE])
    except ValueError:
        return
    raise AssertionError("expected ValueError for instance id >= stride")


# --------------------------------------------------------------------------- #
# adapter                                                                       #
# --------------------------------------------------------------------------- #
def test_composite_adapter_npy_above_uint16():
    with tempfile.TemporaryDirectory() as d:
        ds = Path(d)
        dir_ = ds / "semantic_composite"
        dir_.mkdir(parents=True)
        # class 7 -> id > 65535, only representable as int32 .npy
        ids = np.zeros((4, 4), dtype=np.int32)
        ids[:, :2] = 7 * comp.COMPOSITE_STRIDE + 1
        ids[:, 2:] = 1 * comp.COMPOSITE_STRIDE + 1
        comp.write_composite_map(dir_ / "rgb_0.npy", ids)

        ad = get_adapter("composite", ds)
        out = ad.load("rgb_0.png")          # resolved by stem
        assert out is not None
        assert np.array_equal(out, ids)
        assert ad.meta()["num_frames"] == 1
        assert ad.meta()["stride"] == comp.COMPOSITE_STRIDE


def test_composite_adapter_png_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        ds = Path(d)
        dir_ = ds / "semantic_composite"
        ids = np.zeros((3, 3), dtype=np.int32)
        ids[:2, :] = 1 * comp.COMPOSITE_STRIDE + 1     # fits uint16
        comp.write_composite_map(dir_ / "a.png", ids)
        assert (dir_ / "a.png").exists()
        kept = get_adapter("composite", ds).load("a.png")
        assert np.array_equal(kept, ids)


def test_composite_adapter_missing_dir_raises():
    with tempfile.TemporaryDirectory() as d:
        try:
            get_adapter("composite", Path(d))
        except FileNotFoundError:
            return
        raise AssertionError("expected FileNotFoundError without composite labels")


if __name__ == "__main__":
    import traceback

    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception:
                failures += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    sys.exit(1 if failures else 0)
