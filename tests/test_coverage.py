"""CPU-only tests for the coverage/redundancy helpers."""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worldsplat_prune import coverage as C


def test_footprint_area_vs_volume():
    # flat disk and isotropic blob have the same visible area
    scaling = torch.tensor([[1.0, 1.0, 0.01], [1.0, 1.0, 1.0]])
    area = C.footprint(scaling, "area")
    vol = C.footprint(scaling, "volume")
    assert torch.allclose(area, torch.tensor([1.0, 1.0]))
    assert abs(vol[0].item() - 0.01) < 1e-6
    assert abs(vol[1].item() - 1.0) < 1e-6


def test_voxel_counts_same_cell_and_class():
    xyz = torch.tensor([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [10.0, 10.0, 10.0]])
    counts = C.voxel_counts(xyz, 1.0)
    assert counts.tolist() == [2.0, 2.0, 1.0]

    cls = torch.tensor([0, 1, 0])
    counts_c = C.voxel_counts(xyz, 1.0, cls=cls)
    assert counts_c.tolist() == [1.0, 1.0, 1.0]


def test_redundancy_isolated_vs_dense():
    xyz = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0],
                        [10.0, 0.0, 0.0]])
    scaling = torch.ones(3, 3)
    pen, voxel = C.redundancy(xyz, scaling, voxel=1.0, kappa=0.5)
    assert voxel == 1.0
    assert pen[0].item() < pen[2].item()
    assert abs(pen[0].item() - 2.0 / 3.0) < 1e-6
    assert abs(pen[2].item() - 1.0) < 1e-6


def test_stratified_delete_spreads_quota():
    # class 1: two cells; class 2: one cell
    contested = torch.ones(10, dtype=torch.bool)
    score = torch.tensor([1., 2., 3., 4., 5., 6., 7., 8., 1., 2.])
    cls = torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 2, 2])
    cell = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 0, 0])
    delete = C.stratified_delete(contested, score, cls, {1: 4, 2: 1},
                                 cell=cell)
    # class 1 -> 2 lowest in each cell; class 2 -> the lowest
    assert delete.tolist() == [True, True, False, False,
                               True, True, False, False,
                               True, False]


def test_stratified_delete_empty_is_noop():
    delete = C.stratified_delete(torch.zeros(3, dtype=torch.bool),
                                 torch.ones(3), torch.zeros(3, dtype=torch.long),
                                 {0: 2}, cell=torch.zeros(3, dtype=torch.long))
    assert not delete.any()


def test_projected_area_depth_scaling():
    scaling = torch.tensor([[1.0, 2.0, 0.1], [1.0, 2.0, 0.1]])
    a = C.projected_area(scaling, torch.tensor([1.0, 2.0]), focal=1.0)
    assert abs(a[0].item() - 2.0) < 1e-6
    assert abs(a[1].item() - 0.5) < 1e-6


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
