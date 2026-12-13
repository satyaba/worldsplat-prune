"""CPU-only tests for the training-free recovery planner."""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worldsplat_prune import recovery as R


class _Cam:
    def __init__(self, name, w=4, h=4, center=(0.0, 0.0, 0.0)):
        self.image_name = name
        self.image_width = w
        self.image_height = h
        self.full_proj_transform = torch.eye(4)
        self.camera_center = torch.tensor(center, dtype=torch.float32)


def test_alpha_deficit_stats():
    o = torch.tensor([[1.0, 0.5], [0.0, 0.2]])
    c = torch.tensor([[0.5, 0.5], [0.0, 0.1]])
    d, st = R.alpha_deficit(o, c, tau=0.1)
    assert torch.allclose(d, torch.tensor([[0.5, 0.0], [0.0, 0.1]]))
    assert abs(st["mass"] - 0.6) < 1e-6
    assert abs(st["hole_rate"] - 0.25) < 1e-6


def test_select_recovery_views_fps_deterministic():
    cams = [_Cam("a", center=(0, 0, 0)), _Cam("b", center=(1, 0, 0)),
            _Cam("c", center=(10, 0, 0)), _Cam("d", center=(11, 0, 0))]
    a = R.select_recovery_views(cams, 2, strategy="fps")
    b = R.select_recovery_views(cams, 2, strategy="fps")
    assert a == b
    assert len(a) == 2 and len(set(a)) == 2


def test_score_donors_prefers_hole_pixel():
    cam = _Cam("a", 4, 4)
    d = torch.zeros(4, 4)
    d[2, 2] = 1.0                          # donor 0 lands here; donor 1 at (2,3)
    xyz = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    scaling = torch.ones(2, 3)
    alpha = torch.ones(2)
    gain = R.score_donors(xyz=xyz, scaling=scaling, alpha=alpha,
                          deleted_idx=torch.tensor([0, 1]),
                          views=[cam], deficits=[d], hole_tau=0.05)
    assert gain[0].item() > gain[1].item()
    assert abs(gain[1].item()) < 1e-6


def test_choose_readd_caps_per_class():
    gain = torch.tensor([10.0, 5.0, 7.0, 1.0])
    cls = torch.tensor([2, 2, 3, 3])
    mask = R.choose_readd(gain, cls, target_per_class={2: 100, 3: 100},
                          growth=0.01)
    assert mask.tolist() == [True, False, True, False]


def test_choose_swap_matches_counts_and_skips_band():
    gain = torch.tensor([10.0, 5.0])
    cls = torch.tensor([2, 2])
    surv_score = torch.tensor([1.0, 2.0, 3.0, 4.0])
    surv_cls = torch.tensor([2, 2, 2, 2])
    band = torch.tensor([False, False, True, False])
    add, rem = R.choose_swap(gain, cls, surv_score, surv_cls, band,
                             target_per_class={2: 100}, growth=0.01)
    assert add.tolist() == [True, False]
    assert rem.tolist() == [True, False, False, False]


def test_redistribute_mass_increases_alpha_and_scale():
    xyz = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    alpha = torch.tensor([0.5, 0.5])
    scaling = torch.ones(2, 3)
    cls = torch.tensor([1, 1])
    keep = torch.tensor([True, False])
    a_new, s_new = R.redistribute_mass(xyz=xyz, alpha=alpha, scaling=scaling,
                                       cls=cls, keep=keep, voxel=1.0)
    assert a_new[0].item() > 0.5
    assert s_new[0].prod().item() > 1.0
    assert torch.allclose(a_new[1], alpha[1])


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
