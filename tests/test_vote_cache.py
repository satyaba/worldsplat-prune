from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from worldsplat_prune import vote_cache as vc


def _arrays(n=8):
    return {
        "seg": np.arange(n, dtype=np.int64),
        "purity": np.linspace(0, 1, n, dtype=np.float32),
        "boundary_dist": np.linspace(0, 1, n, dtype=np.float32),
        "n_views": np.arange(n, dtype=np.int64),
        "front_frac": np.linspace(1, 0, n, dtype=np.float32),
    }


def test_file_identity_reuses_sidecar(tmp_path: Path):
    p = tmp_path / "point_cloud.ply"
    p.write_bytes(b"ply-data" * 1000)
    first = vc.file_identity(p, hash_contents=True, cache_hash=True)
    sidecar = Path(str(p) + ".sha256.json")
    assert sidecar.exists()
    second = vc.file_identity(p, hash_contents=True, cache_hash=True)
    assert first["sha256"] == second["sha256"]
    assert first["sha256"] == vc.sha256_file(p)
    json.loads(sidecar.read_text())


def test_dir_identity_is_mtime_independent(tmp_path: Path):
    d = tmp_path / "labels"
    d.mkdir()
    (d / "a.npy").write_bytes(b"a" * 10)
    (d / "b.npy").write_bytes(b"b" * 20)
    first = vc.dir_identity(d, suffixes={".npy"})
    time.sleep(0.01)
    os.utime(d / "a.npy", None)
    second = vc.dir_identity(d, suffixes={".npy"})
    assert first["digest"] == second["digest"]
    assert first["n"] == 2


def test_fingerprint_changes_with_vote_params():
    base = dict(
        model={"sha256": "m", "size": 1},
        dataset={"digest": "d"},
        cameras={"n": 3, "names_digest": "c"},
        vote={"edge_tol": 0.05, "min_views": 3},
        git_sha="abc",
    )
    a = vc.build_fingerprint(**base)
    b = vc.build_fingerprint(**base)
    assert a["key"] == b["key"]
    changed = dict(base)
    changed["vote"] = {"edge_tol": 0.0, "min_views": 3}
    c = vc.build_fingerprint(**changed)
    assert c["key"] != a["key"]


def test_save_load_arrays_roundtrip(tmp_path: Path):
    cache = tmp_path / "cache"
    arrays = _arrays()
    fp = {"schema": vc.CACHE_SCHEMA, "key": "k"}
    vc.save_arrays(cache, arrays, {"mean_purity": 0.5}, fp)
    assert vc.is_valid(cache, fp)
    assert not vc.is_valid(cache, {"schema": vc.CACHE_SCHEMA, "key": "other"})
    loaded = vc.load_arrays(cache)
    assert set(loaded) == set(arrays)
    for name in arrays:
        np.testing.assert_array_equal(loaded[name], arrays[name])
    assert vc.load_meta(cache) == {"mean_purity": 0.5}


def test_arrays_to_bundle_needs_torch(tmp_path: Path):
    pytest.importorskip("torch")
    from worldsplat_prune.vote import VoteBundle

    arrays = _arrays()
    bundle = vc.arrays_to_bundle(arrays, {"visibility": "render"},
                                 device="cpu")
    assert isinstance(bundle, VoteBundle)
    assert bundle.n_gaussians == 8
    assert bundle.meta["visibility"] == "render"
    assert bundle.front_frac is not None
    np.testing.assert_array_equal(bundle.seg.cpu().numpy(), arrays["seg"])
