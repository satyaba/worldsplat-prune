from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from scripts import sciart_job as sj


def _cfg(tmp_path: Path, **kw) -> sj.Config:
    return sj.Config(drive_home=tmp_path / "drive", run_root=tmp_path / "run",
                     **kw)


def _unit(units, uid):
    return next(u for u in units if u.uid == uid)


def _write_selection_artifacts(unit, *, ply=True):
    base = unit.out_local
    base.mkdir(parents=True, exist_ok=True)
    (base / "prune_report.json").write_text("{}")
    (base / "keep_indices.npy").write_bytes(b"idx")
    (base / "keep_mask.npy").write_bytes(b"mask")
    (base / "cfg_args").write_text("Namespace()\n")
    (base / "vote_bundle.npz").write_bytes(b"npz")
    if ply:
        p = base / "point_cloud" / "iteration_30000" / "point_cloud.ply"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 2048)


def test_phase_selection_is_small_and_dependency_closed(tmp_path: Path):
    cfg = _cfg(tmp_path, phase="smoke")
    units = sj.build_units(cfg)
    selected = sj.select_units(cfg, units)
    ids = [u.uid for u in selected]
    assert ids[0].startswith("vote:")
    assert "select:semantic" in ids
    assert "eval:semantic_sciart" in ids
    assert not any(u.kind == "recover" for u in selected)
    assert len(selected) == 3

    tier0 = sj.select_units(_cfg(tmp_path, phase="tier0"), units)
    tier0_ids = {u.uid for u in tier0}
    assert "select:coverage" in tier0_ids
    assert "recover:coverage_rec_grow1" in tier0_ids
    assert "select:area" not in tier0_ids


def test_only_includes_matching_eval(tmp_path: Path):
    cfg = _cfg(tmp_path, phase="full", only=("select:coverage",))
    units = sj.build_units(cfg)
    selected = {u.uid for u in sj.select_units(cfg, units)}
    assert "select:coverage" in selected
    assert "eval:coverage_sciart" in selected
    assert "select:semantic" not in selected


def test_vote_groups_merge_identical_vote_settings(tmp_path: Path):
    from experiments.runs import COVERAGE_RUNS

    specs = [s for s in COVERAGE_RUNS.values() if s.tag == "sciart"]
    groups = {sj._vote_group(s) for s in specs}
    # edge-on and edge-off (geometry/random) are the only two groups.
    assert len(groups) == 2
    slugs = {sj._vote_slug(g) for g in groups}
    assert len(slugs) == 2
    assert all(s.startswith(("edge_", "noedge_")) for s in slugs)


def test_state_roundtrip_and_local_fallback(tmp_path: Path):
    cfg = _cfg(tmp_path)
    cfg.job_drive.mkdir(parents=True)
    cfg.job_local.mkdir(parents=True)
    state = sj.State(cfg)
    state.update("select:semantic", state="done", duration_s=1.5)
    state.save()
    assert cfg.state_drive.exists()
    assert cfg.state_local.exists()

    reloaded = sj.State(cfg)
    assert reloaded.unit("select:semantic")["state"] == "done"
    cfg.state_drive.unlink()
    local_only = sj.State(cfg)
    assert local_only.unit("select:semantic")["state"] == "done"


def test_local_artifact_validation_requires_ply(tmp_path: Path):
    cfg = _cfg(tmp_path, phase="smoke")
    units = sj.build_units(cfg)
    unit = _unit(units, "select:semantic")
    _write_selection_artifacts(unit, ply=True)
    assert sj._local_ok(cfg, unit)
    (next(unit.out_local.glob("point_cloud/iteration_*/point_cloud.ply"))).unlink()
    assert not sj._local_ok(cfg, unit)


def test_sync_tree_is_incremental_and_atomic(tmp_path: Path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    (src / "a").mkdir(parents=True)
    (src / "a" / "x.json").write_text('{"a": 1}')
    (src / "y.bin").write_bytes(b"y" * 10)
    manifest = sj.sync_tree(src, dst)
    assert manifest["a/x.json"]["size"] > 0
    assert (dst / "a" / "x.json").read_text() == '{"a": 1}'
    assert not list(dst.rglob("*.tmp.*"))

    (src / "a" / "x.json").write_text('{"a": 2}')
    manifest2 = sj.sync_tree(src, dst, manifest)
    assert (dst / "a" / "x.json").read_text() == '{"a": 2}'
    assert manifest2["a/x.json"]["sha256"] != manifest["a/x.json"]["sha256"]


def test_validate_paths_rejects_bad_json(tmp_path: Path):
    p = tmp_path / "bad.json"
    p.write_text("{not json")
    assert sj._validate_paths([p])
    p.write_text("{}")
    assert not sj._validate_paths([p])


@pytest.mark.skipif(os.name != "posix", reason="flock is POSIX-only")
def test_runner_lock_excludes_second_runner(tmp_path: Path):
    cfg = _cfg(tmp_path)
    cfg.job_local.mkdir(parents=True)
    first = sj.RunnerLock(cfg)
    first.__enter__()
    try:
        with pytest.raises(RuntimeError):
            with sj.RunnerLock(cfg):
                pass
    finally:
        first.__exit__(None, None, None)


def test_expected_drive_mirrors_local_relative_paths(tmp_path: Path):
    cfg = _cfg(tmp_path, phase="smoke")
    units = sj.build_units(cfg)
    unit = _unit(units, "select:semantic")
    _write_selection_artifacts(unit)
    local = {p.relative_to(unit.out_local).as_posix()
             for p in sj._expected_local(cfg, unit)}
    drive = {p.relative_to(unit.out_drive).as_posix()
             for p in sj._expected_drive(cfg, unit)}
    assert drive == local


def test_aggregate_rebuilds_metrics_csv(tmp_path: Path):
    import argparse
    import csv

    cfg = _cfg(tmp_path)
    cfg.eval_drive.mkdir(parents=True)
    cfg.out_drive.mkdir(parents=True)
    payload = {
        "run_id": "semantic_sciart",
        "name": "semantic",
        "splits": {"train": {"psnr": 20.0, "ssim": 0.8, "lpips": 0.2,
                             "psnr_boundary": 18.0, "psnr_interior": 21.0,
                             "psnr_class_2": 19.0}},
        "gpu": "NVIDIA L4",
        "eval_protocol": {"no_images": True},
        "git_sha": "deadbeef",
    }
    (cfg.eval_drive / "semantic_sciart.json").write_text(json.dumps(payload))
    assert sj.cmd_aggregate(cfg, argparse.Namespace()) == 0
    rows = list(csv.DictReader(open(cfg.metrics_out)))
    assert len(rows) == 1
    assert rows[0]["Run ID"] == "semantic_sciart"
    assert rows[0]["GPU"] == "NVIDIA L4"
    assert float(rows[0]["Train PSNR band"]) == 18.0


def test_eval_protocol_change_only_resets_eval_units(tmp_path: Path):
    cfg = _cfg(tmp_path)
    state = sj.State(cfg)
    base = {
        "git_sha": "sha1",
        "model": {"sha256": "m1"},
        "data": {"digest": "d1"},
        "eval_protocol": {"backend": "gsplat"},
    }
    state.data["run_meta"] = base
    state.update("select:semantic", state="done")
    state.update("eval:semantic_sciart", state="done")
    state.save()

    changed = dict(base)
    changed["eval_protocol"] = {"backend": "inria"}
    sj._apply_meta_change(cfg, state, changed)
    assert state.unit("select:semantic")["state"] == "done"
    assert state.unit("eval:semantic_sciart")["state"] == "pending"

    changed2 = dict(changed)
    changed2["git_sha"] = "sha2"
    sj._apply_meta_change(cfg, state, changed2)
    assert state.unit("select:semantic")["state"] == "pending"
