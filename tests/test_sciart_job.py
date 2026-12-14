from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts import sciart_job as sj


def _cfg(tmp_path: Path, **kw) -> sj.Config:
    return sj.Config(drive_home=tmp_path / "drive", run_root=tmp_path / "run",
                     **kw)


def _unit(units, uid):
    return next(u for u in units if u.uid == uid)


def _write_select_output(unit):
    base = unit.out_local
    base.mkdir(parents=True, exist_ok=True)
    (base / "prune_report.json").write_text("{}")
    (base / "keep_indices.npy").write_bytes(b"idx")
    (base / "keep_mask.npy").write_bytes(b"mask")
    (base / "vote_bundle.npz").write_bytes(b"npz")
    ply = base / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    ply.parent.mkdir(parents=True, exist_ok=True)
    ply.write_bytes(b"x" * 2048)


def test_unit_graph_matches_manifest(tmp_path: Path):
    cfg = _cfg(tmp_path, phase="full")
    units = sj.build_units(cfg)
    kinds = {k: sum(1 for u in units if u.kind == k) for k in
             ("eval_original", "select", "recover", "metrics")}
    assert kinds["eval_original"] == 1
    assert kinds["select"] == 13
    assert kinds["recover"] == 9
    assert kinds["metrics"] == 22


def test_phases_select_notebook_tiers(tmp_path: Path):
    cfg = _cfg(tmp_path, phase="smoke")
    units = sj.build_units(cfg)
    smoke = {u.uid for u in sj.select_units(cfg, units)}
    assert smoke == {"eval_original", "select:semantic",
                     "metrics:semantic_sciart"}

    tier0 = {u.uid for u in sj.select_units(_cfg(tmp_path, phase="tier0"), units)}
    assert "select:semantic" in tier0
    assert "select:coverage" in tier0
    assert "recover:coverage_rec_grow1" in tier0
    assert "recover:semantic_rec_grow" in tier0
    assert "metrics:coverage_sciart" in tier0
    assert "select:area" not in tier0

    full = sj.select_units(_cfg(tmp_path, phase="full"), units)
    assert len(full) == 45


def test_select_command_is_exactly_the_notebook_arm(tmp_path: Path):
    cfg = _cfg(tmp_path)
    units = sj.build_units(cfg)
    unit = _unit(units, "select:semantic")
    cmd = sj._cmd_for_unit(cfg, unit)
    joined = " ".join(cmd)
    assert "prune_model.py" in joined
    assert "--no_images" in joined
    assert "--source_path" in joined
    assert "--vote_only" not in joined
    assert "--vote_bundle_cache" not in joined
    assert "--method" not in joined  # paper arm default


def test_eval_original_command_matches_cell_24(tmp_path: Path):
    cfg = _cfg(tmp_path)
    unit = _unit(sj.build_units(cfg), "eval_original")
    joined = " ".join(sj._cmd_for_unit(cfg, unit))
    assert "--backend gsplat" in joined
    assert "--classes 2,3,4" in joined
    assert "--boundary_band 4" in joined
    assert "--no_images" in joined


def test_dataset_source_prefers_recorded_zip(tmp_path: Path):
    cfg = _cfg(tmp_path)
    zip_path = cfg.drive_home / "raw" / "sciart" / "sciart_dataset.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    zip_path.write_bytes(b"zip")
    # Even if a later directory appeared, the notebook's recorded source wins.
    (cfg.drive_home / "sciart" / "dataset").mkdir(parents=True)
    assert sj._dataset_source(cfg) == zip_path


def test_local_output_requires_ply(tmp_path: Path):
    cfg = _cfg(tmp_path)
    unit = _unit(sj.build_units(cfg), "select:semantic")
    _write_select_output(unit)
    assert sj._local_ok(cfg, unit)
    next(unit.out_local.glob("point_cloud/iteration_*/point_cloud.ply")).unlink()
    assert not sj._local_ok(cfg, unit)


def test_adopt_existing_notebook_output(tmp_path: Path):
    cfg = _cfg(tmp_path)
    state = sj.State(cfg)
    state.data["run_meta"] = {
        "algorithm": "a", "model_sha": "m", "dataset": {"path": "z"},
    }
    unit = _unit(sj.build_units(cfg), "select:semantic")
    _write_select_output(unit)
    assert sj._adopt(cfg, state, unit)
    assert state.unit(unit.uid)["state"] == "done"
    assert state.unit(unit.uid)["adopted"] is True


def test_adopt_existing_metrics_row(tmp_path: Path):
    cfg = _cfg(tmp_path)
    state = sj.State(cfg)
    state.data["run_meta"] = {"algorithm": "a", "model_sha": "m",
                              "dataset": {"path": "z"}}
    cfg.metrics_local.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.metrics_local, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Run ID"])
        w.writeheader()
        w.writerow({"Run ID": "semantic_sciart"})
    unit = _unit(sj.build_units(cfg), "metrics:semantic_sciart")
    assert sj._adopt(cfg, state, unit)
    assert state.unit(unit.uid)["state"] == "done"


def test_state_roundtrip(tmp_path: Path):
    cfg = _cfg(tmp_path)
    cfg.job_drive.mkdir(parents=True)
    cfg.job_local.mkdir(parents=True)
    state = sj.State(cfg)
    state.update("select:semantic", state="done", duration_s=2)
    state.save()
    assert sj.State(cfg).unit("select:semantic")["state"] == "done"


def test_sync_tree_incremental(tmp_path: Path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    (src / "a.json").write_text('{"a": 1}')
    m = sj.sync_tree(src, dst)
    assert (dst / "a.json").read_text() == '{"a": 1}'
    (src / "a.json").write_text('{"a": 2}')
    sj.sync_tree(src, dst, m)
    assert (dst / "a.json").read_text() == '{"a": 2}'
    assert not list(dst.rglob("*.tmp.*"))


def test_metrics_dedupe(tmp_path: Path):
    cfg = _cfg(tmp_path)
    cfg.metrics_local.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.metrics_local, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Run ID", "Train PSNR"])
        w.writeheader()
        w.writerow({"Run ID": "x", "Train PSNR": 1})
        w.writerow({"Run ID": "x", "Train PSNR": 2})
    sj._dedupe_metrics(cfg)
    with open(cfg.metrics_local, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["Train PSNR"] == "2"


def test_adopt_drive_only_output(tmp_path: Path):
    cfg = _cfg(tmp_path)
    state = sj.State(cfg)
    state.data["run_meta"] = {"algorithm": "a", "model_sha": "m",
                              "dataset": {"path": "z"}}
    unit = _unit(sj.build_units(cfg), "select:coverage")
    # write only to Drive, as the notebook's save_run did
    unit.out_drive.mkdir(parents=True, exist_ok=True)
    (unit.out_drive / "prune_report.json").write_text("{}")
    (unit.out_drive / "keep_indices.npy").write_bytes(b"i")
    (unit.out_drive / "keep_mask.npy").write_bytes(b"m")
    (unit.out_drive / "vote_bundle.npz").write_bytes(b"v")
    ply = unit.out_drive / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    ply.parent.mkdir(parents=True, exist_ok=True)
    ply.write_bytes(b"x" * 2048)
    assert sj._adopt(cfg, state, unit)
    assert sj._local_ok(cfg, unit)
    assert state.unit(unit.uid)["adopted"] is True


def test_adopt_eval_original_json(tmp_path: Path):
    cfg = _cfg(tmp_path)
    state = sj.State(cfg)
    state.data["run_meta"] = {"algorithm": "a", "model_sha": "m",
                              "dataset": {"path": "z"}}
    unit = _unit(sj.build_units(cfg), "eval_original")
    unit.out_drive.parent.mkdir(parents=True, exist_ok=True)
    unit.out_drive.write_text('{"splits": {}}')
    assert sj._adopt(cfg, state, unit)
    assert unit.out_local.exists()
