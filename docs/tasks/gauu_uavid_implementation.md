# GauU + UAVid implementation handoff

Status: **implemented / lean**. This is the short map of the current pipeline.
The method itself is in [`../worldsplat_prune_spec.md`](../worldsplat_prune_spec.md);
dataset preparation is in [`../datasets.md`](../datasets.md).

## Pipeline

```
pre-trained CityGaussianV2 GauU checkpoint
        │  prep/ingest_gauu.py
        ▼
Inria model dir (frozen PLY + cameras + cfg_args)
        │
UAVid ──► SegFormer (frontend/segformer.py) ──► semantic_composite/<stem>.npy
        │                                        (class * 10000 + 1)
        ▼
SemanticStore ──► vote.py (depth-aware majority vote)
        │               ├─ occlusion filter (rendered depth)
        │               └─ edge term (rendered or --depth_dir depth)
        ▼
prune.py (band + dead + score + per-class budget) ──► pruned PLY
        │
        └─ export_lod.py (budget family)
```

## What is done

- **Ingestion** — `worldsplat_prune.prep.ingest_gauu` assembles the model dir
  (PLY, `cameras.json`, `input.ply`, `cfg_args`, LiDAR reference).
- **SegFormer/UAVid** — `worldsplat_prune.frontend.segformer` writes class-only
  composite maps; training/adaptation lives in
  `worldsplat_prune.prep.train_uavid_segformer`.
- **Vote** — `worldsplat_prune.vote`: majority default, occlusion filter,
  mask-margin, `first`/`project` ablations, geometry-edge term from rendered
  depth or `--depth_dir`.
- **Operator** — `worldsplat_prune.prune`: band protect, dead rule, bounded
  purity score, always-per-class budget with a `{class: f_c}` table.
- **Driver** — `prune_model.py`; **budget family** — `export_lod.py`.
- **Evaluation** — `eval_worldsplat.py` + `experiments/metrics.py`.
- **Ablations** — `experiments/runs.py`: `semantic`, `uniform`, `noedge`,
  `noband`, `nopurity`, `geometry`, `random`, plus sweeps.

## Interfaces (do not break)

- `worldsplat_prune/datasets/base.py`: `load(image_name) -> int32 [H,W] | None`,
  optional `load_depth(image_name) -> float32 [H,W] | None`.
- `worldsplat_prune/semantic_store.py`: `get(image_name, H, W)` returns
  `{"label", "dt"}`.
- `worldsplat_prune/vote.py::VoteBundle`: `seg, purity, boundary_dist, n_views,
  meta`.
- `worldsplat_prune/prune.py::plan_pruning` is pure torch and device-agnostic;
  it returns a `PrunePlan` with `keep`, `delete`, `class_stats`, `report()`.
- `experiments/runs.py::build_prune_cmd` is the single place that turns a
  `PruneSpec` into driver flags.

## Remaining work (measurement, not design)

- calibrate the UAVid `f_c` table and class-conditioned `δ` on the target scene;
- run the `PRUNE_RUNS` grid on `UPPER_CAMPUS`, collect rows via
  `extract_prune_all`, and write the results report;
- optional LiDAR-geometric metrics beyond PSNR.

## Out of scope

No 3DGS retraining. No Grounded-SAM2/SAM2/reference-geometry label routes; those
were removed (see the spec §7). The segmenter is trained offline on UAVid.
