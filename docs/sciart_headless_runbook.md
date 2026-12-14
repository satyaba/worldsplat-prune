# SciArt resumable runbook (notebook parity)

This is a **thin resume/save layer** over `Prune_SciArt.ipynb`. It does not
reimplement the method. The algorithm files are frozen at the notebook’s
`6338a9d` code; every arm runs the same command the notebook runs.

## What is new

Only orchestration:

- a unit ledger on Drive,
- skip completed arms/metrics,
- copy completed outputs to Drive after each arm,
- a 5 s heartbeat and a runner lock,
- adoption of outputs already produced by the notebook.

No vote cache, no vote-only pass, no extra pruning flags, no eval backend change.

## Notebook mapping

| Unit | Notebook source |
|---|---|
| setup | cells 2, 3, 5, 7, 22 |
| `eval_original` | cell 24 |
| `select:<run_id>` | `run_coverage_by_id` / `build_prune_cmd` |
| `recover:<run_id>` | `run_recover_by_id` / `build_recover_cmd` |
| save | notebook `save_run` to `<Drive>/sciart/prune_runs` |
| `metrics:<run_key>` | cell 25 `extract_coverage_run` / `extract_recover_run` |

## Code parity

Algorithm files:

```
prune_model.py
worldsplat_prune/vote.py
scene/gaussian_model.py
eval_worldsplat.py
experiments/metrics.py
experiments/runs.py
```

must be identical to `6338a9d`. The supervisor fingerprints them separately, so
orchestration commits do not invalidate completed arms.

Verify:

```bash
git diff 6338a9d -- prune_model.py worldsplat_prune/vote.py \
  scene/gaussian_model.py eval_worldsplat.py experiments/metrics.py \
  experiments/runs.py
```

It should be empty.

## Dataset

The notebook’s recorded run used:

```
<Drive>/raw/sciart/sciart_dataset.zip
```

The supervisor uses that zip by default, extracts only `sparse/0` and
`semantic_composite/` (as cell 7 does), and records a restore marker. A later
`dataset/` directory does not silently replace the prepared zip.

Override only if needed:

```bash
SCIART_DATASET_SOURCE=/path/to/prepared_dataset_or_zip
```

Images are **not** restored by default, matching cell 7. Cell 24/25 evaluation
loads GT frames on demand, so eval/metrics are skipped with a warning unless
`dataset/images` exists. To restore them:

```bash
SCIART_WITH_IMAGES=1
```

## Start

```bash
uv tool install google-colab-cli

git pull
./scripts/colab_sciart.sh stop

SCIART_BRANCH=feat/sciart-headless \
SCIART_PHASE=tier0 \
./scripts/colab_sciart.sh resume L4
```

Phases:

| phase | selection | recovery |
|---|---|---|
| `smoke` | `semantic` | – |
| `tier0` | `semantic`, `coverage` | `coverage_rec_grow1`, `semantic_rec_grow` |
| `tier1` | + `area`, `area_vis`, `area_vis_red`, `geometry`, `random` | + `coverage_rec_grow` |
| `selection` | all 13 | – |
| `recovery` | dependencies only | all 9 |
| `full` | all 13 | all 9 |

`eval_original` and per-arm metrics are included when their inputs are available.

## Existing notebook outputs

The supervisor adopts, without rerunning:

- `prune_runs/<run>_sciart` with `prune_report.json`, `keep_indices.npy`,
  `keep_mask.npy`, `vote_bundle.npz`, and the PLY;
- recovery output with `recovery_report.json`, indices, PLY;
- `metrics.csv` rows already present;
- `eval_original.json` if present.

This means the Tier 0 outputs already on Drive are not voted again.

## Resume / VM loss

State is at:

```
<Drive>/sciart/job/state.json
<Drive>/sciart/job/status.md
<Drive>/sciart/job/runner.json
```

After a disconnect the kernel may keep running. Do not start a second supervisor;
`runner.lock` will reject it. Monitor:

```bash
./scripts/colab_sciart.sh status
./scripts/colab_sciart.sh local-tail select_semantic
```

If the VM is gone:

```bash
./scripts/colab_sciart.sh stop
SCIART_BRANCH=feat/sciart-headless \
SCIART_PHASE=tier0 \
./scripts/colab_sciart.sh resume L4
```

Completed units are skipped; the currently running arm is rerun from scratch.

## Metrics

Cell 25 appends rows to `metrics.csv`. The supervisor keeps a local copy and
syncs it to Drive after each metrics row, then deduplicates by `Run ID` at the
end. It calls the notebook’s exact defaults (`backend="inria"`, `classes=None`,
`boundary_band=4`, `no_images=True` from the spec).

`eval_original` is cell 24’s exact command (`--backend gsplat --classes 2,3,4`).

## OOM note

The supervisor does not change the vote memory path. If an arm OOMs, the
notebook would need the same resources. Check:

1. the dataset is the prepared class-only zip (`dataset preflight` logs camera
   size and unique ids);
2. the VM is running `dr_aa` (setup force-reinstalls it like cell 5);
3. no stale vote process is alive.

If the exact notebook command still OOMs on L4, use A100 or re-prepare at a
coarser `RENDER_RES`; do not change the algorithm to work around it.
