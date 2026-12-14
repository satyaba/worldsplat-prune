# SciArt headless runbook (Colab CLI, resumable)

This is the reliable replacement for running `Prune_SciArt.ipynb` in an
interactive VSCode/Colab kernel.  The connection only starts and monitors the
job; the job itself runs to completion on the VM and checkpoints every unit to
Google Drive.

## Why this exists

- A dropped notebook connection kills the Python kernel and the current
  `prune_model.py` child process.
- If Colab reclaims the VM, `/content` is gone.
- Every selection arm used to re-run the ~3000-camera semantic vote.

The supervisor fixes all three:

- units are separate subprocesses;
- state and artifacts live on Drive;
- the vote bundle is computed once per vote configuration and reused.

## Layout on Drive

```
<SCIART_DRIVE_HOME>/sciart/
  prune_runs/<run>_sciart/           # PLY, prune/recovery report, indices, cfg_args
  job/
    state.json                       # authoritative resume ledger
    status.md                        # dashboard (readable from phone/laptop)
    runner.json                      # heartbeat / ownership
    manifest.json                    # sizes + SHA-256 of synced artifacts
    run_meta.json                    # git SHA, GPU, model/data fingerprints
    logs/<unit>.log
    eval/<run>_sciart.json           # one eval record per arm
    metrics.csv                      # rebuilt from eval JSONs
    cache/vote/<group>/              # shared vote bundle (bundle.npz + meta)
    cache/wheels/<key>/              # cached CUDA-extension wheels
```

`prune_runs/metrics.csv` is a copy of the aggregated table.

## One-time local setup

```bash
uv tool install google-colab-cli
colab --version
```

The Colab CLI is Linux/macOS only. It authenticates with your Google account on
first use.

Push the branch containing these scripts first. The bootstrap clones that
branch on the VM:

```bash
git push -u origin feat/sciart-headless
```

Set `SCIART_BRANCH=feat/sciart-headless` until it is merged into
`simplify/paper-method`.

## Start a run

From your laptop, in the repo root:

```bash
# L4 is the practical default; it is usually available.
./scripts/colab_sciart.sh start L4

# If you want to try A100, this retries and falls back to L4:
./scripts/colab_sciart.sh a100
```

The helper:

1. allocates or reuses a session named `sciart`;
2. mounts Google Drive;
3. runs `colab exec -s sciart --timeout 0 -f scripts/sciart_bootstrap.py`.

The bootstrap updates the repo to `origin/$SCIART_BRANCH`, then runs
`scripts/sciart_job.py supervise`.

Default phase is `tier0`.  Set `SCIART_PHASE` to choose another phase:

```bash
SCIART_PHASE=smoke     ./scripts/colab_sciart.sh start L4
SCIART_PHASE=tier1     ./scripts/colab_sciart.sh start L4
SCIART_PHASE=full      ./scripts/colab_sciart.sh start L4
SCIART_PHASE=selection ./scripts/colab_sciart.sh start L4
SCIART_PHASE=recovery  ./scripts/colab_sciart.sh start L4
```

Phases:

| phase | selection | recovery | eval |
|---|---|---|---|
| `smoke` | `semantic` | – | `semantic` |
| `tier0` | `semantic`, `coverage` | `coverage_rec_grow1`, `semantic_rec_grow` | those 4 |
| `tier1` | + `area`, `area_vis`, `area_vis_red`, `geometry`, `random` | + `coverage_rec_grow` | all selected |
| `selection` | all 12 selection arms | – | all selection |
| `recovery` | (dependencies only) | all 9 recovery arms | all recovery |
| `full` | all 12 | all 9 | all 23 |

## Monitor

The kernel is busy for hours; a second `colab exec` queues behind it, so use
Drive rather than the kernel:

```bash
./scripts/colab_sciart.sh status
```

This runs `colab download` for `job/status.md` and prints it. You can also open
`status.md` in Google Drive from any device.

Tail one unit:

```bash
./scripts/colab_sciart.sh tail select_semantic
```

The unit name is sanitized (`:` becomes `_`) in log filenames.

## Disconnect, VM loss, resume

If the local `colab exec` client drops:

- the kernel keeps executing;
- the VM stays alive while the kernel is active;
- progress continues to be written to Drive.

If the VM is reclaimed anyway:

```bash
colab sessions                 # check what is still assigned
./scripts/colab_sciart.sh resume L4
```

`resume` stops the old named session first, then starts a new one with
`SCIART_FORCE=1` so a fresh-but-dead runner heartbeat does not block the
takeover.  The new VM runs `setup` and then skips every unit already marked
`done`.

You can also do it by hand:

```bash
colab new -s sciart2 --gpu L4
colab drivemount -s sciart2
colab exec -s sciart2 --timeout 0 --env SCIART_FORCE=1 -f scripts/sciart_bootstrap.py
```

## What "done" means

A unit is `done` only when:

1. its subprocess exited 0;
2. all expected local artifacts exist and JSON files parse;
3. the artifacts were copied to Drive and verified by size/SHA-256;
4. the unit fingerprint still matches the current git SHA, model and dataset.

The state update is written last.  A partially written PLY or report is never
trusted; interrupted output is overwritten on the next run.

## Vote cache

Each unique vote configuration gets one shared bundle:

```
job/cache/vote/edge_<hash>/
job/cache/vote/noedge_<hash>/
```

The fingerprint covers the model PLY (SHA-256), `sparse/0`, label directory
names/sizes, camera order, all vote flags, and the git SHA.  A mismatched cache
is recomputed rather than silently reused.

The selection arms still write their own `vote_bundle.npz` because
`recover_model.py` needs it per pruned model.  The shared cache is what avoids
recomputing the expensive render pass.

## Evaluation protocol

The current protocol is intentionally:

```
eval_worldsplat.py --no_images --backend gsplat --boundary_band 4 --classes 2,3,4
```

It evaluates the train split only (the `--no_images` loader has no test cameras).
This is recorded in every `eval/<run>.json` under `eval_protocol`.  When the
COLMAP/image-name mismatch is fixed, add a new protocol id rather than mixing
rows silently.

`--no_images` still loads GT RGB frames on demand from `DATASET_DIR/images`, so
setup restores `images/` when `--with-images` (the default) is on.  If those
frames are absent, eval will fail; the setup log warns about it.

## GPU choice and consistency

- Use L4 by default.  The vote is one view at a time and does not require A100
  memory.
- A100 is a speedup, not a requirement.  `./scripts/colab_sciart.sh a100`
  retries and falls back to L4.
- Every eval records `gpu`.  If you want one strictly consistent table, all
  PLYs are on Drive, so re-run evaluation on one GPU family:

```bash
colab exec -s sciart --env SCIART_PHASE=full -f scripts/sciart_bootstrap.py
# then, inside the VM or via a wrapper:
python scripts/sciart_job.py eval --all --force-eval
```

## Disk usage

All PLYs, reports, indices, eval JSONs and logs are saved to Drive.  A rough
projection is 10–12× the original PLY size for the 21 model arms, plus the
dataset.  With >100 GB free this fits, but setup prints local and Drive free
space before starting.

Local scratch is cleaned only by you; `sync` copies and verifies, but does not
delete.  If `/content` gets tight, delete local `output/*/point_cloud` after a
verified sync; `recover` and `eval` will re-download the model from Drive when
needed.

## Safety rules

- Prefer a fresh Colab session.  Reusing a VM where a different codebase
  swapped `diff_gaussian_rasterization` (e.g. a vanilla-3DGS baseline) can leave
  the wrong rasterizer installed even though it still imports.
- Run one supervisor per Drive job.  A local `flock` plus a Drive heartbeat
  prevents two live runners.
- `--force` is for the case where you know the old VM is gone.  `resume` stops
  the old named session before forcing.
- Do not re-run the old notebook loops (`for rid in ...`) against the same
  output tree; the supervisor owns those directories now.
- The bootstrap does `git reset --hard origin/$SCIART_BRANCH` on the VM.  Commit
  and push changes before starting a run.

## Manual commands on the VM

```bash
python scripts/sciart_job.py setup
python scripts/sciart_job.py status
python scripts/sciart_job.py run --phase tier0
python scripts/sciart_job.py sync
python scripts/sciart_job.py eval --all
python scripts/sciart_job.py aggregate
python scripts/sciart_job.py run --phase full --only select:semantic,eval:semantic_sciart
```

`run --dry-run` prints the commands without executing them.

## Troubleshooting

**`Drive home does not exist`**
Mount Drive first: `colab drivemount -s sciart`, or run the notebook mount cell.

**`another runner heartbeat is ... old`**
The previous runner may still be alive. Check `colab sessions`, stop the old
session, or use `resume`/`--force`.

**CUDA extension import fails**
Setup tries the wheel cache, then rebuilds.  The log is in `job/logs/` and on
stdout.  For a build error, the real compiler message is usually in the last
lines of `pip wheel`; run the failing submodule's
`python setup.py build_ext --inplace` on the VM to surface it.

**Vote OOMs on an L4 (large CityGaussian model)**
The vote renderer no longer materialises `GaussianModel.get_features()` (an
`[N, 16, 3]` SH concatenation) for every view; it renders with a constant
`override_color` because the vote only needs `radii` + depth.  Eval also caches
the concatenated SH features once per model instead of once per view.  If a
very large model still OOMs, use an A100 or re-prepare the dataset at a coarser
`RENDER_RES` (the prepare notebook defaults to 4).

**Eval fails with a missing image**
`--no_images` still needs `DATASET_DIR/images` for GT.  Re-run setup with
`--with-images` (default) and confirm the dataset directory contains images
whose names match the COLMAP camera names.

**Only train metrics appear**
That is the current intentional protocol.  The future `--eval` split should be
added as a new `eval_protocol`, not by changing this one in place.
