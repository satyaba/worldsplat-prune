# GauU + UAVid implementation — agent handoff

Status: **open work**. Owner: any agent picking this up.
Context docs: [`../worldsplat_prune_spec.md`](../worldsplat_prune_spec.md) (D25–D32),
[`../datasets.md`](../datasets.md) §3 (ingestion), [`../references.md`](../references.md).
Scope: make the pipeline run on the **primary benchmark** — ingest pre-trained
CityGaussianV2 **GauU-Scene** models, produce **class-only** labels with a
**UAVid SegFormer**, wire the **semantic budget**, and evaluate.
Explicitly **out of scope**: any 3DGS retraining, the **MatrixCity** cross-domain
arm (deferred, spec §7.3), C5 temporal, C6 landmark.

> Read §0, §3 and §4 before writing code. §3 is the honest current-state
> assessment; §4 lists the interfaces you must not break.

---

## 0. Read first

- The project is **WorldSplat-Prune**: a **post-reconstruction, training-free**
  semantic-aware Gaussian pruning operator.
- The **benchmark is GauU-Scene + UAVid** (D25–D32): a *real*, drone-captured,
  oblique urban 3DGS dataset with **pre-trained CityGaussianV2** models, and
  **class-only** per-view classes from a **SegFormer** segmenter trained on
  **UAVid**.
- The operator (D1–D18) is **domain-agnostic and unchanged**. The priorities are
  **C1** (the operator) and **C3** (the **semantic budget**); C2/C4/C5/C6 are
  optional/dropped (spec §1.2).
- **Do not retrain 3DGS.** The operator acts on a frozen PLY; the *segmenter* is
  trained offline on UAVid (that is the only training in scope).

---

## 1. Contribution definitions (spec §1.2)

| id | Contribution | Priority |
|---|---|---|
| **C1** | Training-free, **semantic-boundary-preserving** pruning operator (band protect + bounded purity confidence + class-conditioned δ + geometry-edge term). | **primary** |
| **C3** | **Semantic budget** — class-conditioned allocation (`per_class` + `class_keep`), plus the budget-controllable LOD family. | **primary** |

---

## 2. Target architecture (where new code lives)

```
pre-trained CityGaussianV2 GauU checkpoint ──(T1)──► Inria model dir (frozen PLY + cameras)
                                                        │
UAVid ──(T2)──► SegFormer ─► class-only maps ───────────┤
                 semantic_composite/<stem>.npy          ▼
                                          SemanticStore ─► vote (majority) ─► VoteBundle
                                                        │
                                    (C1) plan_pruning(band, class_of) ─► keep mask ─► pruned PLY
                                                        │
                             (C3) allocation="per_class", class_keep ──► semantic LOD family
                                                        │
                                          (T5) LiDAR-geometric metrics ──► report
```

The operator (`worldsplat_prune/prune.py`) is the **single choke point**: C1
changes its gates/score; C3 changes its allocation; T1/T2 feed it; T5 scores it.

---

## 3. Current-state assessment (verified against code)

### C1 — operator (mostly Done)

| Component | Status | Evidence |
|---|---|---|
| Post-reconstruction / training-free | ✅ | `prune_model.py` loads a frozen PLY, no retrain; `prune.py` is pure tensors |
| Band absolute protect `d_i < δ` | ✅ | `prune.py` `DEFAULT_BAND = 0.04`, gate `d < delta` |
| Bounded purity confidence `1 − σ(1 − ρ^a)` | ✅ | `prune.py::semantic_confidence`, default σ=0.5, a=1 |
| Class-conditioned δ ([D20]) | ✅ | `band={class_id: δ}` + `stride`/`class_of` + `parse_band_class` + driver `--band_class` |
| Geometry-edge term ([D20]/[D30]) | ✅ | `semantic_utils.geometry_distance_transform`; `SemanticStore(edge_tol=…)`; `vote` combines `min(d_class, d_geom)`; driver `--edge_tol` |
| Control matrix (geometry / random / noband / per-segment) | ✅ | `plan_pruning` flags; arms in `experiments/runs.py` (`PRUNE_ARMS`) |

### C3 — semantic budget

| Component | Status | Evidence |
|---|---|---|
| Global budget `keep_frac` / `n_target` | ✅ | `prune.py` budget block; `prune_model.py --keep_frac/--n_target` |
| Per-segment allocator | ✅ (ablation) | `prune.py::_select_lowest` `allocation="per_segment"`; `budget.allocate` |
| LOD-family artifact | ✅ | `worldsplat_prune/export_lod.py::export_lod_family`; CLI `--export_family/--budgets` |
| **Per-class ("semantic") budget** | ❌ | `--allocation` only accepts `global`/`per_segment` (`prune_model.py` CLI); no `class_keep`; no class grouping |

### Label path (primary = SegFormer on UAVid)

| Component | Status | Evidence |
|---|---|---|
| Composite adapter (class+instance) | ✅ | `datasets/composite.py` (`COMPOSITE_STRIDE=10_000`), registered `composite`/`grounded_sam2` |
| **Class-only composite** | ✅ (by construction) | `class*10000+1`; `class_of = seg // stride` works unchanged; no new adapter ([D27]) |
| **SegFormer front-end + driver** | ❌ | the `frontend/` code is Grounded-SAM-2 (fallback); no SegFormer inference / class-only writer |
| 2D fallbacks (SAM2 / Grounded-SAM-2 / reference) | ✅ | `segment_sam2.py`, `frontend/`, `datasets/tum2twin.py` (context) |

### Vote

| Component | Status | Evidence |
|---|---|---|
| `vote_classes_over_views` (render/project, first/majority, occlusion) | ✅ | `worldsplat_prune/vote.py` |
| **Default = `majority`** ([D28]) | ❌ | driver sets `_d("vote", "first")` (`prune_model.py`); `vote.py` signature default `"first"` |

### Data / eval

| Component | Status | Evidence |
|---|---|---|
| GauU ingestion (checkpoint→model dir, down/  tiling) | ❌ | not implemented (doc: `datasets.md` §3) |
| LiDAR-geometric metrics | ❌ | `eval_worldsplat.py` does rendering metrics only |

---

## 4. Interfaces you must respect (do not break)

### 4.1 Label adapter contract — `worldsplat_prune/datasets/base.py`

```
resolve(image_name) -> path | None
load(image_name)    -> int32 [H,W] | None   # canonical map, 0 == void
meta()              -> dict
```

The canonical id is a **composite** `id = class_id * STRIDE + instance_id`,
`STRIDE = 10_000` (`datasets/composite.py`). **Class-only** data sets
`instance_id = 1`, so `class_id = id // 10_000`. **Do not add a new adapter** for
GauU ([D27]) — emit class-only composite maps and use `--label_adapter composite`.

### 4.2 SemanticStore output — `worldsplat_prune/semantic_store.py`

```
get(image_name, H, W) -> {"label": int32 [H,W], "dt": float32 [H,W],
                          "normal": float32 [H,W,2], "dt_geom"?: float32 [H,W]} | None
```

`dt` is the class-boundary distance transform; `dt_geom` is present only with
`edge_tol`.

### 4.3 Vote bundle — `worldsplat_prune/vote.py::VoteBundle`

`VoteBundle(seg: long[N], purity, void_frac, boundary_dist, n_views, seg_hist?, hist_labels?, meta)`.
`seg = 0` is void. On the class-only path `seg` is a class-only composite id.

### 4.4 Operator — `worldsplat_prune/prune.py::plan_pruning` (pure, device-agnostic)

```python
plan_pruning(alpha, scaling, *, boundary_dist, seg, purity, extent,
             keep_frac=0.5, n_target=None, band=DEFAULT_BAND, epsilon=…,
             strength=…, curve=…, use_band=True, use_purity=True,
             allocation="global", target=None, random_control=False, seed=0,
             stride=DEFAULT_STRIDE, class_of=None) -> PrunePlan
```

Gate precedence is **band > dead > contested** — keep it. `allocation` today is
`global|per_segment`; extend it (T3) without changing the others.

### 4.5 Manifest / arms — `experiments/runs.py`

`PruneSpec(arm, keep_frac, strength, band, seed, …)`, `PRUNE_ARMS`,
`prune_specs(...)`, arm→flags mapping, and `build_lod_cmd(...)`. Base model
default `base_30k`; budgets `{0.25,0.5,0.75}`.

### 4.6 Tests

Pure paths are **CPU-tested** under `tests/` (`tests/test_prune.py`,
`tests/test_vote.py`, `tests/test_composite.py`, `tests/test_export_lod.py`,
`tests/test_experiments.py`, `tests/test_semantic_utils.py`). New pure logic must
ship with matching unit tests; the CUDA `render` path is exercised only on a GPU.

---

## 5. Tasks

Each task: goal → files → approach → acceptance → est. Keep changes minimal and
backward-compatible; update the spec (§2.2/§5.2/§6) in the same change.

---

### T1 — GauU-Scene ingestion (checkpoint → Inria model dir)

**Goal.** Turn a pre-trained CityGaussianV2 GauU checkpoint into an eval-able
Inria model dir the driver can prune.

**Files.** New `worldsplat_prune/prep/ingest_gauu.py` (or a notebook cell);
doc `datasets.md` §3.1.

**Approach.**
- Download the GauU scene (official license / CityGaussian processed) and the HF
  checkpoint (`TeslaYang123/CityGaussianV2`, e.g. `UPPER_CAMPUS.zip`).
- Downsample images (`utils/image_downsample.py --factor 3.4175`).
- Checkpoint → PLY via `ckpt2ply` into
  `point_cloud/iteration_<N>/point_cloud.ply`.
- Build `cameras.json` + `input.ply` from the COLMAP loader with `eval=True`
  (llffhold=8), and an eval-able `cfg_args`. (Mirror the TUM2TWIN export cell.)
- Keep `lidar/reference.ply` for T5 / the geometry-edge term.

**Acceptance.**
- `python prune_model.py -m <gauu model> --label_adapter composite --dry_run`
  loads, finds train cameras, and prints a vote summary (`n_visible > 0`).
- The model dir is scored by `eval_worldsplat.py` (PSNR at reduced `-r`).
- Camera model is PINHOLE.

**Est.** ~1–2 days.

---

### T2 — UAVid SegFormer class-only front-end (C1/C3 feed)

**Goal.** Train a SegFormer on UAVid, adapt to GauU, and write per-view
**class-only** composite maps.

**Files.** New `worldsplat_prune/frontend/segformer.py` (inference → class maps →
class-only composite writer) + a training/adaptation driver
`worldsplat_prune/prep/train_uavid_segformer.py` (mmsegmentation); doc
`datasets.md` §3.2.

**Approach.**
- Train SegFormer (MiT) on UAVid's 8 classes with scale augmentation.
- Adapt: pseudo-label GauU with the UAVid model, filter by cross-view / 3D
  consistency (lift class votes to COLMAP points → majority → reproject),
  fine-tune, re-infer ([D31]).
- Inference writes `<dataset>/semantic_composite/<stem>.npy` as
  `class_id * 10_000 + 1` (class-only). No new adapter.
- Keep a small **hand-labelled** GauU held-out set for the transfer number.

**Acceptance.**
- `semantic_composite/*.npy` files exist with values `cls*10000+1` (0 = void).
- The composited map round-trips through `composite.read_composite_map` /
  `decode`, giving `class` in `1..8` and `instance == 1`.
- `--label_adapter composite` builds a `SemanticStore` and the vote reports a
  sane `mean_purity` / class histogram on a sample of GauU frames.

**Est.** ~2–4 days (mmseg toolchain + adaptation).

---

### T3 — Semantic budget: `allocation="per_class"` + `class_keep` (C3 — the #2 contribution)

**Goal.** Let the **budget** be class-conditioned: protect buildings, thin
ground/vegetation — the semantic-LoD control.

**Files.** `worldsplat_prune/prune.py` (allocation + `class_keep` + class
grouping), `prune_model.py` (CLI `--allocation per_class`, `--class_keep`),
`experiments/runs.py` (arm + `PruneSpec.class_keep`), tests.

**Approach.**
- Add `class_keep: Mapping[int, float] | None` to `plan_pruning`.
- In `_select_lowest` (or a sibling), for `allocation="per_class"`: group
  contested Gaussians by `class_of(seg)` (reuse the band hook), weight each class
  by `class_keep.get(c, 1.0) * count_c`, call `budget.allocate(k, weights)` to
  get per-class quotas, then delete the lowest-scoring within each class.
- Reconcile to the global `n_target`; a class with too few alive spills to
  others. Keep the count contract and the `global` default (D4).
- Driver flag `--class_keep class:weight` (repeatable) or a JSON path (mirror
  `--band_class` / `parse_band_class`). Record the table in `meta`/`report`.

**Acceptance.**
- With no `class_keep` / `allocation="global"`, output is **bitwise identical**
  to today (regression guard).
- A synthetic test: two classes with different `class_keep` get quotas
  proportional to `class_keep × count`, and the total matches `k`.
- `report()` records the `class_keep` table and per-class kept counts.
- New unit tests in `tests/test_prune.py` (+ `tests/test_experiments.py`).

**Est.** ~1 day.

---

### T4 — Vote default → `majority` ([D28])

**Goal.** Stable class assignment for the class budget.

**Files.** `prune_model.py` (`_d("vote", "majority")`), `worldsplat_prune/vote.py`
(signature default → `"majority"`), `experiments/runs.py` if it passes `--vote`.

**Approach.** Flip the default; keep `first` available as an ablation. Record the
choice in the bundle `meta` (already done).

**Acceptance.** Default run reports `vote=majority`; existing tests that assume
`first` are updated explicitly (not silently).

**Est.** ~0.25 day.

---

### T5 — LiDAR-geometric metrics (C4, optional)

**Goal.** Score the pruned asset against GauU's **LiDAR** reference geometry.

**Files.** New `worldsplat_prune/metrics_geometry.py` (or extend
`eval_worldsplat.py`) + tests; doc `spec §6`.

**Approach.** Given a pruned PLY and `lidar/reference.ply`, compute a
**Chamfer / surface** distance and a **LoD-edge proxy** (distance from scene
edges to reference edges); report per budget. Optional (C4).

**Acceptance.** Reports a numeric geometric error for a pruned vs unpruned PLY;
the unpruned model is the reference bar.

**Est.** ~1 day.

---

### T6 — Harness wiring (arms + LOD family)

**Goal.** Surface the semantic budget through the manifest.

**Files.** `experiments/runs.py` (`PRUNE_ARMS` add `"semantic_budget"`, `PruneSpec`
`class_keep`, arm→flags, `build_lod_cmd`); `experiments/README.md`.

**Approach.** Add the arm mapping to `--allocation per_class --class_keep …`;
ensure `build_lod_cmd` passes it. Keep arms matched at a given `(keep_frac, seed)`.

**Acceptance.** `--list-prune` shows the arm; `run_prune` emits the right flags;
existing arms unchanged.

**Est.** ~0.5 day.

---

### T7 — Tiling (spec [D22])

**Goal.** Process a ~1 km² scene as fixed tiles if it does not fit one pass.

**Files.** New `worldsplat_prune/prep/tile.py` + driver support; doc `spec §6`.

**Approach.** Fixed grid (with overlap), prune per tile, reassemble, report
per-tile + aggregate; seam-continuity check. Fixed across arms. Default:
untiled when it fits.

**Acceptance.** A tiled run reproduces the untiled counts when the scene fits;
tile seams are checked.

**Est.** ~1–2 days.

---

## 6. Decisions to make (open)

1. **T1 route** — official GauU (sign + email) vs the CityGaussian processed data.
2. **T2 adaptation** — amount/method of GauU pseudo-labelling; the size of the
   hand-labelled held-out set.
3. **T3 `class_keep` values** — start hand-set
   (`{building:1.0, tree:0.6, low vegetation:0.5, road:0.5, static car:0.8, clutter:0.2}`).
4. **T5 depth** — project LiDAR points vs rendered depth for the geometry-edge
   term and the metric.
5. **T7 tiling grid** — tile size / overlap.

Record each choice in the spec (§7.1) when made.

---

## 7. Suggested order

1. **T4** (trivial, correctness).
2. **T1** (unblocks everything; get a model dir).
3. **T2** (the label feed; the long pole).
4. **T3** (the #2 contribution; dataset-independent, can start in parallel).
5. **T6** (wire the arm).
6. **T7** (only if OOM).
7. **T5** (optional, last).

---

## 8. Definition of done

- **C1:** operator runs on a GauU scene end-to-end (load → vote → prune → eval);
  regression suite green.
- **C3:** `allocation="per_class"` + `class_keep` implemented, opt-in, default
  unchanged, unit-tested; a `semantic_budget` arm in the manifest; a
  `lod_manifest.json` whose `kept_class_histogram` shifts with `class_keep`.
- **Data:** `--label_adapter composite` runs on `gauu/upper_campus` with
  class-only maps from the UAVid SegFormer.
- Spec `docs/worldsplat_prune_spec.md` §5.2/§6/§9.3 and `docs/datasets.md`
  updated to reflect the new state.

---

## 9. Out of scope / do not touch

- **No 3DGS retraining** — the operator is post-reconstruction (C1/D25).
- Do **not** change the gate precedence (`band > dead > contested`) or the
  bounded-confidence form — settled (D1, D12).
- Do **not** add a new label adapter for GauU — class-only composite ([D27]).
- **MatrixCity** (deferred), **C5** (temporal), **C6** (landmark).
- Keep `allocation="global"` the default (D4).

---

## 10. File map (quick reference)

| Concern | File |
|---|---|
| Operator (gates/score/allocation) | `worldsplat_prune/prune.py` |
| Segment-budget allocator | `worldsplat_prune/budget.py` |
| Label lifting / vote | `worldsplat_prune/vote.py` |
| Per-view store + dt/normals | `worldsplat_prune/semantic_store.py`, `semantic_utils.py` |
| Label adapters | `worldsplat_prune/datasets/{base,replica,instance_dir,composite,tum2twin}.py`, `datasets/__init__.py` |
| Segmenter front-end (new) | `worldsplat_prune/frontend/segformer.py` (T2) |
| GauU ingestion (new) | `worldsplat_prune/prep/ingest_gauu.py` (T1) |
| Tiling (new) | `worldsplat_prune/prep/tile.py` (T7) |
| LOD family export | `worldsplat_prune/export_lod.py` |
| Driver | `prune_model.py` |
| Pruning manifest/arms | `experiments/runs.py` |
| Metric path | `eval_worldsplat.py`, `experiments/metrics.py` |
| Geometric metrics (new) | `worldsplat_prune/metrics_geometry.py` (T5) |
| Tests | `tests/test_{prune,vote,composite,experiments,export_lod,semantic_utils}.py` |
