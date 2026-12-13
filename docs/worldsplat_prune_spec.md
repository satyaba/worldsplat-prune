# WorldSplat-Prune — implementation notes for the paper method

> **Scope.** This document describes the implementation of the paper method:
> post-reconstruction, depth-aware semantic pruning of a frozen 3DGS model with
> a **per-class retention budget**. It is intentionally shorter than the earlier
> design spec; obsolete alternatives are recorded in §7.

---

## 1. Objective

Given an already-trained 3DGS model (a PLY; no retraining), remove Gaussians to
meet a **per-class retention budget** while preserving semantic structure. The
output is a standalone model directory that the same evaluation path can score.

Inputs:

- a frozen model dir (`point_cloud/iteration_<N>/point_cloud.ply`, `cfg_args`);
- per-view **class-only** maps from a SegFormer trained on UAVid
  (`<DATASET_DIR>/semantic_composite/<stem>.npy`, ids `class*10000 + 1`);
- optionally, per-view depth maps (`--depth_dir`) for the geometry-edge term.

The operator never trains and never modifies the source PLY.

---

## 2. Method

### 2.1 Semantic front-end (paper §3.1)

Per-view class maps come from a **SegFormer** trained on **UAVid** (8 urban
classes: building, road, tree, low vegetation, static car, moving car, human,
clutter). The segmenter is trained offline; the pruning method is agnostic to
how the maps were produced.

Canonical map:

```
composite_id = class_id * 10000 + 1        (0 == void)
class_id     = composite_id // 10000
```

Code: `worldsplat_prune/frontend/segformer.py`,
`worldsplat_prune/prep/train_uavid_segformer.py`,
`worldsplat_prune/datasets/composite.py`.

### 2.2 Depth-aware class vote (paper §3.2)

Process every camera pose independently.

1. **Membership.** With `visibility=render` (default), a Gaussian is a member
   when the rasterizer gives it a visible footprint (`radii > 0`). A
   `visibility=project` preview path (centre in frame) is retained as an
   ablation.
2. **Pixel lookup.** Project the centre through `cam.full_proj_transform` and
   read the class map at the nearest pixel. An out-of-frame member contributes
   void (`0`).
3. **Mask-margin filter.** Optionally discard samples within `m` px of a class
   boundary (`m = 0` by default).
4. **Occlusion filter.** Let `ref(p)` be the rasterizer's α-weighted inverse
   depth at pixel `p`, and `z_g` the Gaussian's camera-space depth. With
   relative tolerance `τ = 0.02`, discard the sample when
   `1/z_g < (1 − τ)·ref(p)`. Discarded samples contribute to neither the
   labelled nor the void count.
5. **Vote.** Aggregate surviving labels by **majority** (default); ties and
   never-seen Gaussians are void. A Gaussian seen in fewer than `min_views = 3`
   views is also void. `vote=first` is retained as an ablation.
6. **Geometry-edge term.** A second boundary distance is computed from depth
   discontinuities. For a per-view depth map `z` (see §2.3):

   ```
   E_v = { p : |z(p) − z(q)| > max(ε_abs, τ_e·min(z(p), z(q)))
           for some 4-neighbour q }
   dt_geom,v(p) = dist(p, E_v)
   ```

   with `τ_e = --edge_tol` (default 0.05, `0` disables) and
   `ε_abs = --edge_abs_tol` (default 0.02). `--edge_occlusion_only` marks only
   the near side of a depth jump.

Outputs per Gaussian `i`:

- assigned segment id `seg_i` (`0 == void`);
- purity `ρ_i = #views voting for the assigned label / #views sampling i`;
- boundary distance
  `d_i = min(mean_v dt_class,v(p_i^v), mean_v dt_geom,v(p_i^v)) / 100`,
  clamped to `[0, 1]` (`dt_norm = 100` px);
- support `n_views_i`.

Never-seen or below-`min_views` Gaussians get `seg = 0`, `ρ = 0`, `d = 1.0`
(conservative interior, so the band does not protect them).

Code: `worldsplat_prune/vote.py`.

### 2.3 Depth sources for the edge term

Precedence, per view:

1. `--depth_dir`: `<depth_dir>/<stem>.npy|.png|.tif` as camera-space depth `z`
   (`0` = invalid);
2. an adapter `load_depth` hook (dataset-specific, e.g. LiDAR);
3. the rasterizer's rendered inverse depth (`depth = 1/invdepth` where valid);
4. with `visibility=project` and no depth source, the edge term is disabled
   (`edge_term=false`, `edge_source="none"` in the metadata).

Rendered depth is the default and is always available under
`visibility=render`; `--depth_dir` is the stronger, independent (LiDAR/GT)
signal.

### 2.4 Pruning selection (paper §3.3)

Gates, in order:

- **Band protect:** `d_i < δ`. Default `δ = 0.04` (a 4-px shell at
  `dt_norm = 100`). A `{class_id: δ}` table (`--band_class`) is an ablation.
- **Dead:** `α_i < ε` (`ε = 0.005`) or `max_k s_ik > 0.1·S_e`, unless
  band-protected. Dead Gaussians are removed outside the quota.
- **Contested:** alive and not band-protected. Only contested Gaussians are
  ranked.

Keep-score (higher = keep):

```
w_i = 1 − λ·(1 − ρ_i^γ)
c_i = α_i · (Π_k s_ik) · w_i
```

with `λ = 0.5`, `γ = 1`. `use_band=False`, `use_purity=False`,
`strength` (λ), `curve` (γ), `band` (δ), `band_class`, and
`random_control` are the ablation switches.

Code: `worldsplat_prune/prune.py`.

### 2.5 Per-class retention budget (paper §3.4)

For each class `c` (`class = seg // 10000`), let `N_c` be its count in the
**original** model and `f_c` its retention fraction (`--keep_frac_class`, with
default `f_0 = 0.5` from `--keep_frac`).

```
target_c = round(f_c · N_c)
A_c      = alive Gaussians of class c
P_c      = band-protected alive Gaussians of class c
C_c      = A_c \ P_c                         (contested)
r_c      = min(max(A_c − max(target_c, P_c), 0), C_c)
```

Delete the `r_c` contested Gaussians of class `c` with the **lowest** `c_i`.
`N_target = Σ_c target_c`. The per-class report records
`N_c, target_c, A_c, P_c, C_c, deleted_c, kept_c` and floor/ceiling breaches.

The budget is always per-class; an empty `--keep_frac_class` table is the
uniform-budget ablation. There is no global top-k allocation path.

Code: `worldsplat_prune/prune.py`, driver `prune_model.py`.

---

## 3. Driver

```bash
# method defaults: majority vote, rendered depth edge term, per-class budget
python prune_model.py -m <model_dir> --label_adapter composite \
    --keep_frac 0.5 \
    --keep_frac_class 1:0.9 --keep_frac_class 2:0.5 \
    --out_dir <model_dir>/pruned_semantic

# geometry-only control
python prune_model.py -m <model_dir> --label_adapter composite \
    --keep_frac 0.5 --no_band --no_purity --edge_tol 0 \
    --out_dir <model_dir>/pruned_geom

# optional LiDAR/GT depth for the edge term
python prune_model.py -m <model_dir> --label_adapter composite \
    --depth_dir <DATASET_DIR>/depths --keep_frac 0.5

# budget family
python prune_model.py -m <model_dir> --label_adapter composite \
    --keep_frac_class 1:0.9 --export_family --budgets 0.25,0.5,0.75
```

Key flags:

| flag | default | purpose |
|---|---|---|
| `--label_adapter` | `composite` | class-only label source |
| `--vote` | `majority` | `first` is an ablation |
| `--visibility` | `render` | `project` is a preview/ablation |
| `--min_views` | 3 | support floor |
| `--mask_margin` | 0 | class-rim filter |
| `--depth_tol` | 0.02 | occlusion tolerance; `--no_occlusion` disables |
| `--edge_tol` | 0.05 | depth-edge threshold; `0` disables |
| `--edge_abs_tol` | 0.02 | depth-edge absolute floor |
| `--edge_occlusion_only` | off | near side of depth jumps only |
| `--depth_dir` | none | per-view depth override |
| `--keep_frac` | 0.5 | default `f_0` |
| `--keep_frac_class` | none | per-class `f_c` table |
| `--band` | 0.04 | scalar δ |
| `--band_class` | none | class-conditioned δ (ablation) |
| `--strength` / `--curve` | 0.5 / 1.0 | λ / γ |
| `--no_band`, `--no_purity` | off | control/ablation switches |
| `--random`, `--seed` | off / 0 | random structure bar |

`--export_family` runs load + vote once and writes `lod_<frac>/` directories
plus `lod_manifest.json`. The budget series varies the default `f_0`; explicit
`--keep_frac_class` entries stay absolute.

---

## 4. Ablation surface

| Component | Knob | Values |
|---|---|---|
| Boundary protect | `--band` / `--no_band` | 0.02, 0.04, 0.08; off |
| Class-conditioned δ | `--band_class` | scalar vs per-class table |
| Purity confidence | `--strength`, `--curve`, `--no_purity` | λ 0.25/0.5/0.75; γ 0.5/1/2; off |
| Per-class budget | `--keep_frac_class` | uniform vs class table |
| Depth edge | `--edge_tol`, `--edge_abs_tol`, `--edge_occlusion_only` | 0/0.02/0.05/0.1; on/off |
| Depth source | `--depth_dir` | rendered vs LiDAR/GT |
| Vote filters | `--mask_margin`, `--no_occlusion`, `--depth_tol`, `--min_views` | 0/1/2/4; on/off; 0.01/0.02/0.05; 1/3/5 |
| Vote rule | `--vote` | majority / first |
| Visibility | `--visibility` | render / project |
| Controls | `--random`; `--no_band --no_purity --edge_tol 0` | random; geometry-only |

The manifest in `experiments/runs.py` builds these arms:
`semantic`, `uniform`, `noedge`, `noband`, `nopurity`, `geometry`, `random`,
plus λ/δ/edge/mask-margin/min-views sweeps.

---

## 5. Evaluation protocol

- **Benchmark:** GauU-Scene (real drone oblique urban scenes) with pre-trained
  CityGaussianV2 models; prune the frozen assets.
- **Labels:** SegFormer/UAVid class-only maps.
- **Arms:** the §4 matrix at matched budgets ∈ {0.25, 0.5, 0.75}, n ≥ 3 seeds.
- **Metrics:** global PSNR/SSIM/LPIPS, boundary/interior PSNR (class-boundary
  band), Gaussian count, and render cost. Optional LiDAR-geometric metrics.
- **Diagnostics:** per-class kept histogram, Jaccard/TV of kept sets between
  arms, `k_dead`/`k_contested` and the per-class floor/ceiling report.

Code: `eval_worldsplat.py`, `experiments/metrics.py`,
`experiments/runs.py`.

---

## 6. Code map

| Paper | Code |
|---|---|
| §3.1 SegFormer/UAVid | `frontend/segformer.py`, `prep/train_uavid_segformer.py` |
| class-only composite map | `datasets/composite.py` |
| §3.2 vote + depth | `vote.py`, `semantic_store.py`, `semantic_utils.py` |
| §3.3 gates + score | `prune.py` |
| §3.4 per-class budget | `prune.py` |
| driver | `prune_model.py` |
| budget family | `export_lod.py` |
| evaluation | `eval_worldsplat.py` |
| ablation manifest | `experiments/runs.py` |

### 6.1 Refined coverage mode and training-free recovery (extension)

The paper path is unchanged (`--method paper`).  An opt-in refinement targets
the holes left in aggressively pruned classes:

- **`--method coverage`** switches the geometric term from 3D volume
  (`s1*s2*s3`) to visible footprint (`s1*s2`), multiplies by the vote's
  per-Gaussian front-surface fraction (`front_frac`), divides by a same-class
  voxel-redundancy penalty, and allocates the per-class deletion budget per
  spatial cell (`--stratify voxel`).  The individual switches
  (`--score_geom`, `--visibility_weight`, `--redundancy`, `--redundancy_kappa`,
  `--voxel`, `--stratify`, `--strata_voxel`) remain available for ablations.
- **`recover_model.py`** is a training-free recovery pass: it renders a small
  set of views of the original and pruned models, finds alpha-deficit holes,
  projects the deleted reserve into them, and re-adds the highest-gain donors
  (default `--recover_growth 0.03`; `--recover_budget swap` keeps the count
  fixed).  No gradients or retraining are used.
- **`diagnose_holes.py`** reports per-class alpha-deficit / coverage-ratio
  diagnostics against the original model.
- The experiment harness exposes neutral run IDs with a scene `tag`:
  `COVERAGE_RUNS` / `RECOVER_RUNS` in `experiments/runs.py`; the scene data
  lives in the `SCENES` registry.

---

## 7. Removed legacy alternatives

These were developed earlier and are **not** part of the paper method. They were
removed to keep one code path:

- GroundingDINO / SAM2 / caption front-end, SAM2 automatic labelling, and
  per-class instance fusion;
- TUM2TWIN reference-geometry label adapter and its labelling driver;
- instance-aware label adapters, target-instance/class protection (mode b);
- per-segment allocation; the global top-k allocation path and
  `budget.allocate()` (the budget is always per-class now);
- `eval_boundary.py` (duplicate of the band/interior path in
  `eval_worldsplat.py`);
- `normal_field`, `signed_distance`, `segment_area_perimeter`,
  `fill_void_nearest`, adapter `min_area`/`fill_void` post-processing;
- the `void_frac` and dense histogram fields of the vote bundle.

The paper's parameters and the explicit band/purity/budget/edge ablations are
sufficient for the study; no removed subsystem is needed to run an ablation.
