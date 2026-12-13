# COLMAP → gsplat base-model training — agent handoff

Status: **open work**. Owner: any agent picking this up.
Context docs: [`../worldsplat_prune_spec.md`](../worldsplat_prune_spec.md),
[`../datasets.md`](../datasets.md), [`gauu_uavid_implementation.md`](gauu_uavid_implementation.md).
Scope: turn a **plain COLMAP scene** (`images/` + `sparse/0/`, PINHOLE) into a frozen
Inria/GRAPHDECO model dir the pruning + eval tooling read, using **gsplat's standalone
trainer** (`examples/simple_trainer.py`). First instance: **TUM2TWIN UAS campus**.
Explicitly **out of scope**: any SfM / point-cloud generation, and every
dataset-specific extra (LiDAR / ALS / CityGML / LoD / reference geometry / depth
regularisation). Those are deliberately excluded so the workflow transfers to any
urban dataset.

Driver notebook: [`Train_Colmap_gsplat.ipynb`](../../Train_Colmap_gsplat.ipynb).

---

## 0. Why this exists

WorldSplat-Prune is **post-reconstruction**: it prunes a *frozen* 3DGS asset. The
prior base-model runs ([`Train_TUM2TWIN.ipynb`](../../Train_TUM2TWIN.ipynb),
[`SciArt_CityGaussian_Prepare.ipynb`](../../SciArt_CityGaussian_Prepare.ipynb)) used
**gaussian-splatting-lightning** (gs-lightning) and produced disappointing scenes.
This task replaces the trainer with **nerfstudio-project `gsplat`**, which:

- reproduces Inria 3DGS exactly (PSNR/SSIM/LPIPS) with **up to ~4× less training
  memory** — because it does **not** preload the whole image set onto the GPU
  (Inria's `Camera` loader does, which is why large scenes OOM there);
- emits a **vanilla-3DGS PLY** (`scale_0..2`, `rot_0..3`, `f_dc_*`) — **no 2DGS
  surfel caveat** (spec Risk 10);
- runs in **Colab's base Python** — no py3.9/cu118 conda environment, no
  `ckpt2ply`.

The ~4× figure is gsplat vs Inria on Mip-NeRF 360 (`docs.gsplat.studio`). It is
**not** a claim about gs-lightning. The reason to switch is *robustness + the
3DGS-format export + one less environment*.

---

## 1. The one contract (what makes it transferable)

Everything downstream sees exactly one shape, and nothing dataset-specific:

```
<SCENE_DIR>/
  images/                      # real photos, undistorted, PINHOLE
  sparse/0/
    cameras.bin  images.bin  points3D.bin
```

If a dataset can produce those two folders, this pipeline works. TUM2TWIN produces
them from its Pix4D **OPF** archive (`opf2colmap` → `colmap model_converter` →
`colmap image_undistorter`) — **no SfM**. GauU-Scene, UrbanScene3D (+ PixSfM poses),
MatrixCity and Mill19 ship them directly. The **only** TUM2TWIN material used is
those two folders.

> **`points3D.bin` is required** — gsplat initialises Gaussians from it
> (`--init_type sfm`). "Skip point-cloud generation" means *skip SfM*: the OPF /
> COLMAP reconstruction already supplies the sparse cloud. An empty `points3D`
> would force random init and a bad scene.

---

## 2. Where the TUM2TWIN COLMAP comes from (reuse, no SfM)

Already implemented in [`Train_TUM2TWIN.ipynb`](../../Train_TUM2TWIN.ipynb) §3–5:

```
UAS_Images.zip ─► images
opf.zip        ─► opf2colmap ─► cameras.txt/images.txt/points3D.txt (FULL_OPENCV)
               ─► colmap model_converter  -> sparse_bin (BIN)
               ─► colmap image_undistorter -> images/ + sparse/0/ (PINHOLE)
```

Result, staged on Drive: `$DATASET_ROOT/tum2twin/uas_campus/{images,sparse/0}`.
~1,179 images, native ~4K. **No SfM step runs.**

---

## 3. Current state (verified)

| Item | Status | Evidence |
|---|---|---|
| TUM2TWIN OPF → COLMAP (PINHOLE) | ✅ | `Train_TUM2TWIN.ipynb` §4–5 (`opf2colmap`, `model_converter`, `image_undistorter`) |
| gsplat standalone trainer available | ✅ | `examples/simple_trainer.py` (`default` / `mcmc`), `--data_dir`, `--data_factor`, `--save_ply` |
| gsplat reads a COLMAP scene | ✅ | `datasets/colmap.py` `Parser(data_dir, factor, normalize, test_every, load_exposure)` |
| Inria model-dir export (from gsplat) | ❌ | notebook §7 (mirrors `Train_TUM2TWIN.ipynb` §9, sourced from the gsplat PLY) |
| Generic scene contract (images + sparse/0) | ✅ (by construction) | this doc §1 |

---

## 4. Interfaces you must respect

### 4.1 Freeze the world frame

gsplat's `Parser` **normalizes the scene by default**
(`normalize_world_space=True`). The exported PLY would then live in gsplat's
normalized frame and **not** match the `cameras.json` built from the COLMAP scene.
**Always pass `--normalize_world_space False`.** (Same reason the eval must use the
COLMAP scene as `--source_path`.)

### 4.2 Prunable PLY

gsplat writes `<result_dir>/ply/point_cloud_<step>.ply` **only if `--save_ply`** is
set. Enable it and pin `--ply_steps <max_steps>` so exactly the final model is
exported. The PLY is vanilla-3DGS (verify `scale_0..2`, `rot_0..3`, `f_dc_*`).

### 4.3 Model-dir layout (do not change)

```
<MODEL_DIR>/
  point_cloud/iteration_<step>/point_cloud.ply   # the gsplat PLY
  cameras.json                                   # repo loader, eval=True (llffhold=8)
  input.ply
  cfg_args
```

`cameras.json` / `input.ply` come from the COLMAP scene via the repo loader
(`scene.dataset_readers.sceneLoadTypeCallbacks["Colmap"](..., eval=True)` +
`utils.camera_utils.camera_to_JSON`) — exactly as `Train_TUM2TWIN.ipynb` §9.

### 4.4 Evaluation backend

Use `eval_worldsplat.py --backend gsplat`. This avoids building the Inria
`diff-gaussian-rasterization` extension.

### 4.5 `simple_knn` is still required (import chain)

Training with gsplat needs **no** `simple_knn`. But the **export + eval** path
imports the repo's `scene` package, and `scene/gaussian_model.py:22` does
`from simple_knn._C import distCUDA2` at module top; both `scene/__init__.py`
and `scene/dataset_readers.py` pull `gaussian_model` in. So `simple_knn` must be
built or those imports raise. Build `submodules/simple-knn` with
`--no-build-isolation` and the **same CUDA alignment as gsplat**; on CUDA ≥ 12.4
/ C++20 set `NVCC_PREPEND_FLAGS='-include cstdint'`. Only `simple-knn` is
needed — not `diff-gaussian-rasterization` (eval uses `--backend gsplat`).

---

## 5. GPU sizing (hypothetical, per `--data_factor`)

Assumptions: ~1,179 images at native ~4K (≈4096×3072), `default` (DefaultStrategy),
`sh_degree 3`. **gsplat keeps images off the GPU** — decoded per step, or, with
`--cache_images`, decoded once into **host RAM**. So VRAM ≈ #Gaussians + Adam +
rasteriser; the image set is a *RAM/time* knob, not a VRAM one.

Per-Gaussian training footprint ≈ 1 KB (params ~236 B + Adam ~472 B + grads +
densify state). A campus converges to ~2–5 M Gaussians depending on factor.

| `--data_factor` | px/img | host RAM w/ `--cache_images` | #GS (typ.) | VRAM (typ.) | Colab GPU |
|---|---|---|---|---|---|
| **4** | ~1.0–1.5 K | ~3–5 GB | 2–4 M | ~6–12 GB | **T4 16 GB** ok · **L4 24 GB** comfortable · **A100 40 GB** fast |
| **2** | ~2–3 K | ~12–22 GB (High-RAM) | 3–6 M | ~8–16 GB | **L4 24 GB** ok · **A100 40 GB** recommended · T4 16 GB tight |
| **1** | 4 K | ~45 GB+ (High-RAM) | 5–9 M | ~12–20 GB | **A100 40 GB** (High-RAM) · not T4 |

Notes:
- Standard Colab has ~12.7 GB RAM; **High-RAM** ~51 GB. `--cache_images` at factor
  2/1 needs High-RAM; otherwise drop it (slower per step, same VRAM).
- `mcmc` fixes the count at `--strategy.cap-max`, so VRAM ≈ that cap — size it from
  the #GS column.
- `--packed` / `--sparse_grad` trim memory a little, at some speed cost.
- **Time**: A100 fastest; a factor-4 30k run should finish well inside a 12 h Pro
  session even on T4. Factor 1 on T4 will not.

**Recommendation for the first TUM2TWIN run: L4 or A100, `--data_factor 4`.**

---

## 6. Tasks

### T1 — Verify the COLMAP scene
**Goal.** Confirm `images/` + `sparse/0/` exist, PINHOLE, `points3D` non-empty.
**Files.** notebook §3.
**Acceptance.** `colmap model_analyzer --path sparse/0` reports a PINHOLE camera;
image count > 0; `points3D.bin` > 1 MB. **Est.** ~0.1 day.

### T2 — gsplat smoke test
**Goal.** Lock down the exact CLI for the installed gsplat version.
**Files.** notebook §5 (`SMOKE=True`, 3 000 steps).
**Acceptance.** `results/.../ply/point_cloud_<step>.ply` is written and loadable;
val PSNR printed. **Est.** ~0.25 day.

### T3 — Full training run
**Goal.** 30 000-step `default` run at the chosen factor.
**Files.** notebook §5.
**Acceptance.** final PLY + ckpt on disk; `train/mem` and `train/num_GS` sane;
val PSNR/SSIM/LPIPS recorded. **Est.** hours (GPU-bound).

### T4 — Export → Inria model dir
**Goal.** Assemble `<MODEL_DIR>` (§4.3) from the gsplat PLY + COLMAP scene.
**Files.** notebook §7.
**Acceptance.** `prune_model.py -m <MODEL_DIR> --label_adapter composite --dry_run`
loads and reports `n_visible > 0`; `eval_worldsplat.py --backend gsplat -r 8`
scores it. **Est.** ~0.25 day.

### T5 — Labels + prune
**Goal.** UAVid SegFormer labels on the **real images**, then the prune arms.
**Files.** `Train_UAVid_SegFormer*.ipynb`, `Prune_SciArt.ipynb` (retargeted).
**Acceptance.** `semantic_composite/<stem>.npy` present; a prune report at
`--keep_frac 0.5`. **Est.** ~1 day.

---

## 7. Risks / caveats

1. **Normalized world frame** — set `--normalize_world_space False` (§4.1) or the
   PLY will not match `cameras.json`.
2. **`--save_ply` off by default** — no PLY, nothing to prune.
3. **Empty `points3D`** — forces random init; bad scene. Check T1.
4. **Resolution** — Inria eval preloads every image and OOMs at native res; use
   `-r 8` (or the gsplat backend). Training at factor 4 is the safe default.
5. **`--cache_images` is host RAM**, not VRAM; factor 2/1 wants High-RAM.
6. **Exposure / illumination drift** in aerial UAS sets — if blotchy, try a longer
   run / MCMC; exposure compensation is an *extra* we are not using here.
7. **Seed variance** ±0.1–0.2 dB PSNR — repeat before claiming a delta.
8. **gsplat flags move between versions** — T2 pins them via `--help`.
9. **Priorbad scene ≠ trainer** — validate at T2/T3 before blaming gsplat; a bad
   dataset (or a run trained on checkpoint renders) cannot be rescued by a trainer.
10. **gsplat source-build prerequisites** (all hit on Colab; the notebook handles
    them):
    - **GLM submodule** — gsplat vendors GLM at
      `gsplat/cuda/csrc/third_party/glm`; a `--depth 1` clone without
      `--recursive` leaves it empty and the build dies on
      `glm/gtc/type_ptr.hpp`. Run `git -C <gsplat> submodule update --init
      --recursive`.
    - **CUDA alignment** — torch `cu128` + system `nvcc` 13.0 is a major
      mismatch; point `CUDA_HOME` at a matching 12.8 toolkit.
    - **Editable build isolation** — gsplat's `setup.py` imports torch, so
      `pip install` must use `--no-build-isolation`.
    - **Arch / parallelism** — build only for the current GPU
      (`TORCH_CUDA_ARCH_LIST=8.9` on L4) with `MAX_JOBS=1`, else the compile can
      be killed silently ("No available output").

---

## 8. Out of scope / do not touch

- **No SfM / point-cloud generation** — use the dataset's existing COLMAP.
- **No dataset extras**: LiDAR, ALS, CityGML, LoD, reference geometry, depth reg,
  OPF-specific fields beyond the one-time COLMAP conversion.
- Do not change the operator / vote / metric interfaces
  (`docs/worldsplat_prune_spec.md` §4–5).

---

## 9. File map

| Concern | File |
|---|---|
| This handoff | `docs/tasks/colmap_gsplat_training.md` |
| Colab driver (generic) | `Train_Colmap_gsplat.ipynb` |
| TUM2TWIN OPF→COLMAP (reused) | `Train_TUM2TWIN.ipynb` §3–5 |
| Model-dir export pattern (reused) | `Train_TUM2TWIN.ipynb` §9 |
| Pruner driver | `prune_model.py` |
| Metric path | `eval_worldsplat.py` (`--backend gsplat`) |
| SegFormer front-end | `worldsplat_prune/frontend/segformer.py` |
