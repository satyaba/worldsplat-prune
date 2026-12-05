# Datasets — WorldSplat-Prune cross-dataset study

This page is the registry and preparation guide for the datasets used in the
WorldSplat-Prune experiments. The harness (`experiments/`) only ever sees a **dataset
directory** with a fixed layout; how the labels got there is adapter-specific.

## 1. Registry

**Primary benchmark** (GauU-Scene + UAVid) first, then the fallback / context scenes:

| key | dataset path (under `$DATASET_ROOT`) | source | labels | adapter |
|---|---|---|---|---|
| `gauu` | `gauu/<scene>` (e.g. `gauu/upper_campus`) | **GauU-Scene** — real drone oblique urban; pre-trained CityGaussianV2 | SegFormer (UAVid) class-only maps | `composite` (class-only) |
| `uavid` | `uavid` | **UAVid** — real oblique-drone urban, 8 classes | GT semantic classes (segmenter **training** only) | n/a (training set) |
| `office0` | `office_0/Sequence_1` | Replica | GT class labels | `replica` |
| `garden`  | `mipnerf360/garden`   | Mip-NeRF 360 | SAM2 instance pseudo-labels | `sam2` |
| `bicycle` | `mipnerf360/bicycle`  | Mip-NeRF 360 | SAM2 instance pseudo-labels | `sam2` |
| `tum2twin` | `tum2twin/uas_campus` | TUM2TWIN | reference geometry (LoD/LiDAR/ALS) | `reference` |

`$DATASET_ROOT` defaults to `$HOME_DIR/Dataset`.

**Roles.** `gauu/<scene>` is the **primary** benchmark: a frozen, pre-trained
CityGaussianV2 asset pruned by the operator (we do **not** train it). Its per-view
**class-only** labels come from `uavid` — a SegFormer semantic segmenter trained on
the UAVid dataset (8 urban classes) and adapted to GauU; the maps are written as a
**class-only composite** (`class_id * 10000 + 1`) so the pipeline runs with
`--label_adapter composite` unchanged (§5, spec §2.2). `uavid` is a **training**
set, not an eval scene. The TUM2TWIN / Replica / Mip-NeRF 360 entries are
**fallbacks / ablations** (context): `tum2twin` uses the reference-geometry adapter,
`garden`/`bicycle`/`office0` the 2D routes. Any scenario is run by pointing a run at
the scene (`run_by_id("base_30k", dataset=…)` or CLI `--dataset`); no manifest edit
is needed.

Scenes currently ingested:
- `gauu/upper_campus` — first end-to-end row; `gauu/smbu`, `gauu/lfls` next.

## 2. Required on-disk layout

```
<DATASET_ROOT>/<dataset>/
  images/                     # RGB frames (Replica: rgb_<N>.png)
  sparse/0/                   # COLMAP model, PINHOLE / SIMPLE_PINHOLE camera
  semantic_class/             # OPTIONAL — GT class labels   (adapter: replica)
  semantic_instance/          # OPTIONAL — instance labels    (adapter: sam2)
  semantic_composite/         # OPTIONAL — (class,instance) or class-only maps (adapter: composite)
  semantic_reference/         # OPTIONAL — reference-geometry maps (adapter: reference)
```

`semantic_class` wins for Replica; `semantic_instance` is the SAM2 target.
`semantic_composite` holds the front-end maps — a composite `(class, instance)` id
or, on the **primary GauU path**, a **class-only** id (`class_id * 10000 + 1`). A
scene may have none: WorldSplat-Prune then fail to build a store, and metrics fall
back to global PSNR/SSIM/LPIPS only (boundary/interior columns blank).

> **PINHOLE is mandatory.** `scene/dataset_readers.py` asserts a
> `PINHOLE`/`SIMPLE_PINHOLE` camera, and the rasterizer assumes an undistorted
> pinhole. SfM that leaves radial distortion must be undistorted (see §4).

## 3. Preparing the primary benchmark — GauU-Scene + UAVid

The primary path is a **frozen, pre-trained CityGaussianV2** asset on a GauU
scene, with **class-only** labels from a UAVid-trained SegFormer segmenter. We do
**not** train 3DGS.

### 3.1 GauU-Scene → Inria model dir

GauU data (COLMAP poses + images + aligned LiDAR) comes from the official site
(license: sign + email) or the CityGaussianV2 processed release. The pre-trained
checkpoint (HF `TeslaYang123/CityGaussianV2`, e.g. `UPPER_CAMPUS.zip`) is a
**gs-lightning run**: the CityGaussian `main` branch (= **V2**) is rebased on
**Gaussian Lightning v0.10.1**, so the zip is a Lightning `.ckpt` + `config.yaml`,
not an Inria PLY. Convert it into the model-dir layout the operator/eval expect:

```
<DATASET_ROOT>/gauu/<scene>/
  images/                       # GauU RGB (downsampled, factor ~3.4)
  sparse/0/                     # COLMAP (cameras.bin/images.bin/points3D.bin), PINHOLE
  point_cloud/iteration_<N>/point_cloud.ply
  cameras.json                  # from the loader, --eval (llffhold=8) split
  input.ply
  cfg_args
  lidar/reference.ply           # aligned LiDAR point cloud (geometric GT / prior)
```

Steps (mirrors the TUM2TWIN `ckpt2ply` export):

1. **Downsample** images: `python utils/image_downsample.py <scene>/images --factor 3.4175`.
2. **Checkpoint → PLY**: convert with the gs-lightning / CityGaussian
   `utils/ckpt2ply.py` — `python utils/ckpt2ply.py outputs/<exp>` — which writes
   `point_cloud/iteration_<N>/point_cloud.ply` in *vanilla 3DGS* format.
3. **cameras.json + input.ply**: from the repo's COLMAP loader
   (`scene.dataset_readers.sceneLoadTypeCallbacks["Colmap"](..., eval=True)`, as in
   the TUM2TWIN notebook).
4. **cfg_args**: an eval-able Namespace (`sh_degree`, `source_path` = the GauU
   scene, `images="images"`, `eval=True`, …).
5. **LiDAR**: keep `lidar/reference.ply` for the geometry-edge term (spec §4.1) and the
   LiDAR-geometric metrics.

> **PINHOLE.** GauU ships COLMAP; ensure the camera model is PINHOLE (drone imagery
> is rectified — no radial distortion). Otherwise undistort via `convert.py`.

> **2DGS caveat.** CityGaussianV2 is built on **2D Gaussian Splatting** (surfels):
> the released GauU V2 checkpoints use the **2DGS** model (`configs/citygsv2_*.yaml`;
> vanilla 3DGS is `configs/citygs_*.yaml`). `ckpt2ply.py` targets vanilla-3DGS
> format, but a 2DGS source may still export 2D primitives. **Verify the PLY
> carries `scale_0..2`, `rot_0..3`, `f_dc_*`** so this repo's Inria
> loader / stock rasterizer can read and render it; otherwise export a 3DGS
> variant, or adapt the loader/renderer for 2DGS. (The operator itself is
> geometry-agnostic — `prune.py` only reads opacity + scales.)

> **Code.** `worldsplat_prune.prep.ingest_gauu` (torch-free; unit-tested in
> `tests/test_ingest_gauu.py`) assembles the model dir — downsample, PLY copy,
> `cameras.json`/`input.ply`/`cfg_args`, LiDAR. Drive it end-to-end from
> `Ingest_GauU.ipynb`:
>
> ```bash
> python -m worldsplat_prune.prep.ingest_gauu \
>     --scene_dir "$DATASET_ROOT/gauu/upper_campus" \
>     --model_dir "$HOME_DIR/output/gauu_upper_campus" \
>     --src_point_cloud /path/to/ckpt2ply/point_cloud \
>     --lidar "$DATASET_ROOT/gauu/upper_campus/lidar/reference.ply"
> ```

### 3.2 UAVid SegFormer → class-only composite maps

Train a SegFormer semantic segmenter on **UAVid** (8 classes: building, road, tree,
low vegetation, static car, moving car, human, clutter), adapt to GauU, then infer:

```
UAVid (GT) ─► train SegFormer (mmsegmentation)
           ─► fine-tune on pseudo-labelled GauU   (self-training, [D31])
           ─► infer on GauU images ─► per-view class map (1..8, 0 = void)
           ─► write <DATASET_ROOT>/gauu/<scene>/semantic_composite/<stem>.npy
              as a class-only composite id  class_id * 10000 + 1
```

Then run the harness with `--label_adapter composite` unchanged (class-only).

- **Toolchain.** Train with mmsegmentation + the pure-Python **mmcv-lite**
  (`mmcv-lite==2.2.0`). The compiled `mmcv` wheels are linked against a specific
  torch ABI and break on Colab's newer torch (`undefined symbol` in
  `mmcv._ext`), and SegFormer needs no custom ops; the notebook stubs
  `mmcv._ext` so the pure-Python op wrappers still import. The base is a full
  SegFormer config (e.g. `configs/segformer/segformer_mit-{b0,b5}_…`; there is no
  `_base_/models/segformer_mit-b5.py`); the notebook defaults to **MiT-B0** for
  speed and can swap to b5 via `MMSEG_BASE`.
- **Speed.** The notebook trains with **AMP** (`--amp`) and pre-downscales UAVid
  once (`prepare_uavid_labels(..., resize_long_side=1024)`), so the dataloader
  does not decode full 4K frames every iteration. Labels are resized
  nearest-neighbour; images bicubic.
- **Data prep.** `prepare_uavid_labels` normalises the official release
  (`Train/<seq>/Images` + `Train/<seq>/Labels`, or `uavid_train`/`uavid_val`;
  matched case-insensitively) into `images/{train,val}` +
  `annotations/{train,val}` and converts the 3-channel RGB labels to the repo's
  class ids (1..8, `0 == void`); the config then trains with
  `reduce_zero_label=True` (mmseg sees 0..7).
- **Scale gap.** UAVid ~50 m vs GauU ~120–150 m; train with scale augmentation.
- **Id offset.** mmseg's `pred_sem_seg` is 0-based (0..7); the front-end shifts
  it to the repo's 1..8 ids before encoding, so building (class 1) is never
  mistaken for void.
- **Adaptation [D31].** Pseudo-label GauU with the UAVid model, filter by
  cross-view / 3D consistency (lift class votes to COLMAP points → majority →
  reproject), fine-tune, re-infer. Keep a small **hand-labelled held-out** GauU set
  for the honest transfer number (not used for adaptation).
- **No instance machinery** — class-only ⇒ `instance = 1`.

> **Code.** `worldsplat_prune.prep.train_uavid_segformer` (mmseg config, training,
> and the [D31] pseudo-label filter `filter_pseudo_labels`) plus
> `worldsplat_prune.frontend.segformer` (inference → class-only composite writer;
> pure parts unit-tested in `tests/test_frontend_segformer.py`). Drive both from
> `Train_UAVid_SegFormer.ipynb`:
>
> ```bash
> # infer -> semantic_composite/<stem>.npy (class*10000+1)
> python -m worldsplat_prune.frontend.segformer \
>     --dataset_dir "$DATASET_ROOT/gauu/upper_campus" \
>     --config work_dirs/uavid_segformer/uavid_segformer.py \
>     --checkpoint work_dirs/uavid_segformer/iter_40000.pth --device cuda
> ```

### 3.3 Tiling (each scene ~1 km²)

If a scene does not fit in one pass, split into a **fixed grid of tiles** (fixed
across arms), prune per tile, reassemble, and report per-tile + aggregate with a
seam-continuity check (spec [D22]). Default: untiled when it fits.

### 3.4 Verify alignment

```bash
python -m worldsplat_prune.verify_alignment \
    --dataset_dir "$DATASET_ROOT/gauu/upper_campus" --adapter composite
```

Overlays class boundaries on the RGB frames; check the predicted classes trace
real structure before trusting any pruning result.

### 3.5 Pretrained CityGaussian models (no COLMAP)

The CityGaussian checkpoints (e.g. `SciArt.zip` on `TeslaYang123/CityGaussian`)
ship **only** `<scene>/cameras.json` + `<scene>/point_cloud/iteration_*/point_cloud.ply`
— no images, no COLMAP and no `cfg_args`. `worldsplat_prune.prep.citygaussian`
rebuilds the missing pieces from what is there so `prune_model.py` can run:

```bash
# rebuild sparse/0 (cameras+images from cameras.json; points3D from the
# Gaussian centres) and a cfg_args stub, into the model dir
python -m worldsplat_prune.prep.citygaussian --mode all \
    --model_dir  "$MODEL/checkpoints/sciart_c9_r4" \
    --images_dir "$DATASET_ROOT/urbanscene3d/sciart/images" \
    --source_path "$MODEL/checkpoints/sciart_c9_r4"

# then the normal prune path against that dir
python prune_model.py -m "$MODEL/checkpoints/sciart_c9_r4" \
    --source_path "$MODEL/checkpoints/sciart_c9_r4" \
    --label_adapter composite --keep_frac 0.5
```

- **Cameras.** `camera_to_JSON` is invertible, so `cameras.json` →
  `sparse/0/{cameras,images}.txt` is lossless (a CPU test round-trips it through
  `scene_io.load_colmap_scene`).
- **Points.** The initial SfM cloud is unused once a trained model is loaded;
  `points3D.{txt,ply}` is rebuilt from the Gaussian centres so the loader is
  satisfied and the [D31] vote has 3-D anchors (`--max_points N` subsamples).
- **cfg_args.** `get_combined_args` reads `cfg_args`; the zips have none, so a
  stub is written (and the reader now tolerates its absence).
- **Raw-image naming.** CityGaussian's SciArt `cameras.json` uses MegaNeRF
  **PixSfM stems** (`000000`…) on **undistorted** images, so the raw
  `6h00001.JPG` names do **not** match. `stage_pixsfm_images` (option A) reads
  the MegaNeRF `sci-art-pixsfm.tgz` (`mappings.txt` + `{train,val}/metadata/*.pt`),
  undistorts each raw photo and writes it under the exact `cameras.json`
  `img_name`.
- **No raw-photo match? Render (option B).** If the raw photos are a different
  packaging (0 basename overlap with `mappings.txt`), `render_dataset_views`
  renders every `cameras.json` view from the pretrained checkpoint and writes
  them as the dataset images (names match exactly, no undistortion), then
  `build_sparse_from_cameras_json(..., image_suffix=".jpg", resolution=k)`. This
  is what `SciArt_CityGaussian_Prepare.ipynb` does. Large scenes OOM at full
  resolution: pass the same `resolution=k` to render and to the sparse builder
  (it scales the intrinsics too), and use `view_range` + `skip_existing` to chunk
  across sessions. `render_dataset_views(..., backend="gsplat")` swaps the
  Graphdeco rasterizer for nerfstudio-project `gsplat` (lighter forward pass).
- **Verify the raw images before trusting labels.** `check` is cheap and
  CPU-only; `verify` renders each camera from the model and compares to the raw
  image — a high PSNR/SSIM means the filename↔pose pairing is right, a low one
  means it is not:

```bash
python -m worldsplat_prune.prep.citygaussian --mode check \
    --model_dir <model> --images_dir <images>      # existence + aspect ratio
python -m worldsplat_prune.prep.citygaussian --mode verify \
    --model_dir <model> --images_dir <images>      # render vs raw (needs CUDA)
```

## 4. Preparing `garden` / `bicycle` (Mip-NeRF 360, no GT segmentation)

End-to-end via `Prepare_Datasets.ipynb`; the two scripts it calls are:

### 4.1 SfM with HLOC → 3DGS-ready COLMAP

```bash
python -m worldsplat_prune.prep.hloc_sfm \
    --images "$HOME_DIR/raw/mipnerf360/garden/images" \
    --out    "$DATASET_ROOT/mipnerf360/garden" \
    --feature superpoint_aachen --matcher superglue \
    --pairs exhaustive            # or `--pairs sequential --window_size 20`
```

HLOC runs features/matching/reconstruction (default `SIMPLE_RADIAL`); the script
then **undistorts** (COLMAP `image_undistorter`, exactly what the repo's
`convert.py` does) into `<out>/images` + `<out>/sparse/0` with a PINHOLE camera.
If your frames are already rectified, add `--camera_model PINHOLE --no_undistort`.

### 4.2 SAM2 instance pseudo-labels

SAM2 is **class-agnostic**, so ids are *instances*, not classes — see §5.

```bash
python -m worldsplat_prune.segment_sam2 \
    --dataset_dir "$DATASET_ROOT/mipnerf360/garden" \
    --sam2_ckpt   "$HOME_DIR/checkpoints/sam2.1_hiera_large.pt" \
    --sam2_cfg    configs/sam2.1/sam2.1_hiera_l.yaml \
    --min_area 100
```

Writes `<dataset>/semantic_instance/<stem>.png` (uint16 ids, `0 == void`). Masks
are composed greedily by predicted-IoU + stability (higher score wins overlaps),
tiny masks are dropped, and uncovered pixels are nearest-filled so they do not
masquerade as boundaries. More masks/frame → pass a smaller `--min_area`; too
slow → `--resize_long_side 1024`.

### 4.3 Verify alignment

```bash
python -m worldsplat_prune.verify_alignment \
    --dataset_dir "$DATASET_ROOT/mipnerf360/garden" --adapter sam2
```

Overlays segment boundaries (red) on the RGB frames under `worldsplat_align_check/`;
check that the edges trace real object/region boundaries before training.

### 4.4 Consistent instances (minimal fusion)

Raw SAM2 ids restart every frame, so the same object gets different ids per view.
The post-hoc vote pass transfers one instance id per Gaussian and needs a
**single id per 3D object across views**. `worldsplat_prune.prep.fuse_instances`
produces that, training-free,
from posed RGB + COLMAP (**no depth, no classifier**):

```bash
python -m worldsplat_prune.prep.fuse_instances \
    --dataset_dir "$DATASET_ROOT/mipnerf360/garden" \
    --labels_dir  semantic_instance          # raw SAM2 maps (input)
    --out_dir     semantic_instance_fused    # consistent maps (output)
    --min_shared_points 2 --min_views 2 [--color_sim 0.5]
```

Then point WorldSplat-Prune at the fused maps:

```bash
# train/eval with the fused labels
--label_adapter sam2 --label_dir semantic_instance_fused
```

Algorithm (a stripped MaskClustering / SAMPro3D): lift each mask to 3D by keeping
COLMAP points that project onto it → merge masks whose **3D point sets overlap**
enough (`--metric jaccard|overlap` with `--min_score`, plus an optional
`--color_sim` gate) → clusters seen in ≥ `--min_views` frames become global
instances, the rest fall to void (B never budgets id 0). Output is per-view
`semantic_instance_fused/<stem>.png` plus `point_labels.npy` (per-COLMAP-point ids)
and `fusion_summary.json`.

> **Association choice matters.** The default is **overlap** (`--metric jaccard`),
> *not* the old shared-point-count rule (`--metric shared`). The shared rule
> single-links through hub points and collapses a whole scene into one instance —
> watch for the `[fuse] WARNING: only one instance …` line. If a scene still
> over-merges, lower `--min_score` won't help; instead re-label with
> `segment_sam2 --no_fill_void` (don't tile the background) and/or raise
> `--min_score`. `fusion_summary.json` reports `instances`, `largest_instance_frac`
> and size percentiles — `instances == 1` or `largest_instance_frac > 0.6` means
> the labeling is degenerate and pruning numbers are not meaningful.

**Ingesting off-the-shelf methods.** MaskClustering/SAMPro3D emit *per-point-cloud*
labels. `worldsplat_prune.prep.scene_io.splat_point_labels_to_views(scene, labels, out_dir)`
rasterises those into the same per-view `semantic_instance/` interface, so the
4-way comparison (no-fusion / minimal fusion / MaskClustering / SAMPro3D) all land
in the identical WorldSplat-Prune input format.

### 4.5 Instance-segmentation metric comparison (only with a grounding dataset)

The Mip-NeRF 360 scenes have **no ground-truth instances**, so the fusion cannot
be ranked against GT there. When a scene *with* GT per-view instance maps is
available (e.g. the full Replica release), score the labelings against it — every
method is lifted to the *same* COLMAP points and the *same* GT, so it is
apples-to-apples:

```bash
python -m worldsplat_prune.prep.eval_instances --dataset_dir "$DATASET_ROOT/room_0/Sequence_1" \
    --gt semantic_instance_gt \
    --method fused=semantic_instance_fused \
    --method raw=semantic_instance:first \
    --method maskclustering=/path/to/mc_point_labels.npy
```

- The GT is built once by lifting per-view `semantic_instance` maps onto the
  COLMAP points (majority vote) — or pass a real 3D GT with `--gt_npy`. The scene
  must ship GT instance maps (the standard Replica release does; some trimmed
  copies, e.g. `office_0` here, do not).
- Method inputs are either a production `point_labels.npy` (our fusion,
  SAMPro3D, MaskClustering, ...) or a per-view dir (`:first` reproduces the raw
  first-wins case, `:majority` is the default).
- Reports **AP25 / AP50 / mAP**, matched **mIoU** (at AP50) and **coverage**;
  predictions are ranked by mask size (no confidence scores are available
  zero-shot). `--iou`, `--min_area` and `--json_out` are available.

**Without a grounding dataset** (the Mip-NeRF 360-only plan) the fusion is treated
as *infrastructure*, not a benchmarked contribution, and the study leans on the
GT-free signals: the **partition-movement diagnostic** (Jaccard/TV between the
semantic and geometry-only kept sets — if the partition barely moves the *set*,
the arm is inert regardless of score quality), instance **consistency** stats in
`fusion_summary.json` (instances, support histogram), and the downstream render
metrics (PSNR/SSIM/LPIPS, band/interior, Gaussian count) against the raw and
geometry-only controls.

**GT caveat.** Replica's instance labels are per *view*; lifting them onto the SfM
points is a proxy for true 3D GT. It is consistent across all methods and is the
standard substrate for zero-shot 3D-instance evaluation when only 2D GT exists,
but absolute numbers should be read as comparative, not as a leaderboard.

### 4.6 Per-class fusion → composite maps (prompt-driven front-end)

The prompt-driven front-end (§2.2) labels **per class**: one per-frame instance-map
directory per phrase (SAM2 box-prompted). Fusing each class independently keeps
association from ever crossing classes, and the per-class instance ids are then
composed into the canonical **composite** id `class_id * 10000 + instance_id`:

```python
from worldsplat_prune.prep.fuse_instances import fuse_instances_per_class

summary = fuse_instances_per_class(
    dataset, {"chair": "sem_chair", "table": "sem_table"},
    metric="jaccard", min_score=0.25, min_views=2)
```

Writes `<dataset>/semantic_composite/<stem>.npy` (int32 composite maps),
`composite_point_labels.npy`, and `semantic_instance_fused/class_<cid>/` per-class
fused maps. Point the harness at the composite maps:

```bash
--label_adapter composite        # alias: grounded_sam2
```

### 4.7 Prompt-driven front-end (Grounded-SAM-2)

For a scene whose labels come from the open-vocabulary front-end (§2.2) rather
than SAM2 AMG, seed a phrase list, then detect → box-prompt SAM2 → per-class fuse
→ compose, in one driver:

```bash
# 1. seed phrases from frame captions (optional; curate the file by hand)
python -m worldsplat_prune.frontend.caption \
    --dataset_dir "$DATASET_ROOT/mipnerf360/garden" --out phrases_seed.txt --n 16

# 2. detect -> SAM2 box-prompt -> per-class fusion -> composite maps
python -m worldsplat_prune.prep.build_semantic_maps \
    --dataset_dir "$DATASET_ROOT/mipnerf360/garden" \
    --phrases phrases.txt \
    --sam2_ckpt "$HOME_DIR/checkpoints/sam2.1_hiera_large.pt"
```

Stages are skippable (`--skip_detect` reuses `detections.json`, `--detect_only`
stops before SAM2), and the intermediates (`detections.json`,
`semantic_instance_<class>/`, `semantic_instance_fused/`) are kept for
inspection. Detector and masking have their own CLIs
(`worldsplat_prune.frontend.grounding`, `worldsplat_prune.frontend.sam2_box`).
**Validate the predicted classes against Replica GT before trusting any pruning
result** (spec §8):

```bash
python -m worldsplat_prune.prep.eval_instances --dataset_dir <replica_scene> \
    --class_gt semantic_class --level class \
    --method frontend=semantic_composite
```

`eval_instances` also takes `--level {composite,class,instance}` to score a
chosen slice of a composite map (instance AP on the instance half, class accuracy
against class GT).

## 5. Label-adapter contract (why instance-only is enough)

Every adapter produces the canonical per-view map `L_v : int32 [H,W]`, `0 == void`;
the rest of WorldSplat-Prune never knows the source. See `docs/worldsplat_prune_spec.md` §2.

- **Replica** (`replica`): GT **class** labels remapped to `1..K` (this copy has
  no `semantic_instance/`, so a segment degenerates to a class).
- **SAM2** (`sam2` / `instance_dir`): per-frame **instance** ids. Unlike Replica
  classes these are *not* consistent across views — which is fine for the
  boundary geometry (`dt`/normals) that `SemanticStore` derives from `L_v`, but
  cross-view instance identity (the vote pass, target protection) needs the fused
  maps from `worldsplat_prune.prep.fuse_instances`.
- **Composite** (`composite` / `grounded_sam2`): the front-end's per-object,
  class-tagged maps — `id = class_id * 10000 + instance_id` (§4.6). Stored as
  int32 `.npy` (composite ids exceed the 16-bit PNG range); the adapter also reads
  integer image maps.

Related flags: `--label_adapter {replica,sam2,instance_dir,composite,grounded_sam2}`,
`--label_dir <dir>` (override the label directory),
`--min_seg_area N` (drop segments smaller than N px).

## 6. Running

```bash
# one dataset family
python -m experiments.runs --run garden_b10_30k
python -m experiments.metrics --run-id garden_b10_30k

# replay an existing arm on another scene without editing the manifest
python -m experiments.runs --run base_30k --dataset room_0/Sequence_1
```

All arms share the `--eval` (llffhold=8) split and 30k iterations, so rows are
comparable across datasets. **Caveat:** seed variance is ±0.1–0.2 dB PSNR
(see `docs/worldsplat_prune_spec.md` §3) — repeat before claiming a per-dataset delta.

## 7. Caveats / risks

- **Label noise.** SAM2 masks are not GT; a single bad frame pollutes that
  view's band/interior metrics. Spot-check with §4.3, and consider
  `--min_seg_area` to suppress speckle.
- **Instance inconsistency across views.** Per-view ids are fine for class-level
  use, but cross-view instance identity needs the fused maps
  (`worldsplat_prune.prep.fuse_instances`).
- **Resolution.** Training auto-resizes to ≤1600 px width; labels are resized
  nearest-neighbour to the camera resolution in `SemanticStore`, so no manual
  label resize is needed.
