# Datasets — WorldSplat-Prune cross-dataset study

This page is the registry and preparation guide for the datasets used in the
WorldSplat-Prune experiments. The harness (`experiments/`) only ever sees a **dataset
directory** with a fixed layout; how the labels got there is adapter-specific.

## 1. Registry

**Primary benchmark** (GauU-Scene + UAVid):

| key | dataset path (under `$DATASET_ROOT`) | source | labels | adapter |
|---|---|---|---|---|
| `gauu` | `gauu/<scene>` (e.g. `gauu/upper_campus`) | **GauU-Scene** — real drone oblique urban; pre-trained CityGaussianV2 | SegFormer (UAVid) class-only maps | `composite` (class-only) |
| `uavid` | `uavid` | **UAVid** — real oblique-drone urban, 8 classes | GT semantic classes (segmenter **training** only) | n/a (training set) |

`$DATASET_ROOT` defaults to `$HOME_DIR/Dataset`.

**Roles.** `gauu/<scene>` is the benchmark: a frozen, pre-trained CityGaussianV2
asset pruned by the operator (we do **not** train it). Its per-view **class-only**
labels come from `uavid` — a SegFormer semantic segmenter trained on the UAVid
dataset (8 urban classes) and adapted to GauU; the maps are written as a
**class-only composite** (`class_id * 10000 + 1`) so the pipeline runs with
`--label_adapter composite`. `uavid` is a **training** set, not an eval scene.
Any scene is run by pointing a run at it (`run_by_id("base_30k", dataset=…)` or
CLI `--dataset`); no manifest edit is needed.

Scenes currently ingested:
- `gauu/upper_campus` — first end-to-end row; `gauu/smbu`, `gauu/lfls` next.

## 2. Required on-disk layout

```
<DATASET_ROOT>/<dataset>/
  images/                     # RGB frames
  sparse/0/                   # COLMAP model, PINHOLE / SIMPLE_PINHOLE camera
  semantic_composite/         # class-only maps (adapter: composite)
  depths/                     # OPTIONAL per-view depth for the edge term
```

`semantic_composite` holds the SegFormer class-only ids
(`class_id * 10000 + 1`). A scene may have none: the store fails to build and
metrics fall back to global PSNR/SSIM/LPIPS only (boundary/interior columns
blank). `depths` is optional; the edge term otherwise uses rendered depth.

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
           ─► fine-tune on pseudo-labelled GauU   (self-training)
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
- **Adaptation.** Pseudo-label GauU with the UAVid model, filter by
  cross-view / 3D consistency (lift class votes to COLMAP points → majority →
  reproject), fine-tune, re-infer. Keep a small **hand-labelled held-out** GauU set
  for the honest transfer number (not used for adaptation).
- **No instance machinery** — class-only ⇒ `instance = 1`.

> **Code.** `worldsplat_prune.prep.train_uavid_segformer` (mmseg config, training,
> and the pseudo-label filter `filter_pseudo_labels`) plus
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
seam-continuity check. Default: untiled when it fits.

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
  satisfied and the pseudo-label vote has 3-D anchors (`--max_points N` subsamples).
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

## 4. Preparing other COLMAP scenes (optional)

Any COLMAP scene with a PINHOLE camera can be used as a base model. HLOC is the
optional SfM front-end:

```bash
python -m worldsplat_prune.prep.hloc_sfm \
    --images "$HOME_DIR/raw/scene/images" \
    --out    "$DATASET_ROOT/scene" \
    --feature superpoint_aachen --matcher superglue \
    --pairs exhaustive            # or `--pairs sequential --window_size 20`
```

HLOC runs features/matching/reconstruction (default `SIMPLE_RADIAL`); the script
then **undistorts** (COLMAP `image_undistorter`, exactly what `convert.py` does)
into `<out>/images` + `<out>/sparse/0` with a PINHOLE camera. If your frames are
already rectified, add `--camera_model PINHOLE --no_undistort`.

### 4.1 Optional depth maps for the edge term

The geometry-edge term already works from the rasterizer's rendered inverse
depth. For a stronger, independent signal, provide per-view depth:

```
<DATASET_DIR>/depths/<stem>.npy     # float32 [H,W], camera-space z, 0 = invalid
```

and pass `--depth_dir <DATASET_DIR>/depths`. LiDAR/GT depth can be rasterised to
the camera views; the threshold is relative, so raw units (metres, scene units)
are fine. The precedence is `--depth_dir` > adapter `load_depth` > rendered
depth. Under `--visibility project` with no depth source, the edge term is
disabled.

## 5. Label-adapter contract

Every adapter produces the canonical per-view map `L_v : int32 [H,W]`, `0 == void`;
the vote/operator never knows the source.

- **Composite** (`composite`, default): class-only maps written by the
  SegFormer front-end, `id = class_id * 10000 + 1`. Stored as int32 `.npy`
  (composite ids exceed the 16-bit PNG range); integer image maps are accepted
  for small labelings.
- Other adapters can be added to `worldsplat_prune/datasets/__init__.py`
  without touching `vote.py` or `prune.py`; the base hook `load_depth` is
  optional.

Related flags: `--label_adapter composite`, `--label_dir <dir>` (override the
label directory), `--depth_dir <dir>`.

## 6. Running

```bash
# one dataset family
python -m experiments.runs --run base_30k
python -m experiments.metrics --run-id base_30k

# replay an existing arm on another scene without editing the manifest
python -m experiments.runs --run base_30k --dataset room_0/Sequence_1
```

All arms share the `--eval` (llffhold=8) split and 30k iterations, so rows are
comparable across datasets.

## 7. Caveats / risks

- **Label noise.** SegFormer maps are pseudo-labels; a single bad frame can
  pollute that view's band/interior metrics. Spot-check with §3.4 before trusting
  pruning numbers.
- **Resolution.** Training auto-resizes to <=1600 px width; labels are resized
  nearest-neighbour to the camera resolution in `SemanticStore`, so no manual
  label resize is needed.
- **Scale gap.** UAVid (~50 m) vs GauU (~120-150 m); train the segmenter with
  scale augmentation and adaptation.
- **Depth source.** Rendered depth is always available with `--visibility
  render`; LiDAR/GT depth via `--depth_dir` is stronger but optional.
