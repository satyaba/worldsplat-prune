"""UAVid SegFormer class-only front-end (T2, spec §2.2).

Infers per-view **class-only** maps with a SegFormer trained on **UAVid** (8
classes), adapted to GauU (self-training), and writes them as canonical **class-only
composite** ids ``class_id * 10_000 + 1`` (``0 == void``) under
``<dataset>/semantic_composite/<stem>.npy`` — so the existing
``--label_adapter composite`` path consumes them unchanged (**no new
adapter**, only ``instance_id = 1``).

Heavy deps (mmsegmentation / MMCV / torch) are imported **lazily**: the pure
writer (:func:`to_composite`, :func:`write_class_maps`) and the class table are
CPU-testable without them (``tests/test_frontend_segformer.py``).

    python -m worldsplat_prune.frontend.segformer \\
        --dataset_dir "$DATASET_ROOT/gauu/upper_campus" \\
        --config  work_dirs/uavid_segformer/uavid_segformer.py \\
        --checkpoint work_dirs/uavid_segformer/iter_40000.pth --device cuda

The training / pseudo-label adaptation half lives in
:mod:`worldsplat_prune.prep.train_uavid_segformer` (mmseg toolchain).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np
from PIL import Image

from ..datasets.composite import COMPOSITE_STRIDE, encode, write_composite_map
from ..semantic_utils import IMAGE_EXTS

# UAVid 8-class taxonomy (spec §2.2 / docs/datasets.md §3.2). Ids are 1..8,
# 0 == void; the order is the segmenter's label order and must stay stable.
UAVID_CLASSES: tuple = (
    "building", "road", "tree", "low vegetation",
    "static car", "moving car", "human", "clutter",
)
UAVID_CLASS_IDS = {name: i + 1 for i, name in enumerate(UAVID_CLASSES)}
NUM_CLASSES = len(UAVID_CLASSES)

# Class-only composites share the `(class, instance)` stride, instance == 1.
CLASS_ONLY_STRIDE = COMPOSITE_STRIDE


# --------------------------------------------------------------------------- #
# pure encoding / IO                                                            #
# --------------------------------------------------------------------------- #
def to_composite(class_map: np.ndarray, *,
                 stride: int = CLASS_ONLY_STRIDE) -> np.ndarray:
    """Class-only class ids -> composite ids ``cls*stride + 1`` (0 stays void)."""
    cls = np.asarray(class_map)
    ones = np.ones(cls.shape, dtype=np.int64)
    return encode(cls, ones, stride=stride)


def load_rgb(path: str | Path) -> np.ndarray:
    """Read an image as ``uint8 [H, W, 3]`` RGB."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def list_images(images_dir: str | Path, exts=IMAGE_EXTS) -> List[Path]:
    images_dir = Path(images_dir)
    if not images_dir.exists():
        return []
    return sorted(p for p in images_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in exts)


def write_class_maps(dataset_dir: str | Path,
                     infer_fn: Callable[[np.ndarray], np.ndarray], *,
                     images_subdir: str = "images",
                     out_subdir: str = "semantic_composite",
                     exts=IMAGE_EXTS, stride: int = CLASS_ONLY_STRIDE,
                     overwrite: bool = False) -> dict:
    """Run ``infer_fn`` over each view and write class-only composite ``.npy``.

    ``infer_fn(rgb_uint8[H,W,3]) -> class_map[int, H,W]`` (0 == void, 1..8).
    Returns a summary dict. Existing maps are skipped unless ``overwrite``.
    """
    dataset_dir = Path(dataset_dir)
    src = dataset_dir / images_subdir
    dst = dataset_dir / out_subdir
    dst.mkdir(parents=True, exist_ok=True)

    n_in = n_written = n_skipped = 0
    for p in list_images(src, exts):
        n_in += 1
        out_path = dst / f"{p.stem}.npy"
        if out_path.exists() and not overwrite:
            n_skipped += 1
            continue
        rgb = load_rgb(p)
        class_map = np.asarray(infer_fn(rgb)).astype(np.int32)
        write_composite_map(out_path, to_composite(class_map, stride=stride))
        n_written += 1
    return {"n_images": n_in, "n_written": n_written, "n_skipped": n_skipped,
            "out_dir": str(dst), "classes": list(UAVID_CLASSES)}


# --------------------------------------------------------------------------- #
# SegFormer inference (lazy mmseg import)                                       #
# --------------------------------------------------------------------------- #
def _init_model_compat(init_model, config, checkpoint, device):
    """``init_model`` with a ``torch>=2.6`` ``weights_only`` fallback.

    PyTorch 2.6 changed ``torch.load``'s default to ``weights_only=True``, which
    rejects mmengine's ``HistoryBuffer`` stored in the checkpoint ``meta``. We
    allowlist it, then — for a *trusted* checkpoint (our own training output) —
    fall back to ``weights_only=False`` if another mmengine global is refused.
    """
    import torch
    try:
        from mmengine.logging.history_buffer import HistoryBuffer
        torch.serialization.add_safe_globals([HistoryBuffer])
    except Exception:
        pass
    try:
        return init_model(config, checkpoint, device=device)
    except Exception:
        original = torch.load

        def _load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return original(*args, **kwargs)

        torch.load = _load
        try:
            return init_model(config, checkpoint, device=device)
        finally:
            torch.load = original


class SegFormerSegmenter:
    """Thin mmsegmentation SegFormer wrapper: RGB -> class-id map ``[H, W]``.

    ``config`` is an mmseg config file and ``checkpoint`` the trained ``.pth``.
    The model is built on first :meth:`predict` (heavy deps stay out of import).
    """

    def __init__(self, config: str, checkpoint: str, device: str = "cuda"):
        self.config = str(config)
        self.checkpoint = str(checkpoint)
        self.device = device
        self._model = None

    def _load(self):
        if self._model is None:
            from mmseg.apis import init_model     # lazy: needs mmseg + torch
            self._model = _init_model_compat(
                init_model, self.config, self.checkpoint, self.device)
        return self._model

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        """``uint8 [H,W,3]`` RGB -> ``int32 [H,W]`` class ids (1..N, 0 == void).

        mmseg's ``pred_sem_seg`` is 0-based (0..N-1); the front-end and the
        composite encoding use 1..N with 0 reserved for void, so shift by one
        (otherwise class 0 — building — would be written as void).
        """
        from mmseg.apis import inference_model
        model = self._load()
        result = inference_model(model, rgb)
        seg = result.pred_sem_seg.data
        if hasattr(seg, "cpu"):
            seg = seg.cpu().numpy()
        seg = np.asarray(seg).squeeze().astype(np.int32)
        return seg + 1


def label_dataset(dataset_dir: str | Path, *, config: str, checkpoint: str,
                  device: str = "cuda", **write_kw) -> dict:
    """Build a :class:`SegFormerSegmenter` and write the class-only composite maps."""
    seg = SegFormerSegmenter(config=config, checkpoint=checkpoint, device=device)
    return write_class_maps(dataset_dir, seg.predict, **write_kw)


# --------------------------------------------------------------------------- #
# CLI                                                                           #
# --------------------------------------------------------------------------- #
def _main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="UAVid SegFormer class-only front-end: infer -> "
                    "semantic_composite/<stem>.npy (class*10000+1)")
    ap.add_argument("--dataset_dir", required=True)
    ap.add_argument("--config", required=True, help="mmseg config file")
    ap.add_argument("--checkpoint", required=True, help="trained .pth")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--images_subdir", default="images")
    ap.add_argument("--out_subdir", default="semantic_composite")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    summary = label_dataset(
        args.dataset_dir, config=args.config, checkpoint=args.checkpoint,
        device=args.device, images_subdir=args.images_subdir,
        out_subdir=args.out_subdir, overwrite=args.overwrite)
    print(json.dumps(summary, indent=2))
    print(f"\nnext: python prune_model.py -m <model_dir> "
          f"--label_adapter composite --dry_run")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "UAVID_CLASSES", "UAVID_CLASS_IDS", "NUM_CLASSES", "CLASS_ONLY_STRIDE",
    "to_composite", "load_rgb", "list_images", "write_class_maps",
    "SegFormerSegmenter", "label_dataset",
]
