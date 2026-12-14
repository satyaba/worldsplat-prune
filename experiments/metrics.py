"""Metric extraction: turn a trained model into a row of the results sheet.

For each split (train / test) the mean **PSNR / SSIM / LPIPS** over the split's
views, plus the **Gaussian count** and the **boundary-restricted** and
**interior** PSNR. Computation is delegated to ``eval_worldsplat.py`` (the on-the-fly
renderer), the same metric code path for every method, so baseline and WorldSplat-Prune
numbers are directly comparable.

The evaluator renders with this repo's stock RGB rasterizer, so it can score
both WorldSplat-Prune models and upstream-graphdeco PLYs. It therefore ensures the ``worldsplat``
rasterizer is installed before evaluating (same rasterizer-swap rule as
training).

    python -m experiments.metrics --run-id base_30k
    python -m experiments.metrics --all
    python -m experiments.metrics --model-dir <path> --name "my run" --iteration 30000
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Sequence

from experiments.methods import get_method
from experiments.runner import REPO_ROOT, prepare

# Column order mirrors the experiment spreadsheet.
CSV_COLUMNS = [
    "Name", "Run ID", "Iteration",
    "Train PSNR", "Train SSIM", "Train LPIPS",
    "Test PSNR", "Test SSIM", "Test LPIPS",
    "Test PSNR band", "Test PSNR interior",
    "Test PSNR class 2", "Test PSNR class 3", "Test PSNR class 4",
    "Hole rate class 2", "Hole rate class 3", "Hole rate class 4",
    "Count growth",
    "Gauss. count",
    "Train time (min)", "Eval time (s)",
]


def _read_train_seconds(model_dir: str | Path) -> Optional[float]:
    """Training wall-clock written by the runner (see runner._write_train_time)."""
    p = Path(model_dir) / "train_time.json"
    if not p.exists():
        return None
    try:
        return float(json.loads(p.read_text())["train_seconds"])
    except (OSError, ValueError, KeyError):
        return None


def _git_sha() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True).strip()
    except Exception:
        return None


def _gpu_info() -> dict:
    """GPU / torch provenance; imports torch lazily so the module stays cheap."""
    try:
        import torch
        out = {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
            out["gpu_total_gib"] = round(
                torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2)
        return out
    except Exception:
        return {}


def _write_json_atomic(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# row shaping                                                                  #
# --------------------------------------------------------------------------- #
def _round(v, ndigits):
    return None if v is None else round(float(v), ndigits)


def to_row(data: dict, run_id: Optional[str] = None, name: Optional[str] = None) -> dict:
    tr = data.get("splits", {}).get("train", {})
    te = data.get("splits", {}).get("test", {})
    train_s = data.get("train_seconds")
    eval_s = data.get("eval_seconds")
    rec = data.get("recovery", {}) or {}
    per_class = rec.get("per_class", {}) or {}

    def _class_psnr(c):
        return _round(te.get(f"psnr_class_{c}"), 2)

    def _hole(c):
        return _round((per_class.get(str(c), {}) or {}).get("hole_rate_last"), 4)

    return {
        "Name": name or "",
        "Run ID": run_id or Path(data.get("run_dir", "")).name,
        "Iteration": data.get("iteration"),
        "Train PSNR": _round(tr.get("psnr"), 2),
        "Train SSIM": _round(tr.get("ssim"), 4),
        "Train LPIPS": _round(tr.get("lpips"), 4),
        "Test PSNR": _round(te.get("psnr"), 2),
        "Test SSIM": _round(te.get("ssim"), 4),
        "Test LPIPS": _round(te.get("lpips"), 4),
        "Test PSNR band": _round(te.get("psnr_boundary"), 2),
        "Test PSNR interior": _round(te.get("psnr_interior"), 2),
        "Test PSNR class 2": _class_psnr(2),
        "Test PSNR class 3": _class_psnr(3),
        "Test PSNR class 4": _class_psnr(4),
        "Hole rate class 2": _hole(2),
        "Hole rate class 3": _hole(3),
        "Hole rate class 4": _hole(4),
        "Count growth": _round((rec.get("counts", {}) or {}).get("growth"), 4),
        "Gauss. count": data.get("gaussians"),
        "Train time (min)": _round(train_s / 60.0, 2) if train_s else "",
        "Eval time (s)": _round(eval_s, 1) if eval_s else "",
    }


def append_row(row: dict, csv_path: str | Path) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


# --------------------------------------------------------------------------- #
# extraction                                                                   #
# --------------------------------------------------------------------------- #
def build_eval_cmd(model_dir: str | Path, *, iteration: int = -1,
                   json_out: str | Path,
                   lpips_net: str = "vgg",
                   label_adapter: Optional[str] = None,
                   label_dir: Optional[str] = None,
                   source_path: Optional[str] = None,
                   no_images: bool = False,
                   backend: str = "inria",
                   boundary_band: int = 4,
                   classes: Optional[Sequence[int]] = None,
                   skip_train: bool = False,
                   skip_test: bool = False,
                   python: str = sys.executable) -> List[str]:
    """The ``eval_worldsplat.py`` command line used by every metric path."""
    cmd = [python, "eval_worldsplat.py", "-m", str(model_dir),
           "--iteration", str(iteration), "--json_out", str(json_out),
           "--lpips_net", lpips_net,
           "--backend", str(backend),
           "--boundary_band", str(int(boundary_band))]
    if label_adapter:
        cmd += ["--label_adapter", str(label_adapter)]
    if label_dir:
        cmd += ["--label_dir", str(label_dir)]
    if source_path:
        cmd += ["--source_path", str(source_path)]
    if no_images:
        cmd += ["--no_images"]
    if skip_train:
        cmd += ["--skip_train"]
    if skip_test:
        cmd += ["--skip_test"]
    if classes:
        cmd += ["--classes", ",".join(str(int(c)) for c in classes)]
    return cmd


def finalize_eval(model_dir: str | Path, json_path: str | Path, *,
                  run_id: Optional[str] = None,
                  name: Optional[str] = None,
                  eval_seconds: Optional[float] = None,
                  iteration: int = -1,
                  no_images: bool = False,
                  backend: str = "inria",
                  boundary_band: int = 4,
                  classes: Optional[Sequence[int]] = None,
                  lpips_net: str = "vgg",
                  skip_train: bool = False,
                  skip_test: bool = False,
                  write: bool = True) -> dict:
    """Add provenance/protocol metadata to a raw ``eval_worldsplat`` JSON."""
    model_dir = Path(model_dir)
    json_path = Path(json_path)
    data = json.loads(json_path.read_text())
    rec_path = model_dir / "recovery_report.json"
    if rec_path.exists():
        try:
            data["recovery"] = json.loads(rec_path.read_text())
        except (OSError, ValueError):
            pass
    if eval_seconds is not None:
        data["eval_seconds"] = eval_seconds
    data["train_seconds"] = _read_train_seconds(model_dir)
    data["run_id"] = run_id or model_dir.name
    data["name"] = name or data["run_id"]
    data["git_sha"] = _git_sha()
    data.update({k: v for k, v in _gpu_info().items() if k not in data})
    data["eval_protocol"] = {
        "script": "eval_worldsplat.py",
        "no_images": bool(no_images),
        "backend": str(backend),
        "boundary_band": int(boundary_band),
        "classes": [int(c) for c in classes] if classes else None,
        "lpips_net": lpips_net,
        "skip_train": bool(skip_train),
        "skip_test": bool(skip_test),
        "iteration": int(iteration),
    }
    if write:
        _write_json_atomic(json_path, data)
    return data


def extract_one(model_dir: str | Path, *, iteration: int = -1,
                run_id: Optional[str] = None, name: Optional[str] = None,
                csv_path: Optional[str | Path] = None,
                workdir_root: str = "/content", skip_prepare: bool = False,
                lpips_net: str = "vgg", dry: bool = False,
                label_adapter: Optional[str] = None,
                label_dir: Optional[str] = None,
                source_path: Optional[str] = None,
                no_images: bool = False,
                backend: str = "inria",
                boundary_band: int = 4,
                classes: Optional[Sequence[int]] = None,
                skip_train: bool = False,
                skip_test: bool = False,
                json_out: Optional[str | Path] = None) -> Optional[dict]:
    """Evaluate ``model_dir`` and (optionally) append a CSV row. Returns the row.

    ``label_adapter``/``label_dir`` optionally override the label source used for
    the band/interior metrics.  ``json_out`` persists the raw evaluator JSON
    (instead of only a temp file) so a resumable job can aggregate later.
    """
    model_dir = Path(model_dir)
    if not skip_prepare:
        prepare(get_method("worldsplat"), workdir_root, dry=dry)

    if json_out is None:
        tmp = Path(tempfile.gettempdir()) / f"worldsplat_eval_{os.getpid()}.json"
    else:
        tmp = Path(json_out)
        tmp.parent.mkdir(parents=True, exist_ok=True)

    cmd = build_eval_cmd(
        model_dir, iteration=iteration, json_out=tmp, lpips_net=lpips_net,
        label_adapter=label_adapter, label_dir=label_dir,
        source_path=source_path, no_images=no_images, backend=backend,
        boundary_band=boundary_band, classes=classes,
        skip_train=skip_train, skip_test=skip_test)
    print(f"[metrics] eval: {' '.join(cmd)}")
    if dry:
        return None
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    eval_seconds = time.perf_counter() - t0

    data = finalize_eval(
        model_dir, tmp, run_id=run_id, name=name, eval_seconds=eval_seconds,
        iteration=iteration, no_images=no_images, backend=backend,
        boundary_band=boundary_band, classes=classes, lpips_net=lpips_net,
        skip_train=skip_train, skip_test=skip_test,
        write=json_out is not None)

    row = to_row(data, run_id=run_id, name=name)
    print(f"[metrics] {row}")
    if csv_path:
        append_row(row, csv_path)
        print(f"[metrics] appended -> {csv_path}")
    return row


def extract_run(run_id: str, *, csv_path: Optional[str | Path] = None,
                home_dir: Optional[str] = None, workdir_root: str = "/content",
                skip_prepare: bool = False, lpips_net: str = "vgg",
                dry: bool = False, tag: Optional[str] = None,
                model_dir: Optional[str | Path] = None,
                label_adapter: Optional[str] = None,
                label_dir: Optional[str] = None) -> Optional[dict]:
    """Score a manifest run by id.

    ``tag`` / ``model_dir`` mirror the run side (``run_by_id(..., tag=...)``): a
    tagged run lives in ``<home>/output/<run_id>_<tag>``, so pass the same
    ``tag`` here to read the right directory::

        extract_run("base_30k", tag="fb0.3")
    """
    from experiments.runs import RUNS, _model_dir  # local import: avoid cycle

    if run_id not in RUNS:
        raise KeyError(f"unknown run {run_id!r}; known: {sorted(RUNS)}")
    spec = RUNS[run_id]
    if model_dir is None:
        model_dir = _model_dir(spec, home_dir, tag=tag)
    label = spec.run_id if not tag else f"{spec.run_id}_{tag}"
    return extract_one(
        model_dir, iteration=-1, run_id=label,
        name=spec.notes or spec.method, csv_path=csv_path,
        workdir_root=workdir_root, skip_prepare=skip_prepare,
        lpips_net=lpips_net, dry=dry,
        label_adapter=label_adapter, label_dir=label_dir,
    )


def extract_all(*, csv_path: Optional[str | Path] = None,
                home_dir: Optional[str] = None, workdir_root: str = "/content",
                skip_prepare: bool = False, lpips_net: str = "vgg",
                dry: bool = False, label_adapter: Optional[str] = None,
                label_dir: Optional[str] = None) -> List[Optional[dict]]:
    from experiments.runs import full_runs
    return [extract_run(spec.run_id, csv_path=csv_path, home_dir=home_dir,
                        workdir_root=workdir_root, skip_prepare=skip_prepare,
                        lpips_net=lpips_net, dry=dry,
                        label_adapter=label_adapter, label_dir=label_dir)
            for spec in full_runs()]


def extract_sanity(*, csv_path: Optional[str | Path] = None,
                   home_dir: Optional[str] = None, workdir_root: str = "/content",
                   skip_prepare: bool = False, lpips_net: str = "vgg",
                   dry: bool = False, label_adapter: Optional[str] = None,
                   label_dir: Optional[str] = None) -> List[Optional[dict]]:
    from experiments.runs import sanity_runs
    return [extract_run(spec.run_id, csv_path=csv_path, home_dir=home_dir,
                        workdir_root=workdir_root, skip_prepare=skip_prepare,
                        lpips_net=lpips_net, dry=dry,
                        label_adapter=label_adapter, label_dir=label_dir)
            for spec in sanity_runs()]


def _default_csv() -> Optional[str]:
    home = os.environ.get("HOME_DIR")
    return str(Path(home) / "output" / "metrics.csv") if home else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Extract metrics into a results CSV.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-id", help="a run id from experiments.runs")
    g.add_argument("--all", action="store_true", help="every non-sanity run in the manifest")
    g.add_argument("--sanity", action="store_true", help="the short sanity runs only")
    g.add_argument("--model-dir", help="evaluate an arbitrary model dir")
    p.add_argument("--tag", default=None,
                   help="output-dir suffix for --run-id (matches run_by_id(tag=...))")
    p.add_argument("--iteration", type=int, default=-1)
    p.add_argument("--name", default=None)
    p.add_argument("--lpips-net", default="vgg", choices=["alex", "vgg", "squeeze"])
    p.add_argument("--csv", default=_default_csv(),
                   help="results CSV to append to (default $HOME_DIR/output/metrics.csv)")
    p.add_argument("--no-csv", action="store_true", help="print only, do not write CSV")
    p.add_argument("--home-dir", default=os.environ.get("HOME_DIR"))
    p.add_argument("--workdir-root", default="/content")
    p.add_argument("--skip-prepare", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--label-adapter", default=None,
                   help="label adapter for band/interior")
    p.add_argument("--label-dir", default=None)
    args = p.parse_args(argv)

    csv_path = None if args.no_csv else args.csv
    kw = dict(csv_path=csv_path, home_dir=args.home_dir,
              workdir_root=args.workdir_root, skip_prepare=args.skip_prepare,
              lpips_net=args.lpips_net, dry=args.dry_run,
              label_adapter=args.label_adapter, label_dir=args.label_dir)
    if args.all:
        extract_all(**kw)
    elif args.sanity:
        extract_sanity(**kw)
    elif args.run_id:
        extract_run(args.run_id, tag=args.tag, **kw)
    else:
        extract_one(args.model_dir, iteration=args.iteration, name=args.name,
                    run_id=args.model_dir.rstrip("/\\").split(os.sep)[-1],
                    csv_path=csv_path, workdir_root=args.workdir_root,
                    skip_prepare=args.skip_prepare, lpips_net=args.lpips_net,
                    dry=args.dry_run, label_adapter=args.label_adapter,
                    label_dir=args.label_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
