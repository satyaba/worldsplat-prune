#!/usr/bin/env python3
"""Resume/save layer over the exact Prune_SciArt.ipynb commands.

The algorithm is *not* reimplemented here.  This script reproduces the notebook's
setup and arm commands, then records which arms/metrics already completed so a
lost Colab VM or connection resumes instead of starting over.

Notebook mapping
----------------
setup
    cells 2, 3, 5, 7 and 22: Drive paths, repo/extensions, model zip, dataset
    essentials, ``write_cfg_args``.
eval_original
    cell 24's exact ``eval_worldsplat.py`` command.
select:<run_id>
    ``experiments.runs.build_prune_cmd`` -> ``prune_model.py`` exactly as
    ``run_coverage_by_id`` does (no cache, no vote-only, no extra flags).
recover:<run_id>
    ``experiments.runs.build_recover_cmd`` -> ``recover_model.py`` exactly.
save
    the notebook's ``save_run`` copy to ``<HOME>/sciart/prune_runs``.
metrics:<run_key>
    cell 25's ``extract_coverage_run`` / ``extract_recover_run`` with
    ``skip_prepare=True`` and the notebook's default arguments.

All resumability state lives under ``<Drive>/sciart/job``.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DRIVE_HOME = Path("/content/drive/MyDrive/Magister/Thesis/Script")
DEFAULT_RUN_ROOT = Path("/content/sciart")
DEFAULT_MODEL_SCENE = "sciart_c9_r4"
DEFAULT_TAG = "sciart"
DEFAULT_BRANCH = "feat/sciart-headless"
DEFAULT_REPO_URL = "https://github.com/satyaba/worldsplat-prune.git"

ALGORITHM_FILES = (
    "prune_model.py",
    "worldsplat_prune/vote.py",
    "scene/gaussian_model.py",
    "eval_worldsplat.py",
    "experiments/metrics.py",
    "experiments/runs.py",
)

UNIT_PRIORITY = {"eval_original": 0, "select": 10, "recover": 20,
                 "metrics": 30}


# --------------------------------------------------------------------------- #
# utilities                                                                     #
# --------------------------------------------------------------------------- #
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _log(msg: str) -> None:
    print(f"[sciart] {msg}", flush=True)


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
        f.flush()
        with contextlib.suppress(OSError):
            os.fsync(f.fileno())
    try:
        os.replace(tmp, path)
    except OSError:
        if path.exists():
            path.unlink()
        shutil.move(tmp, path)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        with contextlib.suppress(OSError):
            os.fsync(f.fileno())
    try:
        os.replace(tmp, path)
    except OSError:
        if path.exists():
            path.unlink()
        shutil.move(tmp, path)


def _fmt_seconds(value: Optional[float]) -> str:
    if value is None:
        return "-"
    value = int(value)
    if value < 60:
        return f"{value}s"
    if value < 3600:
        return f"{value // 60}m{value % 60:02d}s"
    return f"{value // 3600}h{(value % 3600) // 60:02d}m"


def _parse_time(value: Any) -> Optional[float]:
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except (TypeError, ValueError):
        return None


def _tail(text: str, n: int = 50) -> str:
    return "\n".join((text or "").splitlines()[-n:])


def _sh(cmd: Sequence[str], *, cwd: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None, check: bool = True,
        capture: bool = False) -> subprocess.CompletedProcess:
    _log("$ " + " ".join(str(c) for c in cmd))
    p = subprocess.run(list(cmd), cwd=str(cwd) if cwd else None, env=env,
                       text=True, capture_output=capture)
    if capture:
        if p.stdout:
            print(_tail(p.stdout, 20), flush=True)
        if p.stderr:
            print(_tail(p.stderr, 20), flush=True)
    if check and p.returncode != 0:
        raise subprocess.CalledProcessError(p.returncode, list(cmd),
                                            p.stdout, p.stderr)
    return p


def _python_json(code: str, *, cwd: Optional[Path] = None,
                 env: Optional[Dict[str, str]] = None) -> Any:
    p = subprocess.run([sys.executable, "-c", code], cwd=str(cwd) if cwd else None,
                       env=env, text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(_tail(p.stderr or p.stdout, 50))
    return json.loads(p.stdout.strip().splitlines()[-1])


def _repo_url() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "remote", "get-url", "origin"],
            text=True).strip() or DEFAULT_REPO_URL
    except Exception:
        return DEFAULT_REPO_URL


def _algorithm_fingerprint() -> str:
    """Hash the exact algorithm files (orchestration commits do not change it)."""
    h = hashlib.sha256()
    for rel in ALGORITHM_FILES:
        p = REPO_ROOT / rel
        h.update(rel.encode())
        if p.exists():
            h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _hostname() -> str:
    return socket.gethostname()


# --------------------------------------------------------------------------- #
# config / paths                                                                #
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    drive_home: Path
    run_root: Path
    model_scene: str = DEFAULT_MODEL_SCENE
    tag: str = DEFAULT_TAG
    phase: str = "tier0"
    branch: str = DEFAULT_BRANCH
    repo_url: str = DEFAULT_REPO_URL
    with_images: bool = False
    force_dataset: bool = False
    dataset_source: Optional[Path] = None
    keep_going: bool = False
    force: bool = False
    stale_after: int = 300
    max_units: int = 0
    only: Tuple[str, ...] = ()
    dry_run: bool = False
    python: str = sys.executable

    model_dir: Path = field(init=False)
    dataset_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.drive_home = Path(self.drive_home).expanduser()
        self.run_root = Path(self.run_root).expanduser()
        self.model_dir = self.run_root / self.model_scene
        self.dataset_dir = self.run_root / "dataset"

    @property
    def run_output(self) -> Path:
        return self.run_root / "output"

    @property
    def out_drive(self) -> Path:
        return self.drive_home / "sciart" / "prune_runs"

    @property
    def job_drive(self) -> Path:
        return self.drive_home / "sciart" / "job"

    @property
    def job_local(self) -> Path:
        return self.run_root / "job"

    @property
    def logs_local(self) -> Path:
        return self.job_local / "logs"

    @property
    def logs_drive(self) -> Path:
        return self.job_drive / "logs"

    @property
    def state_drive(self) -> Path:
        return self.job_drive / "state.json"

    @property
    def state_local(self) -> Path:
        return self.job_local / "state.json"

    @property
    def runner_drive(self) -> Path:
        return self.job_drive / "runner.json"

    @property
    def status_drive(self) -> Path:
        return self.job_drive / "status.md"

    @property
    def status_local(self) -> Path:
        return self.job_local / "status.md"

    @property
    def metrics_local(self) -> Path:
        return self.run_output / "metrics.csv"

    @property
    def metrics_drive(self) -> Path:
        return self.out_drive / "metrics.csv"

    @property
    def lock_local(self) -> Path:
        return self.job_local / "runner.lock"

    def env(self) -> Dict[str, str]:
        env = os.environ.copy()
        env.update({
            "HOME_DIR": str(self.run_root),
            "SCIART_DATASET": str(self.dataset_dir),
            "DATASET_DIR": str(self.dataset_dir),
            "SCIART_DRIVE_HOME": str(self.drive_home),
            "SCIART_RUN_ROOT": str(self.run_root),
            "PYTHONUNBUFFERED": "1",
        })
        return env


def config_from_args(args: argparse.Namespace) -> Config:
    source = (getattr(args, "dataset_source", None)
              or os.environ.get("SCIART_DATASET_SOURCE"))
    return Config(
        drive_home=Path(args.drive_home or os.environ.get("SCIART_DRIVE_HOME")
                        or DEFAULT_DRIVE_HOME),
        run_root=Path(args.run_root or os.environ.get("SCIART_RUN_ROOT")
                      or DEFAULT_RUN_ROOT),
        model_scene=args.model_scene or os.environ.get(
            "SCIART_MODEL_SCENE", DEFAULT_MODEL_SCENE),
        tag=args.tag or os.environ.get("SCIART_TAG", DEFAULT_TAG),
        phase=getattr(args, "phase", None) or os.environ.get(
            "SCIART_PHASE", "tier0"),
        branch=args.branch or os.environ.get("SCIART_BRANCH", DEFAULT_BRANCH),
        repo_url=args.repo_url or os.environ.get("SCIART_REPO_URL", _repo_url()),
        with_images=bool(getattr(args, "with_images", False)
                         or os.environ.get("SCIART_WITH_IMAGES") == "1"),
        force_dataset=bool(getattr(args, "force_dataset", False)
                           or os.environ.get("SCIART_FORCE_DATASET") == "1"),
        dataset_source=Path(source).expanduser() if source else None,
        keep_going=bool(getattr(args, "keep_going", False)),
        force=bool(getattr(args, "force", False)),
        stale_after=int(getattr(args, "stale_after", 300)),
        max_units=int(getattr(args, "max_units", 0) or 0),
        only=tuple(getattr(args, "only", ()) or ()),
        dry_run=bool(getattr(args, "dry_run", False)),
        python=sys.executable,
    )


# --------------------------------------------------------------------------- #
# state                                                                         #
# --------------------------------------------------------------------------- #
class State:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.lock = threading.RLock()
        self.data = self._load()

    def _load(self) -> Dict[str, Any]:
        candidates = []
        for path in (self.cfg.state_drive, self.cfg.state_local):
            data = _read_json(path)
            if isinstance(data, dict) and "units" in data:
                candidates.append((str(data.get("updated", "")), data))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            return candidates[-1][1]
        return {"version": 1, "tag": self.cfg.tag, "created": now_iso(),
                "updated": now_iso(), "units": {}}

    def save(self) -> None:
        with self.lock:
            self.data["updated"] = now_iso()
            for path in (self.cfg.state_drive, self.cfg.state_local):
                try:
                    _atomic_json(path, self.data)
                except OSError as exc:
                    _log(f"warning: could not write state {path}: {exc}")

    def unit(self, uid: str) -> Dict[str, Any]:
        with self.lock:
            return self.data.setdefault("units", {}).setdefault(uid, {})

    def update(self, uid: str, **kw: Any) -> Dict[str, Any]:
        with self.lock:
            rec = self.unit(uid)
            rec.update(kw)
            rec["updated"] = now_iso()
            return rec

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self.data))


# --------------------------------------------------------------------------- #
# units                                                                         #
# --------------------------------------------------------------------------- #
@dataclass
class Unit:
    uid: str
    kind: str
    spec: Any = None
    deps: Tuple[str, ...] = ()
    out_local: Optional[Path] = None
    out_drive: Optional[Path] = None
    run_key: Optional[str] = None

    @property
    def run_id(self) -> str:
        return str(getattr(self.spec, "run_id", "") or "")

    @property
    def key(self) -> str:
        return str(getattr(self.spec, "key", "") or self.run_id)


def _select_uid(run_id: str) -> str:
    return f"select:{run_id}"


def _recover_uid(run_id: str) -> str:
    return f"recover:{run_id}"


def _metrics_uid(run_key: str) -> str:
    return f"metrics:{run_key}"


def build_units(cfg: Config) -> List[Unit]:
    from experiments.runs import COVERAGE_RUNS, RECOVER_RUNS

    selects = [s for s in COVERAGE_RUNS.values() if s.tag == cfg.tag]
    recovers = [s for s in RECOVER_RUNS.values() if s.tag == cfg.tag]

    units: List[Unit] = [
        Unit(uid="eval_original", kind="eval_original",
             out_local=cfg.run_output / "eval_original.json",
             out_drive=cfg.out_drive / "eval_original.json",
             run_key="eval_original"),
    ]
    for spec in selects:
        units.append(Unit(
            uid=_select_uid(spec.run_id), kind="select", spec=spec,
            out_local=cfg.run_output / spec.key,
            out_drive=cfg.out_drive / spec.key,
        ))
    for spec in recovers:
        units.append(Unit(
            uid=_recover_uid(spec.run_id), kind="recover", spec=spec,
            deps=(_select_uid(spec.prune_run_id),),
            out_local=cfg.run_output / spec.key,
            out_drive=cfg.out_drive / spec.key,
        ))
    for spec in selects + recovers:
        dep = (_select_uid(spec.run_id) if spec in selects
               else _recover_uid(spec.run_id))
        units.append(Unit(
            uid=_metrics_uid(spec.key), kind="metrics", spec=spec,
            deps=(dep,), run_key=spec.key,
        ))
    return units


def _phase_selection(cfg: Config) -> Optional[Tuple[str, ...]]:
    if cfg.phase == "smoke":
        return ("semantic",)
    if cfg.phase == "tier0":
        return ("semantic", "coverage")
    if cfg.phase == "tier1":
        return ("semantic", "coverage", "area", "area_vis", "area_vis_red",
                "geometry", "random")
    if cfg.phase in ("full", "selection"):
        return None
    if cfg.phase == "recovery":
        return ()
    raise ValueError(f"unknown phase {cfg.phase!r}")


def _phase_recovery(cfg: Config) -> Optional[Tuple[str, ...]]:
    if cfg.phase in ("smoke", "selection"):
        return ()
    if cfg.phase == "tier0":
        return ("coverage_rec_grow1", "semantic_rec_grow")
    if cfg.phase == "tier1":
        return ("coverage_rec_grow1", "semantic_rec_grow",
                "coverage_rec_grow")
    if cfg.phase in ("full", "recovery"):
        return None
    return ()


def select_units(cfg: Config, units: Sequence[Unit]) -> List[Unit]:
    sel_ids = _phase_selection(cfg)
    rec_ids = _phase_recovery(cfg)
    by_uid = {u.uid: u for u in units}
    seeds: List[Unit] = []

    for u in units:
        if u.kind == "eval_original":
            seeds.append(u)
        elif u.kind == "select":
            if sel_ids == ():
                continue
            if sel_ids is None or u.run_id in sel_ids:
                seeds.append(u)
        elif u.kind == "recover":
            if rec_ids == ():
                continue
            if rec_ids is None or u.run_id in rec_ids:
                seeds.append(u)
        elif u.kind == "metrics":
            model_run = (u.spec.run_id if u.spec is not None else "")
            dep = u.deps[0] if u.deps else ""
            if dep.startswith("select:"):
                if sel_ids == ():
                    continue
                if sel_ids is not None and model_run not in sel_ids:
                    continue
            else:
                if rec_ids == ():
                    continue
                if rec_ids is not None and model_run not in rec_ids:
                    continue
            seeds.append(u)

    if cfg.only:
        patterns = [p for p in cfg.only if p]
        matched: List[Unit] = []
        for u in units:
            haystack = " ".join([u.uid, u.run_id, u.key, u.kind,
                                 str(u.run_key or "")])
            if any(p in haystack for p in patterns):
                matched.append(u)
        model_keys = {u.key for u in matched if u.kind in ("select", "recover")}
        matched.extend(u for u in units
                       if u.kind == "metrics" and u.run_key in model_keys)
        seeds = matched

    chosen: Dict[str, Unit] = {}
    stack = list(seeds)
    while stack:
        u = stack.pop()
        if u.uid in chosen:
            continue
        chosen[u.uid] = u
        for dep in u.deps:
            if dep in by_uid:
                stack.append(by_uid[dep])

    ordered: List[Unit] = []
    seen: set[str] = set()

    def visit(u: Unit) -> None:
        if u.uid in seen:
            return
        for dep in u.deps:
            if dep in chosen:
                visit(chosen[dep])
        seen.add(u.uid)
        ordered.append(u)

    for u in sorted(chosen.values(),
                    key=lambda x: (UNIT_PRIORITY.get(x.kind, 99), x.uid)):
        visit(u)
    if cfg.max_units:
        ordered = ordered[:cfg.max_units]
    return ordered


# --------------------------------------------------------------------------- #
# setup: exact notebook cells 3, 5, 7, 22                                       #
# --------------------------------------------------------------------------- #
def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _ensure_drive(cfg: Config) -> None:
    if not cfg.drive_home.exists():
        raise RuntimeError(
            f"Drive home does not exist: {cfg.drive_home}\n"
            "Mount Drive first (colab drivemount or the notebook mount cell).")
    for path in (cfg.out_drive, cfg.job_drive, cfg.logs_drive,
                 cfg.job_local, cfg.logs_local, cfg.run_output):
        _ensure_dir(path)


def _dataset_dir_candidates(cfg: Config) -> List[Path]:
    return [cfg.drive_home / "sciart" / "dataset",
            cfg.drive_home / "raw" / "sciart" / "dataset"]


def _dataset_zip_candidates(cfg: Config) -> List[Path]:
    return [cfg.drive_home / "sciart" / "sciart_dataset.zip",
            cfg.drive_home / "raw" / "sciart" / "sciart_dataset.zip",
            cfg.drive_home / "sciart" / "dataset.zip"]


def _first_existing(paths: Iterable[Path]) -> Optional[Path]:
    for p in paths:
        if p.exists():
            return p
    return None


def _dataset_source(cfg: Config) -> Path:
    """Use the prepared archive recorded by the notebook, unless overridden.

    The notebook's own output used ``raw/sciart/sciart_dataset.zip``.  A later
    ``dataset/`` directory must not silently replace it; pass --dataset-source
    to choose a directory explicitly.
    """
    if cfg.dataset_source is not None:
        if not cfg.dataset_source.exists():
            raise FileNotFoundError(f"dataset source not found: {cfg.dataset_source}")
        return cfg.dataset_source
    known_zip = cfg.drive_home / "raw" / "sciart" / "sciart_dataset.zip"
    if known_zip.exists():
        return known_zip
    src = _first_existing(_dataset_dir_candidates(cfg))
    if src is not None:
        return src
    zip_path = _first_existing(_dataset_zip_candidates(cfg))
    if zip_path is not None:
        return zip_path
    raise FileNotFoundError(
        "no prepared dataset found. Expected "
        f"{known_zip} or one of {_dataset_dir_candidates(cfg)}")


def _source_identity(path: Path) -> Dict[str, Any]:
    if path.is_dir():
        return {"kind": "dir", "path": str(path.resolve())}
    st = path.stat()
    return {"kind": "zip", "path": str(path.resolve()),
            "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


def _ensure_extensions(cfg: Config) -> None:
    marker = cfg.job_local / "extensions.json"
    old = _read_json(marker, default={}) or {}
    key = _python_json(
        "import json,sys,torch;"
        "print(json.dumps({'py': list(sys.version_info[:2]),"
        "'torch': torch.__version__, 'cuda': torch.version.cuda,"
        "'cap': list(torch.cuda.get_device_capability(0))}))",
        cwd=REPO_ROOT, env=cfg.env())
    key["ref"] = "dr_aa"
    key["algorithm"] = _algorithm_fingerprint()
    if (old.get("key") == key
            and _check_extensions(cfg)):
        _log("extensions already installed for this VM")
        return

    sub = REPO_ROOT / "submodules"
    sub.mkdir(parents=True, exist_ok=True)
    knn = sub / "simple-knn"
    raster = sub / "diff-gaussian-rasterization"
    _ensure_clone("https://github.com/camenduru/simple-knn.git", knn)
    _ensure_clone(
        "https://github.com/graphdeco-inria/diff-gaussian-rasterization.git",
        raster, ref="dr_aa")
    glm = raster / "third_party" / "glm" / "glm" / "glm.hpp"
    if not glm.exists():
        raise RuntimeError(f"GLM submodule missing: {glm}")

    _sh([cfg.python, "-m", "pip", "install", "-q", "plyfile",
         "opencv-python", "joblib", "gsplat"], cwd=REPO_ROOT,
        env=cfg.env(), capture=False)
    env = cfg.env()
    env["NVCC_PREPEND_FLAGS"] = "-include cstdint"
    for src in (knn, raster):
        _sh([cfg.python, "-m", "pip", "install", "--no-build-isolation",
             "--force-reinstall", "--no-deps", str(src)],
            cwd=REPO_ROOT, env=env, capture=False)
    if not _check_extensions(cfg):
        raise RuntimeError(
            "CUDA extensions failed to import after the notebook-style "
            "force-reinstall")
    _atomic_json(marker, {"key": key, "installed": now_iso()})


def _check_extensions(cfg: Config) -> bool:
    code = ("import torch, simple_knn._C, diff_gaussian_rasterization;"
            "print(torch.__version__)")
    p = subprocess.run([cfg.python, "-c", code], cwd=str(REPO_ROOT),
                       env=cfg.env(), text=True, capture_output=True)
    if p.returncode != 0:
        _log("extension check failed:\n" + _tail(p.stderr or p.stdout, 20))
        return False
    return True


def _ensure_clone(url: str, path: Path, ref: Optional[str] = None) -> None:
    if path.exists() and not (path / ".git").exists():
        shutil.rmtree(path, ignore_errors=True)
    if not path.exists():
        cmd = ["git", "clone", "--recursive"]
        if ref:
            cmd += ["-b", ref]
        cmd += [url, str(path)]
        _sh(cmd, cwd=path.parent, env=os.environ.copy())
    else:
        _sh(["git", "-C", str(path), "fetch", "origin"], env=os.environ.copy())
        if ref:
            _sh(["git", "-C", str(path), "checkout", ref],
                env=os.environ.copy())
            _sh(["git", "-C", str(path), "reset", "--hard", f"origin/{ref}"],
                env=os.environ.copy())
    _sh(["git", "-C", str(path), "submodule", "sync", "--recursive"],
        env=os.environ.copy())
    _sh(["git", "-C", str(path), "submodule", "update", "--init",
         "--recursive"], env=os.environ.copy())


def _ensure_model(cfg: Config) -> None:
    if (cfg.model_dir / "cameras.json").exists() and _find_ply(cfg.model_dir):
        return
    zip_drive = cfg.drive_home / "raw" / "sciart" / "SciArt.zip"
    if not zip_drive.exists():
        raise FileNotFoundError(f"missing model archive: {zip_drive}")
    local_zip = cfg.run_root / "SciArt.zip"
    if (not local_zip.exists()
            or local_zip.stat().st_size != zip_drive.stat().st_size):
        _log(f"copying {zip_drive} -> {local_zip}")
        shutil.copy2(zip_drive, local_zip)
    _log(f"extracting {local_zip}")
    with zipfile.ZipFile(local_zip) as z:
        z.extractall(cfg.run_root)
    if not (cfg.model_dir / "cameras.json").exists():
        found = sorted(cfg.run_root.glob("*/cameras.json"))
        if found:
            cfg.model_dir = found[0].parent
            cfg.model_scene = cfg.model_dir.name
        else:
            raise FileNotFoundError("model zip did not contain */cameras.json")


def _ensure_dataset(cfg: Config) -> None:
    source = _dataset_source(cfg)
    source_id = _source_identity(source)
    marker = cfg.dataset_dir / ".sciart_restore.json"
    old = _read_json(marker, default={}) or {}
    if (old.get("source") == source_id
            and (cfg.dataset_dir / "sparse" / "0").exists()
            and (cfg.dataset_dir / "semantic_composite").exists()):
        _log(f"dataset already restored from {source}")
        return

    keep_images: Optional[Path] = None
    if cfg.dataset_dir.exists():
        if (cfg.dataset_dir / "images").exists():
            # The notebook skips images at restore but eval/metrics need them;
            # keep an existing prepared images/ tree across a re-extract.
            keep_images = cfg.run_root / ".sciart_images_keep"
            shutil.rmtree(keep_images, ignore_errors=True)
            shutil.move(str(cfg.dataset_dir / "images"), str(keep_images))
        _log(f"removing stale dataset {cfg.dataset_dir}")
        shutil.rmtree(cfg.dataset_dir, ignore_errors=True)
    cfg.dataset_dir.mkdir(parents=True, exist_ok=True)

    if source.is_dir():
        for sub in ("sparse", "semantic_composite"):
            src = source / sub
            if not src.exists():
                raise FileNotFoundError(f"dataset source missing {src}")
            _log(f"restoring {sub} from {src}")
            shutil.copytree(src, cfg.dataset_dir / sub)
        if cfg.with_images and (source / "images").exists():
            _log("restoring images")
            shutil.copytree(source / "images", cfg.dataset_dir / "images")
    else:
        local_zip = cfg.run_root / "sciart_dataset.zip"
        if (not local_zip.exists()
                or local_zip.stat().st_size != source.stat().st_size):
            _log(f"copying {source} -> {local_zip}")
            shutil.copy2(source, local_zip)
        with zipfile.ZipFile(local_zip) as z:
            keep = [n for n in z.namelist()
                    if "/sparse/" in n or "/semantic_composite/" in n
                    or (cfg.with_images and "/images/" in n)]
            _log(f"extracting {len(keep)} members (notebook: sparse + labels)")
            z.extractall(cfg.run_root, members=keep)

    if not (cfg.dataset_dir / "sparse" / "0").exists():
        found = [p.parent.parent for p in cfg.run_root.glob("*/sparse/0")]
        if found:
            cfg.dataset_dir = found[0]
        else:
            raise FileNotFoundError("restored dataset has no sparse/0")

    if keep_images is not None and keep_images.exists():
        if not (cfg.dataset_dir / "images").exists():
            shutil.move(str(keep_images), str(cfg.dataset_dir / "images"))
        else:
            shutil.rmtree(keep_images, ignore_errors=True)

    n_labels = len(list((cfg.dataset_dir / "semantic_composite").glob("*.npy")))
    pre = _dataset_preflight(cfg)
    _atomic_json(marker, {"source": source_id, "labels": n_labels,
                          "preflight": pre, "restored": now_iso()})
    _log(f"dataset ready: {cfg.dataset_dir} | labels={n_labels} | "
         f"camera={pre.get('width')}x{pre.get('height')} | "
         f"unique_ids={pre.get('unique_ids')}")


def _dataset_preflight(cfg: Config) -> Dict[str, Any]:
    try:
        import numpy as np
        from worldsplat_prune.prep import scene_io as sio
        scene = sio.load_colmap_scene(cfg.dataset_dir / "sparse" / "0")
        c = scene.cameras[0]
        labels = sorted((cfg.dataset_dir / "semantic_composite").glob("*.npy"))
        unique_ids = None
        if labels:
            unique_ids = int(len(np.unique(np.load(labels[0]))))
        if unique_ids is not None and unique_ids > 64:
            _log("warning: labels have >64 unique ids; the notebook vote "
                 "histogram can grow to N x K and OOM. The notebook used "
                 "class-only maps.")
        return {"width": int(c.width), "height": int(c.height),
                "cameras": len(scene.cameras), "unique_ids": unique_ids}
    except Exception as exc:
        _log(f"warning: dataset preflight failed: {exc}")
        return {}


def _ensure_cfg_args(cfg: Config) -> None:
    # Notebook cell 22 (written before arms here so pruned output dirs carry it
    # for cell 25 evaluation).
    code = (
        "import sys\n"
        "from worldsplat_prune.prep.citygaussian import write_cfg_args\n"
        "write_cfg_args(sys.argv[1], source_path=sys.argv[2],"
        " sh_degree=3, resolution=1)\n"
    )
    p = subprocess.run([cfg.python, "-c", code, str(cfg.model_dir),
                        str(cfg.dataset_dir)], cwd=str(REPO_ROOT),
                       env=cfg.env(), text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError("write_cfg_args failed:\n" + _tail(p.stderr, 40))


def _ensure_base_link(cfg: Config) -> None:
    link = cfg.run_output / cfg.model_scene
    if link.exists() or link.is_symlink():
        return
    link.symlink_to(cfg.model_dir, target_is_directory=True)
    _log(f"linked manifest base: {link} -> {cfg.model_dir}")


def _find_ply(model_dir: Path) -> Optional[Path]:
    plys = [p for p in model_dir.glob("point_cloud/iteration_*/point_cloud.ply")
            if p.is_file() and p.stat().st_size > 1024]
    if not plys:
        return None

    def _it(p: Path) -> int:
        try:
            return int(p.parent.name.rsplit("_", 1)[-1])
        except ValueError:
            return -1

    return max(plys, key=_it)


def _model_identity(cfg: Config) -> Dict[str, Any]:
    ply = _find_ply(cfg.model_dir)
    if ply is None:
        raise FileNotFoundError(f"no PLY in {cfg.model_dir}")
    st = ply.stat()
    return {"path": str(ply), "size": int(st.st_size),
            "sha256": _sha256_file(ply)}


def _apply_meta_change(cfg: Config, state: State, meta: dict) -> None:
    old = state.data.get("run_meta") or {}
    changed = []
    for key in ("algorithm", "model_sha", "dataset"):
        if old.get(key) and meta.get(key) and old[key] != meta[key]:
            changed.append(key)
    state.data["run_meta"] = meta
    if changed:
        _log("environment changed: " + ", ".join(changed))
        for uid, rec in state.data.get("units", {}).items():
            if rec.get("state") == "done":
                rec["state"] = "pending"
                rec["reason"] = "environment-changed: " + ", ".join(changed)
        state.save()
    else:
        state.save()


def setup(cfg: Config, state: Optional[State] = None) -> Tuple[State, dict]:
    state = state or State(cfg)
    _ensure_drive(cfg)
    _log(f"setup: git {_git_sha() or '?'} | algorithm "
         f"{_algorithm_fingerprint()[:12]}")
    _log(f"setup: free {shutil.disk_usage(cfg.run_root).free / 2**30:.1f} GiB")
    _ensure_extensions(cfg)
    _ensure_model(cfg)
    _ensure_dataset(cfg)
    _ensure_cfg_args(cfg)
    _ensure_base_link(cfg)

    gpu = _python_json(
        "import json,torch;"
        "print(json.dumps({'torch': torch.__version__,"
        "'cuda': torch.version.cuda,"
        "'gpu': torch.cuda.get_device_name(0),"
        "'total': torch.cuda.get_device_properties(0).total_memory}))",
        cwd=REPO_ROOT, env=cfg.env())
    model = _model_identity(cfg)
    source = _source_identity(_dataset_source(cfg))
    meta = {
        "algorithm": _algorithm_fingerprint(),
        "git_sha": _git_sha(),
        "gpu": gpu,
        "model_sha": model["sha256"],
        "model_size": model["size"],
        "dataset": source,
        "dataset_dir": str(cfg.dataset_dir),
        "model_dir": str(cfg.model_dir),
        "prepared": now_iso(),
    }
    _atomic_json(cfg.job_drive / "run_meta.json", meta)
    _apply_meta_change(cfg, state, meta)
    _log(f"setup complete: GPU {gpu.get('gpu')} | "
         f"{gpu.get('total', 0) / 2**30:.1f} GiB")
    return state, meta


def _git_sha() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True).strip()
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# commands / artifacts                                                          #
# --------------------------------------------------------------------------- #
def _base_dir(cfg: Config, spec: Any) -> Path:
    return cfg.run_output / spec.base


def _pruned_dir(cfg: Config, spec: Any) -> Path:
    name = (f"{spec.prune_run_id}_{spec.tag}" if getattr(spec, "tag", "")
            else spec.prune_run_id)
    return cfg.run_output / name


def _cmd_for_unit(cfg: Config, unit: Unit) -> List[str]:
    from experiments.runs import build_prune_cmd, build_recover_cmd

    if unit.kind == "select":
        return build_prune_cmd(
            unit.spec, _base_dir(cfg, unit.spec), unit.out_local,
            source_path=str(cfg.dataset_dir), python=cfg.python)
    if unit.kind == "recover":
        return build_recover_cmd(
            unit.spec, _base_dir(cfg, unit.spec),
            _pruned_dir(cfg, unit.spec), unit.out_local,
            source_path=str(cfg.dataset_dir), python=cfg.python)
    if unit.kind == "eval_original":
        return [cfg.python, "eval_worldsplat.py",
                "-m", str(cfg.model_dir),
                "--source_path", str(cfg.dataset_dir),
                "--label_adapter", "composite",
                "--iteration", "30000",
                "--boundary_band", "4",
                "--classes", "2,3,4",
                "--backend", "gsplat",
                "--no_images",
                "--json_out", str(unit.out_local)]
    if unit.kind == "metrics":
        return []  # handled in-process by experiments.metrics
    raise ValueError(unit.kind)


def _output_cfg_args(cfg: Config, unit: Unit) -> None:
    if unit.out_local is None or not unit.out_local.exists():
        return
    dst = unit.out_local / "cfg_args"
    if dst.exists():
        return
    src = cfg.model_dir / "cfg_args"
    if src.exists():
        shutil.copy2(src, dst)


def _expected_local(cfg: Config, unit: Unit) -> List[Path]:
    if unit.kind == "eval_original":
        return [unit.out_local]
    if unit.kind == "metrics":
        return []
    base = unit.out_local
    if base is None:
        return []
    _output_cfg_args(cfg, unit)
    if unit.kind == "select":
        paths = [base / "prune_report.json", base / "keep_indices.npy",
                 base / "keep_mask.npy", base / "vote_bundle.npz"]
    else:
        paths = [base / "recovery_report.json", base / "keep_indices.npy"]
    paths.extend(base.glob("point_cloud/iteration_*/point_cloud.ply"))
    return paths


def _validate(paths: Sequence[Path]) -> List[str]:
    bad = []
    for p in paths:
        try:
            if not p.exists() or p.stat().st_size == 0:
                bad.append(f"missing/empty: {p}")
            elif p.suffix == ".json":
                json.loads(p.read_text())
            elif p.suffix == ".ply" and p.stat().st_size < 1024:
                bad.append(f"truncated PLY: {p}")
        except (OSError, ValueError) as exc:
            bad.append(f"{p}: {exc}")
    return bad


def _local_ok(cfg: Config, unit: Unit) -> bool:
    if unit.kind == "metrics":
        return _metrics_has(cfg, unit.run_key)
    if unit.kind in ("select", "recover") and _find_ply(unit.out_local) is None:
        return False
    return not _validate(_expected_local(cfg, unit))


def _drive_ok(cfg: Config, unit: Unit) -> bool:
    if unit.kind == "metrics":
        return _metrics_has(cfg, unit.run_key)
    if unit.out_drive is None:
        return False
    if unit.kind == "eval_original":
        return not _validate([unit.out_drive])
    if unit.kind in ("select", "recover") and _find_ply(unit.out_drive) is None:
        return False
    return not _validate([unit.out_drive / p.relative_to(unit.out_local)
                          for p in _expected_local(cfg, unit)
                          if p.is_relative_to(unit.out_local)])


def _unit_fingerprint(cfg: Config, state: State, unit: Unit) -> str:
    meta = state.data.get("run_meta", {})
    payload = {
        "cmd": _cmd_for_unit(cfg, unit) if unit.kind != "metrics"
        else ["metrics", unit.run_key],
        "algorithm": meta.get("algorithm"),
        "model_sha": meta.get("model_sha"),
        "dataset": meta.get("dataset"),
    }
    return _sha256_text(_canonical(payload))


def _metrics_has(cfg: Config, run_key: str) -> bool:
    path = cfg.metrics_local
    if not path.exists():
        return False
    with open(path, newline="") as f:
        return any(row.get("Run ID") == run_key for row in csv.DictReader(f))


def _row_count(cfg: Config) -> int:
    if not cfg.metrics_local.exists():
        return 0
    with open(cfg.metrics_local, newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def _is_done(cfg: Config, state: State, unit: Unit) -> bool:
    rec = state.unit(unit.uid)
    if rec.get("state") != "done":
        return False
    if rec.get("fingerprint") != _unit_fingerprint(cfg, state, unit):
        return False
    return _local_ok(cfg, unit) or _drive_ok(cfg, unit)


# --------------------------------------------------------------------------- #
# copy / sync                                                                   #
# --------------------------------------------------------------------------- #
def _copy_file(src: Path, dst: Path) -> Dict[str, Any]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp.{os.getpid()}")
    h = hashlib.sha256()
    size = 0
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        for block in iter(lambda: fi.read(8 * 1024 * 1024), b""):
            h.update(block)
            fo.write(block)
            size += len(block)
        fo.flush()
        with contextlib.suppress(OSError):
            os.fsync(fo.fileno())
    try:
        os.replace(tmp, dst)
    except OSError:
        if dst.exists():
            dst.unlink()
        shutil.move(tmp, dst)
    return {"size": size, "sha256": h.hexdigest(),
            "mtime_ns": int(src.stat().st_mtime_ns)}


def sync_tree(src: Path, dst: Path,
              previous: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    previous = previous or {}
    manifest: Dict[str, Any] = {}
    if not src.exists():
        return manifest
    for p in sorted(src.rglob("*")):
        if not p.is_file() or ".tmp." in p.name:
            continue
        rel = p.relative_to(src).as_posix()
        target = dst / rel
        old = previous.get(rel) or {}
        try:
            same = (target.exists()
                    and target.stat().st_size == p.stat().st_size
                    and old.get("mtime_ns") == p.stat().st_mtime_ns)
        except OSError:
            same = False
        manifest[rel] = old if same else _copy_file(p, target)
    return manifest


def copy_missing(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    for p in sorted(src.rglob("*")):
        if not p.is_file() or ".tmp." in p.name:
            continue
        target = dst / p.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            if target.exists() and target.stat().st_size == p.stat().st_size:
                continue
        except OSError:
            pass
        tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
        shutil.copy2(p, tmp)
        os.replace(tmp, target)


def _sync_unit(cfg: Config, state: State, unit: Unit) -> None:
    if unit.kind in ("metrics", "eval_original"):
        return
    previous = state.unit(unit.uid).get("manifest") or {}
    manifest = sync_tree(unit.out_local, unit.out_drive, previous)
    state.update(unit.uid, manifest=manifest, synced=True)


def _ensure_local(cfg: Config, unit: Unit) -> bool:
    if unit.kind == "metrics":
        return True
    if _local_ok(cfg, unit):
        return True
    if unit.kind == "eval_original":
        if unit.out_drive.exists():
            unit.out_local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(unit.out_drive, unit.out_local)
            return _local_ok(cfg, unit)
        return False
    if unit.out_drive.exists():
        copy_missing(unit.out_drive, unit.out_local)
    return _local_ok(cfg, unit)


def _prepare_unit(cfg: Config, state: State, unit: Unit) -> bool:
    if unit.kind in ("metrics", "eval_original"):
        if not (cfg.dataset_dir / "images").exists():
            _log(f"warning: {cfg.dataset_dir}/images is missing; notebook "
                 "cell 24/25 load GT frames on demand. Restore images or skip "
                 "eval/metrics.")
            return False
    if unit.kind == "metrics":
        dep_kind = "recover" if unit.deps[0].startswith("recover:") else "select"
        dep = Unit(uid=unit.deps[0], kind=dep_kind, spec=unit.spec,
                   out_local=cfg.run_output / unit.run_key,
                   out_drive=cfg.out_drive / unit.run_key)
        if not _ensure_local(cfg, dep):
            return False
        # Evaluation needs cfg_args in the model dir; the notebook wrote it on
        # the base model (cell 22) and prune_model copies it when present.
        _output_cfg_args(cfg, dep)
    return True


# --------------------------------------------------------------------------- #
# metrics CSV                                                                   #
# --------------------------------------------------------------------------- #
def _restore_metrics(cfg: Config) -> None:
    if cfg.metrics_drive.exists() and not cfg.metrics_local.exists():
        cfg.metrics_local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cfg.metrics_drive, cfg.metrics_local)


def _sync_metrics(cfg: Config) -> None:
    if cfg.metrics_local.exists():
        _copy_file(cfg.metrics_local, cfg.metrics_drive)


def _dedupe_metrics(cfg: Config) -> None:
    if not cfg.metrics_local.exists():
        return
    with open(cfg.metrics_local, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = list(reader)
    keep: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for row in rows:
        key = row.get("Run ID") or ""
        if key not in keep:
            order.append(key)
        keep[key] = row
    if len(keep) == len(rows):
        return
    import io
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=fields)
    w.writeheader()
    for key in order:
        w.writerow(keep[key])
    _atomic_text(cfg.metrics_local, s.getvalue())
    _sync_metrics(cfg)
    _log(f"deduplicated metrics.csv ({len(rows)} -> {len(keep)} rows)")


# --------------------------------------------------------------------------- #
# run / heartbeat / status                                                      #
# --------------------------------------------------------------------------- #
class Heartbeat(threading.Thread):
    def __init__(self, cfg: Config, interval: int = 5):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.interval = interval
        self.stop_event = threading.Event()
        self.current: Optional[str] = None
        self.started: Optional[str] = None
        self.lock = threading.Lock()

    def set_unit(self, uid: Optional[str]) -> None:
        with self.lock:
            self.current = uid
            self.started = now_iso() if uid else None
        self._write()

    def _write(self) -> None:
        with self.lock:
            payload = {"session": self.cfg.tag, "host": _hostname(),
                       "pid": os.getpid(), "heartbeat": now_iso(),
                       "unit": self.current, "unit_started": self.started,
                       "state": "running"}
        for path in (self.cfg.runner_drive,
                     self.cfg.job_local / "runner.json"):
            try:
                _atomic_json(path, payload)
            except OSError:
                pass

    def run(self) -> None:
        self._write()
        while not self.stop_event.wait(self.interval):
            self._write()
            with self.lock:
                unit = self.current
            if unit:
                print(f"[heartbeat] {unit} @ {now_iso()}", flush=True)

    def stop(self) -> None:
        self.stop_event.set()
        payload = {"session": self.cfg.tag, "host": _hostname(),
                   "pid": os.getpid(), "heartbeat": now_iso(),
                   "unit": None, "unit_started": None, "state": "stopped"}
        with contextlib.suppress(OSError):
            _atomic_json(self.cfg.runner_drive, payload)


class RunnerLock:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.fd: Optional[int] = None

    def __enter__(self) -> "RunnerLock":
        _ensure_dir(self.cfg.job_local)
        self.fd = os.open(str(self.cfg.lock_local), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError(
                f"another supervisor holds {self.cfg.lock_local}.\n"
                "Stop the old session first: ./scripts/colab_sciart.sh stop "
                "or colab stop -s <session>, then resume.")
        existing = _read_json(self.cfg.runner_drive, default={}) or {}
        hb = _parse_time(existing.get("heartbeat"))
        if existing.get("state") == "stopped":
            hb = None
        if (hb and time.time() - hb < self.cfg.stale_after
                and existing.get("pid") != os.getpid()):
            if not self.cfg.force:
                raise RuntimeError(
                    f"another runner heartbeat is {int(time.time() - hb)}s old "
                    f"on {existing.get('host')} (unit {existing.get('unit')}). "
                    "Stop it or use --force.")
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None


def _unit_log(cfg: Config, unit: Unit) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", unit.uid)
    return cfg.logs_local / f"{safe}.log"


def _run_live(cfg: Config, cmd: Sequence[str], log_path: Path) -> int:
    env = cfg.env()
    _log("$ " + " ".join(str(c) for c in cmd))
    with open(log_path, "w", encoding="utf-8", buffering=1) as log:
        p = subprocess.Popen(list(cmd), cwd=str(REPO_ROOT), env=env,
                             stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True,
                             bufsize=1, start_new_session=True)
        assert p.stdout is not None
        for line in p.stdout:
            log.write(line)
            print(line, end="", flush=True)
        return p.wait()


def _copy_log(cfg: Config, unit: Unit) -> None:
    src = _unit_log(cfg, unit)
    if not src.exists():
        return
    with contextlib.suppress(OSError):
        _copy_file(src, cfg.logs_drive / src.name)


def _write_status(cfg: Config, state: State, current: Optional[Unit] = None) -> None:
    units = state.data.get("units", {})
    counts: Dict[str, int] = {}
    for rec in units.values():
        k = str(rec.get("state", "pending"))
        counts[k] = counts.get(k, 0) + 1
    runner = _read_json(cfg.runner_drive, default={}) or {}
    lines = [
        "# SciArt job status", "",
        f"- Tag: `{cfg.tag}` | phase: `{cfg.phase}`",
        f"- Updated: {now_iso()}",
        f"- Host: {_hostname()} | heartbeat: {runner.get('heartbeat', '-')}",
        f"- Current: `{runner.get('unit') or '-'}`",
        f"- Done: {counts.get('done', 0)} | failed: {counts.get('failed', 0)} "
        f"| pending: {counts.get('pending', 0)} | running: {counts.get('running', 0)}",
        "", "| unit | state | duration | attempts | error |",
        "|---|---|---|---|---|",
    ]
    for uid in sorted(units):
        rec = units[uid]
        err = str(rec.get("error") or "").replace("|", "\\|")[:160]
        lines.append(f"| `{uid}` | {rec.get('state', 'pending')} | "
                     f"{_fmt_seconds(rec.get('duration_s'))} | "
                     f"{rec.get('attempts', 0)} | {err} |")
    lines += ["", "```bash", "python scripts/sciart_job.py run --resume",
              "```", ""]
    text = "\n".join(lines)
    for path in (cfg.status_drive, cfg.status_local):
        with contextlib.suppress(OSError):
            _atomic_text(path, text)


def _run_metrics(cfg: Config, unit: Unit) -> int:
    from experiments.metrics import extract_coverage_run, extract_recover_run
    os.environ.update(cfg.env())
    _restore_metrics(cfg)
    if unit.deps and unit.deps[0].startswith("recover:"):
        extract_recover_run(unit.spec.run_id, tag=cfg.tag,
                            csv_path=cfg.metrics_local,
                            home_dir=str(cfg.run_root), skip_prepare=True)
    else:
        extract_coverage_run(unit.spec.run_id, tag=cfg.tag,
                             csv_path=cfg.metrics_local,
                             home_dir=str(cfg.run_root), skip_prepare=True)
    if not _metrics_has(cfg, unit.run_key):
        raise RuntimeError(f"metrics command did not append {unit.run_key}")
    _sync_metrics(cfg)
    return 0


def _run_one(cfg: Config, state: State, unit: Unit,
             heartbeat: Heartbeat) -> bool:
    state.update(unit.uid, state="running", started=now_iso(), error=None,
                 attempts=int(state.unit(unit.uid).get("attempts", 0)) + 1,
                 fingerprint=_unit_fingerprint(cfg, state, unit))
    state.save()
    heartbeat.set_unit(unit.uid)
    _write_status(cfg, state, unit)
    t0 = time.time()
    try:
        if unit.kind == "metrics":
            _run_metrics(cfg, unit)
        else:
            cmd = _cmd_for_unit(cfg, unit)
            rc = _run_live(cfg, cmd, _unit_log(cfg, unit))
            if rc != 0:
                raise subprocess.CalledProcessError(rc, cmd)
            if unit.kind == "eval_original":
                if not unit.out_local.exists():
                    raise RuntimeError("eval_original did not write JSON")
                _copy_file(unit.out_local, unit.out_drive)
            else:
                bad = _validate(_expected_local(cfg, unit))
                if bad:
                    raise RuntimeError("missing local artifacts: " + "; ".join(bad))
                _sync_unit(cfg, state, unit)
                bad = _validate(_expected_local(cfg, unit))
                if bad:
                    raise RuntimeError("missing artifacts after sync: " + "; ".join(bad))
        _copy_log(cfg, unit)
        state.update(unit.uid, state="done", finished=now_iso(),
                     duration_s=round(time.time() - t0, 1), error=None)
        state.save()
        _write_status(cfg, state)
        _log(f"done {unit.uid} in {_fmt_seconds(time.time() - t0)}")
        return True
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        _log(f"FAILED {unit.uid}: {msg}")
        print(traceback.format_exc(limit=4), flush=True)
        _copy_log(cfg, unit)
        state.update(unit.uid, state="failed", finished=now_iso(),
                     duration_s=round(time.time() - t0, 1), error=msg)
        state.save()
        _write_status(cfg, state)
        return False
    finally:
        heartbeat.set_unit(None)


def _deps_ok(state: State, unit: Unit) -> bool:
    return all(state.unit(d).get("state") == "done" for d in unit.deps)


def _adopt(cfg: Config, state: State, unit: Unit) -> bool:
    """Adopt notebook outputs already on Drive/local, without rerunning."""
    if unit.kind == "metrics":
        _restore_metrics(cfg)
        if _metrics_has(cfg, unit.run_key):
            state.update(unit.uid, state="done", adopted=True, error=None,
                         fingerprint=_unit_fingerprint(cfg, state, unit),
                         finished=now_iso())
            return True
        return False
    if not (_local_ok(cfg, unit) or _drive_ok(cfg, unit)):
        return False
    if not _local_ok(cfg, unit) and not _ensure_local(cfg, unit):
        return False
    state.update(unit.uid, state="done", adopted=True, error=None,
                 fingerprint=_unit_fingerprint(cfg, state, unit),
                 finished=now_iso())
    _log(f"adopted existing notebook output: {unit.uid}")
    return True


def cmd_setup(cfg: Config, args: argparse.Namespace) -> int:
    with RunnerLock(cfg):
        state = State(cfg)
        state, meta = setup(cfg, state)
        _write_status(cfg, state)
    print(json.dumps(meta, indent=2))
    return 0


def cmd_status(cfg: Config, args: argparse.Namespace) -> int:
    state = State(cfg)
    units = build_units(cfg)
    if getattr(args, "json", False):
        print(json.dumps(state.snapshot(), indent=2))
        return 0
    print(f"tag={cfg.tag} phase={cfg.phase} units={len(units)}")
    for u in units:
        rec = state.unit(u.uid)
        print(f"{u.uid:44s} {str(rec.get('state', 'pending')):9s} "
              f"{_fmt_seconds(rec.get('duration_s')):>8s} "
              f"{str(rec.get('error') or '')[:100]}")
    _write_status(cfg, state)
    return 0


def cmd_run(cfg: Config, args: argparse.Namespace) -> int:
    state = State(cfg)
    if cfg.dry_run:
        for u in select_units(cfg, build_units(cfg)):
            if u.kind == "metrics":
                print(f"{u.uid}: metrics via extract_* (in-process)")
            else:
                print(f"{u.uid}: {' '.join(_cmd_for_unit(cfg, u))}")
        return 0

    heartbeat = Heartbeat(cfg)
    ok = True
    with RunnerLock(cfg):
        state = State(cfg)
        heartbeat.start()
        try:
            heartbeat.set_unit("setup")
            _log("starting setup")
            state, _ = setup(cfg, state)
            _write_status(cfg, state)
            _restore_metrics(cfg)
            units = select_units(cfg, build_units(cfg))
            if not (cfg.dataset_dir / "images").exists():
                kept = []
                for u in units:
                    if u.kind in ("eval_original", "metrics"):
                        if _is_done(cfg, state, u) or _adopt(cfg, state, u):
                            kept.append(u)
                        else:
                            _log(f"skipping {u.uid}: dataset/images missing")
                    else:
                        kept.append(u)
                units = kept
            if not units:
                _log("no units selected")
                return 0
            _log(f"selected {len(units)} units for phase {cfg.phase}")
            for u in units:
                if not state.unit(u.uid):
                    state.update(u.uid, state="pending")
                _log(f"  {u.uid}")
            state.save()
            _write_status(cfg, state)

            # Adopt the notebook's existing outputs before doing any work.
            for u in units:
                if _is_done(cfg, state, u):
                    _log(f"skip {u.uid} (done)")
                    continue
                if _adopt(cfg, state, u):
                    continue
            state.save()

            heartbeat.set_unit(None)
            for u in units:
                if _is_done(cfg, state, u):
                    _log(f"skip {u.uid} (done)")
                    continue
                if not _deps_ok(state, u):
                    state.update(u.uid, state="blocked",
                                 error="dependency not done")
                    state.save()
                    _log(f"blocked {u.uid}")
                    ok = False
                    continue
                if not _prepare_unit(cfg, state, u):
                    state.update(u.uid, state="blocked",
                                 error="local prerequisites unavailable")
                    state.save()
                    _log(f"blocked {u.uid}: prerequisites")
                    ok = False
                    continue
                if not _run_one(cfg, state, u, heartbeat):
                    if int(state.unit(u.uid).get("attempts", 0)) < 2:
                        _log(f"retrying {u.uid} once")
                        if _run_one(cfg, state, u, heartbeat):
                            continue
                    ok = False
                    if not cfg.keep_going:
                        break
        except KeyboardInterrupt:
            _log("interrupted; state saved")
            raise
        finally:
            heartbeat.stop()
            _dedupe_metrics(cfg)
            state.save()
            _write_status(cfg, state)
    return 0 if ok else 1


def cmd_sync(cfg: Config, args: argparse.Namespace) -> int:
    state = State(cfg)
    _ensure_drive(cfg)
    with RunnerLock(cfg):
        state = State(cfg)
        for u in build_units(cfg):
            if u.kind in ("metrics", "eval_original"):
                continue
            if _local_ok(cfg, u) and not _drive_ok(cfg, u):
                _log(f"sync {u.uid}")
                _sync_unit(cfg, state, u)
            _copy_log(cfg, u)
        _sync_metrics(cfg)
        state.save()
        _write_status(cfg, state)
    return 0


def cmd_eval(cfg: Config, args: argparse.Namespace) -> int:
    # The notebook has two eval paths: cell 24 eval_original and cell 25 metrics.
    cfg.only = tuple(getattr(args, "only", ()) or ())
    return cmd_run(cfg, args)


def cmd_aggregate(cfg: Config, args: argparse.Namespace) -> int:
    _restore_metrics(cfg)
    _dedupe_metrics(cfg)
    _sync_metrics(cfg)
    print(f"metrics rows: {_row_count(cfg)} -> {cfg.metrics_drive}")
    return 0


def cmd_supervise(cfg: Config, args: argparse.Namespace) -> int:
    return cmd_run(cfg, args)


# --------------------------------------------------------------------------- #
# CLI                                                                           #
# --------------------------------------------------------------------------- #
def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--drive-home", default=None)
    p.add_argument("--run-root", default=None)
    p.add_argument("--model-scene", default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--branch", default=None)
    p.add_argument("--repo-url", default=None)
    p.add_argument("--dataset-source", default=None,
                   help="prepared dataset directory or zip override")
    p.add_argument("--with-images", action="store_true",
                   help="restore dataset/images for eval/metrics")
    p.add_argument("--force-dataset", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--stale-after", type=int, default=300)
    p.add_argument("--dry-run", action="store_true")


def _add_run_opts(p: argparse.ArgumentParser) -> None:
    p.add_argument("--phase", default=None,
                   choices=["smoke", "tier0", "tier1", "full", "selection",
                            "recovery"])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--keep-going", action="store_true")
    p.add_argument("--max-units", type=int, default=0)
    p.add_argument("--only", action="append", default=[])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Resume/save layer for Prune_SciArt.ipynb")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("setup")
    _add_common(p)
    p.set_defaults(func=cmd_setup)

    p = sub.add_parser("run")
    _add_common(p)
    _add_run_opts(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("supervise")
    _add_common(p)
    _add_run_opts(p)
    p.set_defaults(func=cmd_supervise)

    p = sub.add_parser("status")
    _add_common(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("sync")
    _add_common(p)
    p.set_defaults(func=cmd_sync)

    p = sub.add_parser("eval")
    _add_common(p)
    _add_run_opts(p)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("aggregate")
    _add_common(p)
    p.set_defaults(func=cmd_aggregate)

    args = parser.parse_args(argv)
    if getattr(args, "only", None) and isinstance(args.only, str):
        args.only = [args.only]
    if getattr(args, "only", None):
        vals = []
        for item in args.only:
            vals.extend(x for x in str(item).split(",") if x)
        args.only = vals
    cfg = config_from_args(args)
    return int(args.func(cfg, args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
