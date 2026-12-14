#!/usr/bin/env python3
"""Resumable supervisor for the SciArt pruning/recovery grid.

The unit of work is a *run arm*, not a notebook cell.  Every unit writes its
artifacts to local scratch, is synced to Drive, and only then marked ``done`` in
a state file on Drive.  A lost Colab VM therefore costs at most the unit that
was running.

Typical use on a Colab VM (from the repo root)::

    python scripts/sciart_job.py setup
    python scripts/sciart_job.py run --phase tier0 --resume
    python scripts/sciart_job.py status
    python scripts/sciart_job.py sync
    python scripts/sciart_job.py eval --all
    python scripts/sciart_job.py aggregate

or, from a local machine through the official Colab CLI::

    colab exec -s sciart --timeout 0 -f scripts/sciart_bootstrap.py

Layout (all paths relative to ``SCIART_DRIVE_HOME`` and ``SCIART_RUN_ROOT``)::

    <drive>/sciart/prune_runs/<run>_<tag>/   # PLYs, reports, indices
    <drive>/sciart/job/state.json            # authoritative resume ledger
    <drive>/sciart/job/status.md             # human dashboard
    <drive>/sciart/job/manifest.json          # sha256 + sizes
    <drive>/sciart/job/cache/vote/<group>/   # shared vote bundles
    <drive>/sciart/job/eval/<run>.json       # one eval record per arm
    <drive>/sciart/job/logs/<unit>.log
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

from worldsplat_prune import vote_cache as vc

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DRIVE_HOME = Path("/content/drive/MyDrive/Magister/Thesis/Script")
DEFAULT_RUN_ROOT = Path("/content/sciart")
DEFAULT_MODEL_SCENE = "sciart_c9_r4"
DEFAULT_TAG = "sciart"
DEFAULT_BRANCH = "simplify/paper-method"
DEFAULT_REPO_URL = "https://github.com/satyaba/worldsplat-prune.git"
# The real repository URL is read from the existing clone when available; the
# fallback above is only used if git metadata is unavailable.
REPO_URL_FALLBACK = DEFAULT_REPO_URL

EDITABLE_EXTS = {".ply", ".npy", ".npz", ".json", ".txt", ".log", ".md"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

UNITS_PRIORITY = {"vote": 0, "select": 10, "recover": 20, "eval": 30}


# --------------------------------------------------------------------------- #
# small utilities                                                               #
# --------------------------------------------------------------------------- #
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _canonical(obj: Any) -> str:
    return vc.canonical_json(obj)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    try:
        os.replace(tmp, path)
    except OSError:
        if path.exists():
            path.unlink()
        shutil.move(tmp, path)


def _atomic_json(path: Path, obj: Any) -> None:
    vc.atomic_write_json(path, obj)


def _log(msg: str) -> None:
    print(f"[sciart] {msg}", flush=True)


def _fmt_seconds(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def _parse_time(value: Any) -> Optional[float]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return None


def _tail(text: str, n: int = 40) -> str:
    lines = (text or "").splitlines()
    return "\n".join(lines[-n:])


def _sh(cmd: Sequence[str], *, cwd: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None, check: bool = True,
        capture: bool = True, quiet: bool = False) -> subprocess.CompletedProcess:
    printable = " ".join(str(c) for c in cmd)
    _log(f"$ {printable}")
    if capture:
        p = subprocess.run(list(cmd), cwd=str(cwd) if cwd else None,
                           env=env, text=True, capture_output=True)
        if p.stdout and not quiet:
            print(_tail(p.stdout, 20), flush=True)
        if p.stderr and not quiet:
            print(_tail(p.stderr, 20), flush=True)
    else:
        p = subprocess.run(list(cmd), cwd=str(cwd) if cwd else None, env=env,
                           text=True)
    if check and p.returncode != 0:
        raise subprocess.CalledProcessError(p.returncode, list(cmd),
                                            p.stdout, p.stderr)
    return p


def _python_json(code: str, *, cwd: Optional[Path] = None,
                 env: Optional[Dict[str, str]] = None) -> Any:
    p = subprocess.run([sys.executable, "-c", code], cwd=str(cwd) if cwd else None,
                       env=env, text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(_tail(p.stderr or p.stdout, 40))
    return json.loads(p.stdout.strip().splitlines()[-1])


def _repo_url() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "remote", "get-url", "origin"],
            text=True).strip() or REPO_URL_FALLBACK
    except Exception:
        return REPO_URL_FALLBACK


def _git_sha(cwd: Path = REPO_ROOT) -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "-C", str(cwd), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def _hostname() -> str:
    return socket.gethostname()


# --------------------------------------------------------------------------- #
# configuration / paths                                                         #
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
    with_images: bool = True
    min_free_gb: float = 20.0
    stale_after: int = 300
    keep_going: bool = False
    force: bool = False
    force_eval: bool = False
    keep_done: bool = False
    dry_run: bool = False
    max_units: int = 0
    only: Tuple[str, ...] = ()
    update_repo: bool = False
    dataset_source: Optional[Path] = None
    force_dataset: bool = False
    python: str = sys.executable

    # filled by setup
    model_dir: Path = field(init=False)
    dataset_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.drive_home = Path(self.drive_home).expanduser()
        self.run_root = Path(self.run_root).expanduser()
        self.model_dir = self.run_root / self.model_scene
        self.dataset_dir = self.run_root / "dataset"

    # --- derived paths ----------------------------------------------------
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
    def cache_local(self) -> Path:
        return self.job_local / "cache" / "vote"

    @property
    def cache_drive(self) -> Path:
        return self.job_drive / "cache" / "vote"

    @property
    def eval_drive(self) -> Path:
        return self.job_drive / "eval"

    @property
    def logs_drive(self) -> Path:
        return self.job_drive / "logs"

    @property
    def logs_local(self) -> Path:
        return self.job_local / "logs"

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
    def manifest_drive(self) -> Path:
        return self.job_drive / "manifest.json"

    @property
    def status_drive(self) -> Path:
        return self.job_drive / "status.md"

    @property
    def status_local(self) -> Path:
        return self.job_local / "status.md"

    @property
    def metrics_drive(self) -> Path:
        return self.job_drive / "metrics.csv"

    @property
    def metrics_out(self) -> Path:
        return self.out_drive / "metrics.csv"

    @property
    def lock_local(self) -> Path:
        return self.job_local / "runner.lock"

    @property
    def eval_classes(self) -> Tuple[int, ...]:
        raw = os.environ.get("SCIART_EVAL_CLASSES", "2,3,4")
        return tuple(int(x) for x in raw.split(",") if x.strip())

    @property
    def eval_protocol(self) -> dict:
        return {
            "script": "eval_worldsplat.py",
            "no_images": True,
            "backend": os.environ.get("SCIART_EVAL_BACKEND", "gsplat"),
            "boundary_band": int(os.environ.get("SCIART_EVAL_BAND", "4")),
            "classes": list(self.eval_classes),
            "lpips_net": os.environ.get("SCIART_EVAL_LPIPS", "vgg"),
            "skip_train": False,
            "skip_test": False,
            "iteration": -1,
        }

    def env(self) -> Dict[str, str]:
        env = os.environ.copy()
        env.update({
            "HOME_DIR": str(self.run_root),
            "SCIART_DRIVE_HOME": str(self.drive_home),
            "SCIART_RUN_ROOT": str(self.run_root),
            "SCIART_DATASET": str(self.dataset_dir),
            "DATASET_DIR": str(self.dataset_dir),
            "PYTHONUNBUFFERED": "1",
        })
        return env


def config_from_args(args: argparse.Namespace) -> Config:
    drive_home = Path(
        args.drive_home
        or os.environ.get("SCIART_DRIVE_HOME")
        or DEFAULT_DRIVE_HOME)
    run_root = Path(
        args.run_root
        or os.environ.get("SCIART_RUN_ROOT")
        or DEFAULT_RUN_ROOT)
    cfg = Config(
        drive_home=drive_home,
        run_root=run_root,
        model_scene=args.model_scene or os.environ.get(
            "SCIART_MODEL_SCENE", DEFAULT_MODEL_SCENE),
        tag=args.tag or os.environ.get("SCIART_TAG", DEFAULT_TAG),
        phase=getattr(args, "phase", None) or os.environ.get(
            "SCIART_PHASE", "tier0"),
        branch=args.branch or os.environ.get("SCIART_BRANCH", DEFAULT_BRANCH),
        repo_url=args.repo_url or os.environ.get(
            "SCIART_REPO_URL", _repo_url()),
        with_images=bool(getattr(args, "with_images", True)),
        min_free_gb=float(getattr(args, "min_free_gb", 20.0)),
        stale_after=int(getattr(args, "stale_after", 300)),
        keep_going=bool(getattr(args, "keep_going", False)),
        force=bool(getattr(args, "force", False)),
        force_eval=bool(getattr(args, "force_eval", False)),
        keep_done=bool(getattr(args, "keep_done", False)),
        dry_run=bool(getattr(args, "dry_run", False)),
        max_units=int(getattr(args, "max_units", 0) or 0),
        only=tuple(getattr(args, "only", ()) or ()),
        update_repo=bool(getattr(args, "update_repo", False)),
        dataset_source=(
            Path(args.dataset_source).expanduser()
            if getattr(args, "dataset_source", None)
            else (Path(os.environ["SCIART_DATASET_SOURCE"]).expanduser()
                  if os.environ.get("SCIART_DATASET_SOURCE") else None)),
        force_dataset=bool(getattr(args, "force_dataset", False)
                           or os.environ.get("SCIART_FORCE_DATASET") == "1"),
        python=sys.executable,
    )
    if getattr(args, "no_images", None) is False:
        cfg.with_images = False
    return cfg


# --------------------------------------------------------------------------- #
# state                                                                         #
# --------------------------------------------------------------------------- #
class State:
    """Authoritative resume ledger, mirrored to local scratch.

    Drive is authoritative because a fresh VM has no ``/content`` state.  The
    local mirror keeps writes fast and survives a transient Drive hiccup.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.lock = threading.RLock()
        self.data: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        candidates: List[Tuple[str, Dict[str, Any]]] = []
        for path in (self.cfg.state_drive, self.cfg.state_local):
            data = _read_json(path)
            if isinstance(data, dict) and "units" in data:
                candidates.append((str(data.get("updated", "")), data))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            return candidates[-1][1]
        return {
            "version": 1,
            "tag": self.cfg.tag,
            "created": now_iso(),
            "updated": now_iso(),
            "units": {},
        }

    def save(self) -> None:
        with self.lock:
            self.data["updated"] = now_iso()
            for path in (self.cfg.state_drive, self.cfg.state_local):
                try:
                    _atomic_json(path, self.data)
                except OSError as exc:
                    _log(f"warning: could not write state to {path}: {exc}")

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
    vote_slug: Optional[str] = None
    out_local: Optional[Path] = None
    out_drive: Optional[Path] = None
    model_key: Optional[str] = None

    @property
    def run_id(self) -> str:
        return str(getattr(self.spec, "run_id", "") or "")

    @property
    def key(self) -> str:
        return str(getattr(self.spec, "key", "") or self.run_id)


def _effective_edge_tol(spec: Any) -> float:
    return 0.0 if getattr(spec, "arm", "") in ("geometry", "random", "noedge") \
        else float(getattr(spec, "edge_tol", 0.05))


def _vote_group(spec: Any) -> Tuple[Any, ...]:
    """All vote-pass inputs that make two selection arms share a bundle."""
    return (
        str(getattr(spec, "label_adapter", "composite") or "composite"),
        str(getattr(spec, "label_dir", "") or ""),
        bool(getattr(spec, "no_images", False)),
        int(getattr(spec, "min_views", 3)),
        bool(getattr(spec, "occlusion", True)),
        float(getattr(spec, "mask_margin", 0.0)),
        _effective_edge_tol(spec),
        float(getattr(spec, "edge_abs_tol", 0.02)),
        bool(getattr(spec, "edge_occlusion_only", False)),
        str(getattr(spec, "depth_dir", "") or ""),
    )


def _vote_slug(group: Tuple[Any, ...]) -> str:
    digest = _sha256_text(_canonical(group))[:8]
    kind = "edge" if float(group[6]) > 0 else "noedge"
    return f"{kind}_{digest}"


def _eval_uid(run_key: str) -> str:
    return f"eval:{run_key}"


def _select_uid(run_id: str) -> str:
    return f"select:{run_id}"


def _recover_uid(run_id: str) -> str:
    return f"recover:{run_id}"


def build_units(cfg: Config) -> List[Unit]:
    """Build the complete unit graph from the tagged manifest."""
    from experiments.runs import COVERAGE_RUNS, RECOVER_RUNS

    selects = [s for s in COVERAGE_RUNS.values() if s.tag == cfg.tag]
    recovers = [s for s in RECOVER_RUNS.values() if s.tag == cfg.tag]

    groups: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for spec in selects:
        group = _vote_group(spec)
        groups.setdefault(group, {"slug": _vote_slug(group), "spec": spec})

    units: List[Unit] = []
    vote_uid_for_slug: Dict[str, str] = {}
    for group, info in groups.items():
        slug = info["slug"]
        uid = f"vote:{slug}"
        vote_uid_for_slug[slug] = uid
        units.append(Unit(
            uid=uid, kind="vote", spec=info["spec"], vote_slug=slug,
            out_local=cfg.cache_local / slug,
            out_drive=cfg.cache_drive / slug,
        ))

    for spec in selects:
        group = _vote_group(spec)
        slug = groups[group]["slug"]
        units.append(Unit(
            uid=_select_uid(spec.run_id), kind="select", spec=spec,
            deps=(vote_uid_for_slug[slug],), vote_slug=slug,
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

    # Eval every model produced by a selection or recovery arm.  Selection and
    # recovery run IDs are disjoint in the manifest.
    for spec in selects + recovers:
        units.append(Unit(
            uid=_eval_uid(spec.key), kind="eval", spec=spec,
            deps=(_select_uid(spec.run_id) if spec in selects
                  else _recover_uid(spec.run_id),),
            out_drive=cfg.eval_drive / f"{spec.key}.json",
            model_key=spec.key,
        ))

    return units


def _phase_run_ids(cfg: Config) -> Optional[Tuple[str, ...]]:
    phase = cfg.phase
    if phase == "full":
        return None
    if phase == "smoke":
        return ("semantic",)
    if phase == "tier0":
        return ("semantic", "coverage")
    if phase == "tier1":
        return ("semantic", "coverage", "area", "area_vis", "area_vis_red",
                "geometry", "random")
    if phase == "selection":
        return None
    if phase == "recovery":
        return None
    raise ValueError(f"unknown phase {phase!r}")


def _phase_recover_ids(cfg: Config) -> Optional[Tuple[str, ...]]:
    if cfg.phase in ("smoke", "selection"):
        return ()
    if cfg.phase == "tier0":
        return ("coverage_rec_grow1", "semantic_rec_grow")
    if cfg.phase == "tier1":
        return ("coverage_rec_grow1", "semantic_rec_grow",
                "coverage_rec_grow")
    if cfg.phase in ("full", "recovery"):
        return None  # None = all
    return ()


def select_units(cfg: Config, units: Sequence[Unit]) -> List[Unit]:
    """Apply phase + --only filters (then dependency closure)."""
    by_uid = {u.uid: u for u in units}
    run_ids = _phase_run_ids(cfg)
    recover_ids = _phase_recover_ids(cfg)

    if cfg.phase in ("full", "selection", "recovery", "smoke", "tier0",
                     "tier1"):
        seeds: List[Unit] = []
        for u in units:
            if u.kind == "vote":
                # Vote units are pulled in by dependency closure from the
                # selected arms; seeding all of them would run an unused group.
                continue
            elif u.kind == "select":
                if cfg.phase == "recovery":
                    continue
                if run_ids is None or u.run_id in run_ids:
                    seeds.append(u)
            elif u.kind == "recover":
                if cfg.phase == "selection":
                    continue
                if recover_ids is not None and u.run_id not in recover_ids:
                    continue
                seeds.append(u)
            elif u.kind == "eval":
                if cfg.phase == "selection" and u.deps[0].startswith("recover:"):
                    continue
                if cfg.phase == "recovery" and u.deps[0].startswith("select:"):
                    continue
                model_run = (u.spec.run_id if u.spec is not None else "")
                if u.deps[0].startswith("select:"):
                    if run_ids is not None and model_run not in run_ids:
                        continue
                elif recover_ids is not None and model_run not in recover_ids:
                    continue
                seeds.append(u)
    else:
        raise ValueError(f"unknown phase {cfg.phase!r}")

    if cfg.only:
        patterns = [p for p in cfg.only if p]
        matched: List[Unit] = []
        for u in units:
            haystack = " ".join([
                u.uid, u.run_id, u.key, u.kind, str(u.model_key or ""),
            ])
            if any(p in haystack for p in patterns):
                matched.append(u)
        # If a model unit matched, include its eval too.
        model_keys = {u.key for u in matched if u.kind in ("select", "recover")}
        matched.extend(u for u in units
                       if u.kind == "eval" and u.model_key in model_keys)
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
            else:
                _log(f"warning: unit {u.uid} depends on unknown {dep}")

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

    def priority(u: Unit) -> Tuple[int, str]:
        return (UNITS_PRIORITY.get(u.kind, 99), u.uid)

    for u in sorted(chosen.values(), key=priority):
        visit(u)
    if cfg.max_units:
        ordered = ordered[:cfg.max_units]
    return ordered


# --------------------------------------------------------------------------- #
# commands / artifacts                                                          #
# --------------------------------------------------------------------------- #
def _base_model_dir(cfg: Config) -> Path:
    return cfg.model_dir


def _pruned_dir(cfg: Config, spec: Any) -> Path:
    key = f"{spec.prune_run_id}_{spec.tag}" if getattr(spec, "tag", "") \
        else spec.prune_run_id
    return cfg.run_output / key


def _cmd_for_unit(cfg: Config, unit: Unit) -> List[str]:
    from experiments.metrics import build_eval_cmd
    from experiments.runs import build_prune_cmd, build_recover_cmd

    spec = unit.spec
    if unit.kind == "vote":
        cmd = build_prune_cmd(
            spec, _base_model_dir(cfg), unit.out_local,
            source_path=str(cfg.dataset_dir), python=cfg.python)
        cmd += ["--vote_only", "--vote_bundle_cache", str(unit.out_local)]
        return cmd
    if unit.kind == "select":
        cache_dir = cfg.cache_local / str(unit.vote_slug)
        cmd = build_prune_cmd(
            spec, _base_model_dir(cfg), unit.out_local,
            source_path=str(cfg.dataset_dir), python=cfg.python)
        cmd += ["--vote_bundle_cache", str(cache_dir)]
        return cmd
    if unit.kind == "recover":
        return build_recover_cmd(
            spec, _base_model_dir(cfg), _pruned_dir(cfg, spec),
            unit.out_local, source_path=str(cfg.dataset_dir),
            python=cfg.python)
    if unit.kind == "eval":
        model_dir = cfg.run_output / str(unit.model_key)
        proto = cfg.eval_protocol
        return build_eval_cmd(
            model_dir, iteration=proto["iteration"],
            json_out=unit.out_drive, lpips_net=proto["lpips_net"],
            label_adapter=getattr(spec, "label_adapter", "composite"),
            label_dir=getattr(spec, "label_dir", None),
            source_path=str(cfg.dataset_dir),
            no_images=proto["no_images"], backend=proto["backend"],
            boundary_band=proto["boundary_band"],
            classes=proto["classes"], skip_train=proto["skip_train"],
            skip_test=proto["skip_test"], python=cfg.python)
    raise ValueError(f"unknown unit kind {unit.kind!r}")


def _expected_local(cfg: Config, unit: Unit) -> List[Path]:
    if unit.kind == "vote":
        base = unit.out_local
        if base is None:
            return []
        return [base / vc.BUNDLE_NAME, base / vc.META_NAME,
                base / vc.FINGERPRINT_NAME]
    if unit.kind == "eval":
        return [unit.out_drive] if unit.out_drive else []
    base = unit.out_local
    if base is None:
        return []
    if unit.kind == "select":
        paths = [
            base / "prune_report.json",
            base / "keep_indices.npy",
            base / "keep_mask.npy",
            base / "cfg_args",
        ]
        if not (base / "vote_bundle.npz").exists():
            paths.append(base / "vote_bundle_ref.json")
        else:
            paths.append(base / "vote_bundle.npz")
    elif unit.kind == "recover":
        paths = [
            base / "recovery_report.json",
            base / "keep_indices.npy",
            base / "cfg_args",
        ]
        for p in base.glob("point_cloud/iteration_*/point_cloud.ply"):
            paths.append(p)
    else:
        return []
    for p in base.glob("point_cloud/iteration_*/point_cloud.ply"):
        if p not in paths:
            paths.append(p)
    return paths


def _expected_drive(cfg: Config, unit: Unit) -> List[Path]:
    if unit.kind == "eval":
        return [unit.out_drive] if unit.out_drive else []
    if unit.out_drive is None or unit.out_local is None:
        return []
    rels = []
    for p in _expected_local(cfg, unit):
        try:
            rels.append(p.relative_to(unit.out_local))
        except ValueError:
            pass
    return [unit.out_drive / rel for rel in rels]


def _validate_paths(paths: Sequence[Path]) -> List[str]:
    bad: List[str] = []
    for p in paths:
        try:
            if not p.exists() or p.stat().st_size == 0:
                bad.append(f"missing/empty: {p}")
                continue
            if p.suffix == ".json":
                json.loads(p.read_text())
            if p.suffix == ".ply" and p.stat().st_size < 1024:
                bad.append(f"truncated PLY: {p}")
        except (OSError, ValueError) as exc:
            bad.append(f"{p}: {exc}")
    return bad


def _has_ply(base: Optional[Path]) -> bool:
    return bool(base is not None
                and any(base.glob("point_cloud/iteration_*/point_cloud.ply")))


def _local_ok(cfg: Config, unit: Unit) -> bool:
    if unit.kind in ("select", "recover") and not _has_ply(unit.out_local):
        return False
    return not _validate_paths(_expected_local(cfg, unit))


def _drive_ok(cfg: Config, unit: Unit) -> bool:
    if unit.kind in ("select", "recover") and not _has_ply(unit.out_drive):
        return False
    return not _validate_paths(_expected_drive(cfg, unit))


def _unit_fingerprint(cfg: Config, state: State, unit: Unit) -> str:
    meta = state.data.get("run_meta", {})
    try:
        cmd = _cmd_for_unit(cfg, unit)
    except Exception:
        cmd = []
    payload = {
        "cmd": cmd,
        "git_sha": meta.get("git_sha"),
        "model_sha": (meta.get("model") or {}).get("sha256"),
        "data_digest": (meta.get("data") or {}).get("digest"),
    }
    if unit.kind == "eval":
        payload["eval_protocol"] = meta.get("eval_protocol")
    return _sha256_text(_canonical(payload))


def _is_done(cfg: Config, state: State, unit: Unit) -> bool:
    rec = state.unit(unit.uid)
    if rec.get("state") != "done":
        return False
    if rec.get("fingerprint") != _unit_fingerprint(cfg, state, unit):
        return False
    if unit.kind == "eval":
        return _drive_ok(cfg, unit)
    return _local_ok(cfg, unit) or _drive_ok(cfg, unit)


# --------------------------------------------------------------------------- #
# copy / sync                                                                   #
# --------------------------------------------------------------------------- #
def _copy_file_hashed(src: Path, dst: Path) -> Dict[str, Any]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp.{os.getpid()}")
    h = hashlib.sha256()
    size = 0
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        for chunk in iter(lambda: fi.read(8 * 1024 * 1024), b""):
            h.update(chunk)
            fo.write(chunk)
            size += len(chunk)
        fo.flush()
        try:
            os.fsync(fo.fileno())
        except OSError:
            pass
    try:
        os.replace(tmp, dst)
    except OSError:
        if dst.exists():
            dst.unlink()
        shutil.move(tmp, dst)
    return {"size": size, "sha256": h.hexdigest(),
            "mtime_ns": int(src.stat().st_mtime_ns)}


def sync_tree(src: Path, dst: Path, previous: Optional[Dict[str, Any]] = None
              ) -> Dict[str, Any]:
    """Incremental local->Drive copy.  Returns ``{relpath: {size, sha256}}``."""
    previous = previous or {}
    manifest: Dict[str, Any] = {}
    if not src.exists():
        return manifest
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        if ".tmp." in p.name or p.name.endswith(".pid"):
            continue
        rel = p.relative_to(src).as_posix()
        target = dst / rel
        old = previous.get(rel) or {}
        try:
            st = p.stat()
            same = (target.exists()
                    and target.stat().st_size == st.st_size
                    and old.get("size") == st.st_size
                    and int(old.get("mtime_ns", -1)) == int(st.st_mtime_ns))
        except OSError:
            same = False
        if same:
            manifest[rel] = old
        else:
            manifest[rel] = _copy_file_hashed(p, target)
    return manifest


def copy_tree_missing(src: Path, dst: Path) -> None:
    """Copy Drive -> local, skipping files that already have the right size."""
    if not src.exists():
        return
    for p in sorted(src.rglob("*")):
        if not p.is_file() or ".tmp." in p.name:
            continue
        rel = p.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            if target.exists() and target.stat().st_size == p.stat().st_size:
                continue
        except OSError:
            pass
        tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
        shutil.copyfile(p, tmp)
        try:
            os.replace(tmp, target)
        except OSError:
            if target.exists():
                target.unlink()
            shutil.move(tmp, target)


# --------------------------------------------------------------------------- #
# setup                                                                         #
# --------------------------------------------------------------------------- #
def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _ensure_drive(cfg: Config) -> None:
    if not cfg.drive_home.exists():
        raise RuntimeError(
            f"Drive home does not exist: {cfg.drive_home}\n"
            "Mount Drive first (colab drivemount -s <session>, or run the "
            "notebook mount cell).")
    _ensure_dir(cfg.job_drive)
    _ensure_dir(cfg.eval_drive)
    _ensure_dir(cfg.logs_drive)
    _ensure_dir(cfg.cache_drive)
    _ensure_dir(cfg.out_drive)
    _ensure_dir(cfg.job_local)
    _ensure_dir(cfg.logs_local)
    _ensure_dir(cfg.cache_local)
    _ensure_dir(cfg.run_output)


def _check_extensions(cfg: Config) -> bool:
    code = (
        "import json, torch\n"
        "import plyfile, cv2\n"
        "import simple_knn._C\n"
        "import diff_gaussian_rasterization\n"
        "print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda}))\n"
    )
    p = subprocess.run([cfg.python, "-c", code], cwd=str(REPO_ROOT),
                       text=True, capture_output=True, env=cfg.env())
    if p.returncode != 0:
        _log("extension check failed:\n" + _tail(p.stderr or p.stdout, 20))
        return False
    _log("extensions OK: " + p.stdout.strip())
    return True


def _ensure_clone(url: str, path: Path, ref: Optional[str] = None) -> None:
    if path.exists() and not (path / ".git").exists():
        shutil.rmtree(path, ignore_errors=True)
    env = os.environ.copy()
    if not path.exists():
        cmd = ["git", "clone", "--recursive"]
        if ref:
            cmd += ["-b", ref]
        cmd += [url, str(path)]
        _sh(cmd, cwd=path.parent, env=env)
    else:
        _sh(["git", "-C", str(path), "fetch", "origin"], env=env)
        if ref:
            _sh(["git", "-C", str(path), "checkout", ref], env=env)
            _sh(["git", "-C", str(path), "reset", "--hard", f"origin/{ref}"],
                env=env)
    _sh(["git", "-C", str(path), "submodule", "sync", "--recursive"], env=env)
    _sh(["git", "-C", str(path), "submodule", "update", "--init",
         "--recursive"], env=env)


def _wheel_key(cfg: Config) -> str:
    info = _python_json(
        "import json,sys,torch;"
        "cap = list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None;"
        "print(json.dumps({'py': list(sys.version_info[:2]),"
        "'torch': torch.__version__, 'cuda': torch.version.cuda,"
        "'cap': cap}))",
        cwd=REPO_ROOT, env=cfg.env())
    return _sha256_text(_canonical(info))[:12]


def _install_wheels_from(cfg: Config, wheel_dir: Path) -> bool:
    wheels = sorted(wheel_dir.glob("*.whl"))
    if not wheels:
        return False
    for whl in wheels:
        try:
            _sh([cfg.python, "-m", "pip", "install", "--no-deps",
                 "--force-reinstall", str(whl)], cwd=REPO_ROOT,
                env=cfg.env(), capture=False, check=False)
        except Exception:
            continue
    return _check_extensions(cfg)


def _has_gsplat(cfg: Config) -> bool:
    p = subprocess.run([cfg.python, "-c", "import gsplat"],
                       cwd=str(REPO_ROOT), text=True, capture_output=True,
                       env=cfg.env())
    return p.returncode == 0


def _ensure_extensions(cfg: Config) -> None:
    if _check_extensions(cfg):
        if not _has_gsplat(cfg):
            _log("installing gsplat for evaluation")
            _sh([cfg.python, "-m", "pip", "install", "-q", "gsplat"],
                cwd=REPO_ROOT, env=cfg.env(), capture=False)
        return

    _log("building CUDA extensions (cached wheels are reused when compatible)")
    _sh([cfg.python, "-m", "pip", "install", "-q", "plyfile",
         "opencv-python", "joblib", "gsplat"], cwd=REPO_ROOT,
        env=cfg.env(), capture=False)
    # The first check may have failed only because a Python dependency
    # (plyfile/cv2) was missing; the compiled extensions can already be fine.
    if _check_extensions(cfg):
        return

    submodules = REPO_ROOT / "submodules"
    submodules.mkdir(parents=True, exist_ok=True)
    knn_dir = submodules / "simple-knn"
    raster_dir = submodules / "diff-gaussian-rasterization"
    _ensure_clone("https://github.com/camenduru/simple-knn.git", knn_dir)
    _ensure_clone(
        "https://github.com/graphdeco-inria/diff-gaussian-rasterization.git",
        raster_dir, ref="dr_aa")

    glm = raster_dir / "third_party" / "glm" / "glm" / "glm.hpp"
    if not glm.exists():
        raise RuntimeError(
            f"GLM submodule missing: {glm}\n"
            f"run: git -C {raster_dir} submodule update --init --recursive")

    wheel_dir = cfg.job_drive / "cache" / "wheels" / _wheel_key(cfg)
    _ensure_dir(wheel_dir)
    if _install_wheels_from(cfg, wheel_dir):
        _log(f"extensions restored from wheel cache: {wheel_dir}")
        if not _has_gsplat(cfg):
            _sh([cfg.python, "-m", "pip", "install", "-q", "gsplat"],
                cwd=REPO_ROOT, env=cfg.env(), capture=False)
        return

    build_env = cfg.env()
    build_env["NVCC_PREPEND_FLAGS"] = "-include cstdint"
    try:
        # Build for this GPU only.  The wheel-cache key includes the device
        # capability, so an L4 wheel is never installed on an A100 (or vice
        # versa), which would otherwise fail with "no kernel image".
        cap = _python_json(
            "import json,torch; print(json.dumps(list(torch.cuda.get_device_capability(0))))",
            cwd=REPO_ROOT, env=cfg.env())
        if isinstance(cap, list) and len(cap) == 2:
            build_env["TORCH_CUDA_ARCH_LIST"] = f"{cap[0]}.{cap[1]}"
    except Exception:
        pass
    built: List[Path] = []
    for src in (knn_dir, raster_dir):
        try:
            _sh([cfg.python, "-m", "pip", "wheel", "--no-build-isolation",
                 "--no-deps", str(src), "-w", str(wheel_dir)],
                cwd=REPO_ROOT, env=build_env, capture=False)
        except subprocess.CalledProcessError:
            _log(f"pip wheel failed for {src.name}; trying a direct install")
            _sh([cfg.python, "-m", "pip", "install", "--no-build-isolation",
                 "--force-reinstall", "--no-deps", str(src)],
                cwd=REPO_ROOT, env=build_env, capture=False)
    for whl in sorted(wheel_dir.glob("*.whl")):
        built.append(whl)
        _sh([cfg.python, "-m", "pip", "install", "--no-deps",
             "--force-reinstall", str(whl)], cwd=REPO_ROOT,
            env=cfg.env(), capture=False, check=False)
    if not _check_extensions(cfg):
        # A wheel can be produced but not install cleanly (e.g. a stale
        # pre-existing wheel in the cache).  Fall back to the direct build.
        for src in (knn_dir, raster_dir):
            _sh([cfg.python, "-m", "pip", "install", "--no-build-isolation",
                 "--force-reinstall", "--no-deps", str(src)],
                cwd=REPO_ROOT, env=build_env, capture=False)
    if not _check_extensions(cfg):
        raise RuntimeError(
            "CUDA extensions still fail to import after build; see the log "
            "above. Try: python setup.py build_ext --inplace in the failing "
            "submodule.")
    _log(f"extensions built; wheels cached at {wheel_dir} ({len(built)} files)")


def _zip_candidates(cfg: Config) -> List[Path]:
    return [
        cfg.drive_home / "raw" / "sciart" / "SciArt.zip",
        cfg.drive_home / "sciart" / "SciArt.zip",
        cfg.drive_home / "SciArt.zip",
    ]


def _dataset_dir_candidates(cfg: Config) -> List[Path]:
    return [
        cfg.drive_home / "sciart" / "dataset",
        cfg.drive_home / "raw" / "sciart" / "dataset",
    ]


def _dataset_zip_candidates(cfg: Config) -> List[Path]:
    return [
        cfg.drive_home / "sciart" / "sciart_dataset.zip",
        cfg.drive_home / "raw" / "sciart" / "sciart_dataset.zip",
        cfg.drive_home / "sciart" / "dataset.zip",
    ]


def _first_existing(paths: Iterable[Path]) -> Optional[Path]:
    for p in paths:
        if p.exists():
            return p
    return None


def _ensure_model(cfg: Config) -> None:
    if ((cfg.model_dir / "cameras.json").exists()
            and _find_ply(cfg.model_dir) is not None):
        return
    zip_path = _first_existing(_zip_candidates(cfg))
    if zip_path is None:
        raise FileNotFoundError(
            f"model missing: {cfg.model_dir}/cameras.json and no SciArt.zip "
            f"found at {[str(p) for p in _zip_candidates(cfg)]}")
    local_zip = cfg.run_root / "SciArt.zip"
    if (not local_zip.exists()
            or local_zip.stat().st_size != zip_path.stat().st_size):
        _log(f"copying {zip_path} -> {local_zip}")
        tmp = local_zip.with_name(local_zip.name + f".tmp.{os.getpid()}")
        shutil.copyfile(zip_path, tmp)
        os.replace(tmp, local_zip)
    _log(f"extracting {local_zip}")
    with zipfile.ZipFile(local_zip) as z:
        z.extractall(cfg.run_root)
    if not (cfg.model_dir / "cameras.json").exists():
        found = sorted(cfg.run_root.glob("*/cameras.json"))
        if found:
            cfg.model_dir = found[0].parent
            cfg.model_scene = cfg.model_dir.name
            _log(f"model located at {cfg.model_dir}")
        else:
            raise FileNotFoundError(
                f"unzipped {local_zip} but no */cameras.json under {cfg.run_root}")
    if not (cfg.model_dir / "point_cloud").exists():
        raise FileNotFoundError(f"model has no point_cloud/: {cfg.model_dir}")


def _ensure_dataset(cfg: Config) -> None:
    def essentials_ok(p: Path) -> bool:
        return (p / "sparse" / "0").exists() and (p / "semantic_composite").exists()

    if cfg.force_dataset and cfg.dataset_dir.exists():
        _log(f"removing {cfg.dataset_dir} (--force-dataset)")
        shutil.rmtree(cfg.dataset_dir, ignore_errors=True)

    source = cfg.dataset_source
    zip_override: Optional[Path] = None
    if source is not None:
        if source.is_dir():
            src_dir: Optional[Path] = source
        elif source.is_file():
            src_dir = None
            zip_override = source
        else:
            raise FileNotFoundError(f"--dataset-source not found: {source}")
    else:
        src_dir = _first_existing(_dataset_dir_candidates(cfg))
    images = cfg.dataset_dir / "images"

    if src_dir is not None:
        # copy_tree_missing is resumable: it fills in files from an interrupted
        # earlier restore and skips identical sizes.  This is important for the
        # multi-thousand-frame images/ tree.
        for sub in ("sparse", "semantic_composite"):
            src = src_dir / sub
            if src.exists():
                _log(f"restoring dataset/{sub} from {src}")
                copy_tree_missing(src, cfg.dataset_dir / sub)
        if cfg.with_images and (src_dir / "images").exists():
            _log(f"restoring dataset/images from {src_dir / 'images'} "
                 f"(eval needs GT frames)")
            copy_tree_missing(src_dir / "images", images)

    if cfg.with_images and not images.exists():
        zip_path = zip_override or _first_existing(_dataset_zip_candidates(cfg))
        if zip_path is not None:
            _log(f"extracting dataset/images from {zip_path}")
            with zipfile.ZipFile(zip_path) as z:
                keep = [n for n in z.namelist() if "/images/" in n]
            if keep:
                with zipfile.ZipFile(zip_path) as z:
                    z.extractall(cfg.run_root, members=keep)
                found = [p for p in cfg.run_root.glob("*/images")
                         if p.is_dir()]
                if found:
                    copy_tree_missing(found[0], images)

    if not essentials_ok(cfg.dataset_dir):
        zip_path = zip_override or _first_existing(_dataset_zip_candidates(cfg))
        if zip_path is None:
            raise FileNotFoundError(
                f"dataset missing ({cfg.dataset_dir}) and no dataset dir/zip "
                f"found at {[str(p) for p in _dataset_dir_candidates(cfg)]}")
        local_zip = cfg.run_root / "sciart_dataset.zip"
        if (not local_zip.exists()
                or local_zip.stat().st_size != zip_path.stat().st_size):
            _log(f"copying {zip_path} -> {local_zip}")
            tmp = local_zip.with_name(local_zip.name + f".tmp.{os.getpid()}")
            shutil.copyfile(zip_path, tmp)
            os.replace(tmp, local_zip)
        with zipfile.ZipFile(local_zip) as z:
            keep = []
            for n in z.namelist():
                if "/sparse/" in n or "/semantic_composite/" in n:
                    keep.append(n)
                elif cfg.with_images and "/images/" in n:
                    keep.append(n)
            _log(f"extracting {len(keep)} members from {local_zip}")
            z.extractall(cfg.run_root, members=keep)

    if not essentials_ok(cfg.dataset_dir):
        found = [p.parent.parent for p in cfg.run_root.glob("*/sparse/0")
                 if p.is_dir()]
        if found:
            cfg.dataset_dir = found[0]
            images = cfg.dataset_dir / "images"
            _log(f"dataset located at {cfg.dataset_dir}")
        else:
            raise FileNotFoundError(
                f"restored dataset but no */sparse/0 under {cfg.run_root}")

    n_labels = len(list((cfg.dataset_dir / "semantic_composite").glob("*.npy")))
    _log(f"dataset ready: {cfg.dataset_dir} | labels={n_labels}")
    if cfg.with_images:
        if not images.exists():
            _log("warning: dataset/images is absent; --no_images eval still "
                 "loads GT frames on demand, so eval will fail without them")
        elif src_dir is not None and (src_dir / "images").exists():
            n_src = sum(1 for p in (src_dir / "images").rglob("*") if p.is_file())
            n_dst = sum(1 for p in images.rglob("*") if p.is_file())
            if n_src > n_dst:
                _log(f"warning: images restore is incomplete "
                     f"({n_dst}/{n_src} files); re-run setup to finish it")


def _dataset_preflight(cfg: Config) -> None:
    """Log camera resolution and label cardinality; catch instance-tagged maps."""
    try:
        import numpy as np
        from worldsplat_prune.prep import scene_io as sio
        scene = sio.load_colmap_scene(cfg.dataset_dir / "sparse" / "0")
        c = scene.cameras[0]
        labels = sorted((cfg.dataset_dir / "semantic_composite").glob("*.npy"))
        unique_ids = None
        if labels:
            unique_ids = int(len(np.unique(np.load(labels[0]))))
        _log(f"dataset preflight: camera {int(c.width)}x{int(c.height)} | "
             f"labels={len(labels)} | first_unique_ids={unique_ids}")
        if unique_ids is not None and unique_ids > 64:
            _log("warning: labels look instance-tagged (>64 unique ids). "
                 "Latest vote collapses to class ids; class-only labels are "
                 "preferred. Check --dataset-source / the prepared zip.")
    except Exception as exc:
        _log(f"warning: dataset preflight failed: {exc}")


def _ensure_cfg_args(cfg: Config) -> None:
    path = cfg.model_dir / "cfg_args"
    if path.exists():
        return
    _log(f"writing {path}")
    code = (
        "import sys\n"
        "from worldsplat_prune.prep.citygaussian import write_cfg_args\n"
        "write_cfg_args(sys.argv[1], source_path=sys.argv[2],"
        " sh_degree=3, resolution=1)\n"
    )
    p = subprocess.run([cfg.python, "-c", code, str(cfg.model_dir),
                        str(cfg.dataset_dir)], cwd=str(REPO_ROOT),
                       text=True, capture_output=True, env=cfg.env())
    if p.returncode != 0:
        raise RuntimeError("could not write cfg_args:\n" + _tail(p.stderr, 30))


def _ensure_base_link(cfg: Config) -> None:
    link = cfg.run_output / cfg.model_scene
    if link.exists() or link.is_symlink():
        return
    try:
        link.symlink_to(cfg.model_dir, target_is_directory=True)
        _log(f"linked manifest base: {link} -> {cfg.model_dir}")
    except OSError as exc:
        _log(f"warning: could not create base symlink {link}: {exc}")


def _gpu_meta(cfg: Config) -> dict:
    code = (
        "import json, torch\n"
        "d={'torch': torch.__version__, 'cuda': torch.version.cuda,"
        " 'available': torch.cuda.is_available()}\n"
        "if torch.cuda.is_available():\n"
        "    p=torch.cuda.get_device_properties(0)\n"
        "    d['gpu']=torch.cuda.get_device_name(0)\n"
        "    d['gpu_total_gib']=round(p.total_memory/2**30, 2)\n"
        "    d['capability']=list(torch.cuda.get_device_capability(0))\n"
        "print(json.dumps(d))\n"
    )
    return _python_json(code, cwd=REPO_ROOT, env=cfg.env())


def _disk_free_gb(path: Path) -> float:
    try:
        return round(shutil.disk_usage(path).free / 2 ** 30, 1)
    except OSError:
        return -1.0


def _find_ply(model_dir: Path) -> Optional[Path]:
    plys = [p for p in model_dir.glob("point_cloud/iteration_*/point_cloud.ply")
            if p.is_file() and p.stat().st_size > 1024]
    if not plys:
        return None

    def _iteration(p: Path) -> int:
        try:
            return int(p.parent.name.rsplit("_", 1)[-1])
        except ValueError:
            return -1

    return max(plys, key=_iteration)


def _model_identity(cfg: Config) -> dict:
    ply = _find_ply(cfg.model_dir)
    if ply is None:
        raise FileNotFoundError(f"no point_cloud/iteration_*/point_cloud.ply in "
                                f"{cfg.model_dir}")
    ident = vc.file_identity(ply, hash_contents=True, cache_hash=True)
    return {"path": str(ply), "size": int(ident["size"]),
            "sha256": ident.get("sha256")}


def _data_identity(cfg: Config) -> dict:
    label_dir = cfg.dataset_dir / "semantic_composite"
    sparse = cfg.dataset_dir / "sparse" / "0"
    data = {
        "sparse": vc.dir_identity(sparse),
        "labels": vc.dir_identity(label_dir, suffixes=vc._LABEL_SUFFIXES),
    }
    # Images only affect evaluation, not the pruning vote.  Keep them in the
    # metadata for provenance but out of the digest that resets selection units.
    images = cfg.dataset_dir / "images"
    if images.exists():
        data["images"] = vc.dir_identity(images, suffixes=IMAGE_EXTS)
    data["digest"] = _sha256_text(_canonical({
        "sparse": data["sparse"],
        "labels": data["labels"],
    }))
    return data


def _apply_meta_change(cfg: Config, state: State, meta: dict) -> None:
    old = state.data.get("run_meta") or {}
    changed: List[str] = []
    if old.get("git_sha") and meta.get("git_sha") \
            and old["git_sha"] != meta["git_sha"]:
        changed.append(f"git {old['git_sha'][:8]} -> {meta['git_sha'][:8]}")
    old_model = (old.get("model") or {}).get("sha256")
    new_model = (meta.get("model") or {}).get("sha256")
    if old_model and new_model and old_model != new_model:
        changed.append("model PLY")
    old_data = (old.get("data") or {}).get("digest")
    new_data = (meta.get("data") or {}).get("digest")
    if old_data and new_data and old_data != new_data:
        changed.append("dataset")
    old_proto = (old.get("eval_protocol") or {})
    eval_changed = bool(old_proto and old_proto != meta.get("eval_protocol"))
    if eval_changed:
        changed.append("eval protocol")

    state.data["run_meta"] = meta
    if changed:
        _log("environment changed: " + "; ".join(changed))
        if cfg.keep_done:
            _log("--keep-done set; completed units are kept")
        else:
            compute_changed = any(c != "eval protocol" for c in changed)
            for uid, rec in state.data.get("units", {}).items():
                if rec.get("state") != "done":
                    continue
                if compute_changed or uid.startswith("eval:"):
                    rec["state"] = "pending"
                    rec["reason"] = "environment-changed: " + ", ".join(changed)
                    rec["updated"] = now_iso()
            _log("affected completed units reset to pending")
    state.save()


def setup(cfg: Config, state: Optional[State] = None) -> Tuple[State, dict]:
    """Idempotent VM setup: Drive, repo, extensions, model, dataset."""
    state = state or State(cfg)
    _log("setup: drive")
    _ensure_drive(cfg)
    _log(f"setup: run root {cfg.run_root} | free "
         f"{_disk_free_gb(cfg.run_root)} GiB")
    _log(f"setup: drive free {_disk_free_gb(cfg.drive_home)} GiB")

    if cfg.update_repo and (REPO_ROOT / ".git").exists():
        _log(f"setup: updating repo to origin/{cfg.branch}")
        _sh(["git", "-C", str(REPO_ROOT), "fetch", "origin", cfg.branch],
            env=cfg.env())
        _sh(["git", "-C", str(REPO_ROOT), "checkout", cfg.branch], env=cfg.env())
        _sh(["git", "-C", str(REPO_ROOT), "reset", "--hard",
             f"origin/{cfg.branch}"], env=cfg.env())

    sha = _git_sha()
    _log(f"setup: git {sha or '?'} (branch env {cfg.branch})")
    _log("setup: CUDA extensions")
    _ensure_extensions(cfg)
    _log("setup: model")
    _ensure_model(cfg)
    _log("setup: dataset")
    _ensure_dataset(cfg)
    _dataset_preflight(cfg)
    _ensure_cfg_args(cfg)
    _ensure_base_link(cfg)

    free = _disk_free_gb(cfg.run_root)
    if 0 <= free < cfg.min_free_gb:
        raise RuntimeError(
            f"only {free} GiB free on {cfg.run_root}; need at least "
            f"{cfg.min_free_gb} GiB (use --min-free-gb to override)")

    gpu = _gpu_meta(cfg)
    if not gpu.get("available"):
        raise RuntimeError("no CUDA GPU available in this runtime")
    _log(f"setup: GPU {gpu.get('gpu')} ({gpu.get('gpu_total_gib')} GiB)")

    data_fp = _data_identity(cfg)
    if int((data_fp.get("labels") or {}).get("n", 0)) <= 0:
        raise RuntimeError(
            f"no semantic labels found under {cfg.dataset_dir}/semantic_composite")
    meta = {
        "tag": cfg.tag,
        "git_sha": _git_sha(),
        "gpu": gpu,
        "model": _model_identity(cfg),
        "data": data_fp,
        "eval_protocol": cfg.eval_protocol,
        "dataset_dir": str(cfg.dataset_dir),
        "model_dir": str(cfg.model_dir),
        "prepared_at": now_iso(),
    }
    _atomic_json(cfg.job_drive / "run_meta.json", meta)
    _atomic_json(cfg.job_local / "run_meta.json", meta)
    _apply_meta_change(cfg, state, meta)
    _log("setup complete")
    return state, meta


# --------------------------------------------------------------------------- #
# runner / heartbeat / logs                                                     #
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
            payload = {
                "session": self.cfg.tag,
                "host": _hostname(),
                "pid": os.getpid(),
                "heartbeat": now_iso(),
                "unit": self.current,
                "unit_started": self.started,
                "state": "running",
            }
        try:
            _atomic_json(self.cfg.runner_drive, payload)
            _atomic_json(self.cfg.job_local / "runner.json", payload)
        except OSError:
            pass

    def run(self) -> None:
        self._write()
        while not self.stop_event.wait(self.interval):
            self._write()
            with self.lock:
                current = self.current
            if current:
                print(f"[heartbeat] {current} @ {now_iso()}", flush=True)

    def stop(self) -> None:
        self.stop_event.set()
        with self.lock:
            payload = {
                "session": self.cfg.tag,
                "host": _hostname(),
                "pid": os.getpid(),
                "heartbeat": now_iso(),
                "unit": None,
                "unit_started": None,
                "state": "stopped",
            }
        try:
            _atomic_json(self.cfg.runner_drive, payload)
        except OSError:
            pass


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
                f"another supervisor is already running on this VM and holds "
                f"{self.cfg.lock_local}.\n"
                "Stop the old session first, then start a fresh one:\n"
                "  ./scripts/colab_sciart.sh stop        # or: colab stop -s <session>\n"
                "  SCIART_BRANCH=feat/sciart-headless SCIART_PHASE=smoke "
                "./scripts/colab_sciart.sh resume L4\n"
                "A leftover runner.lock file is harmless by itself; only a live "
                "process holding the flock blocks a new runner.")
        existing = _read_json(self.cfg.runner_drive, default={}) or {}
        hb = _parse_time(existing.get("heartbeat"))
        if existing.get("state") == "stopped":
            hb = None
        if (hb and time.time() - hb < self.cfg.stale_after
                and existing.get("pid") != os.getpid()):
            if not self.cfg.force:
                raise RuntimeError(
                    f"another runner heartbeat is {int(time.time() - hb)}s old "
                    f"on {existing.get('host')} (pid {existing.get('pid')}, "
                    f"unit {existing.get('unit')}).\n"
                    "Stop the old session or re-run with --force.")
            _log("--force: taking over a fresh runner heartbeat")
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.fd is not None:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            finally:
                os.close(self.fd)
                self.fd = None


def _unit_log_path(cfg: Config, unit: Unit) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", unit.uid)
    return cfg.logs_local / f"{safe}.log"


def _pid_path(cfg: Config, unit: Unit) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", unit.uid)
    return cfg.job_local / f"{safe}.pid"


def _kill_stale_unit(cfg: Config, unit: Unit) -> None:
    rec = _read_json(_pid_path(cfg, unit), default={}) or {}
    if rec.get("host") != _hostname():
        return
    pid = int(rec.get("pid", 0) or 0)
    if pid <= 0 or pid == os.getpid():
        return
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_text(errors="ignore")
    except OSError:
        return
    if "sciart_job.py" not in cmdline and "prune_model.py" not in cmdline \
            and "recover_model.py" not in cmdline \
            and "eval_worldsplat.py" not in cmdline:
        return
    _log(f"killing stale unit process {pid} for {unit.uid}")
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, 15)
        time.sleep(1)
        os.kill(pid, 9)


def _run_live(cfg: Config, cmd: Sequence[str], log_path: Path,
              pid_path: Optional[Path] = None) -> int:
    _ensure_dir(log_path.parent)
    env = cfg.env()
    _log(f"$ {' '.join(str(c) for c in cmd)}")
    with open(log_path, "w", encoding="utf-8", buffering=1) as log:
        p = subprocess.Popen(
            list(cmd), cwd=str(REPO_ROOT), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, start_new_session=True)
        if pid_path is not None:
            try:
                _atomic_json(pid_path, {"host": _hostname(), "pid": p.pid,
                                        "unit": log_path.stem,
                                        "started": now_iso()})
            except OSError:
                pass
        assert p.stdout is not None
        for line in p.stdout:
            log.write(line)
            print(line, end="", flush=True)
        return p.wait()


def _copy_log(cfg: Config, unit: Unit) -> None:
    src = _unit_log_path(cfg, unit)
    if not src.exists():
        return
    target = cfg.logs_drive / src.name
    try:
        _copy_file_hashed(src, target)
    except OSError as exc:
        _log(f"warning: could not copy log {src}: {exc}")


def _sync_unit(cfg: Config, state: State, unit: Unit) -> None:
    if unit.kind == "eval":
        return
    if unit.out_local is None or unit.out_drive is None:
        return
    previous = (state.unit(unit.uid).get("manifest") or {})
    manifest = sync_tree(unit.out_local, unit.out_drive, previous)
    state.update(unit.uid, manifest=manifest, synced=True)


def _ensure_cache_local(cfg: Config, unit: Unit) -> bool:
    local = cfg.cache_local / str(unit.vote_slug)
    if vc.is_valid(local):
        return True
    drive = cfg.cache_drive / str(unit.vote_slug)
    if vc.is_valid(drive):
        _log(f"copying vote cache Drive -> local: {drive}")
        copy_tree_missing(drive, local)
        return vc.is_valid(local)
    return False


def _ensure_model_local(cfg: Config, unit: Unit) -> bool:
    model_key = unit.model_key or unit.key
    local = cfg.run_output / model_key
    if _find_ply(local) and (local / "cfg_args").exists():
        return True
    drive = cfg.out_drive / model_key
    if _find_ply(drive):
        _log(f"copying model Drive -> local: {drive}")
        copy_tree_missing(drive, local)
        return bool(_find_ply(local) and (local / "cfg_args").exists())
    return False


def _prepare_unit(cfg: Config, state: State, unit: Unit) -> bool:
    if unit.kind == "select":
        return _ensure_cache_local(cfg, unit)
    if unit.kind == "recover":
        dep = cfg.run_output / (f"{unit.spec.prune_run_id}_{unit.spec.tag}"
                                if unit.spec.tag else unit.spec.prune_run_id)
        if _find_ply(dep) and (dep / "cfg_args").exists():
            return True
        drive = cfg.out_drive / dep.name
        if _find_ply(drive):
            _log(f"copying pruned model Drive -> local: {drive}")
            copy_tree_missing(drive, dep)
            return bool(_find_ply(dep) and (dep / "cfg_args").exists())
        return False
    if unit.kind == "eval":
        return _ensure_model_local(cfg, unit)
    return True


def _run_one(cfg: Config, state: State, unit: Unit,
             heartbeat: Heartbeat) -> bool:
    _kill_stale_unit(cfg, unit)
    cmd = _cmd_for_unit(cfg, unit)
    fingerprint = _unit_fingerprint(cfg, state, unit)
    log_path = _unit_log_path(cfg, unit)
    pid_path = _pid_path(cfg, unit)

    state.update(unit.uid, state="running", started=now_iso(),
                 finished=None, attempts=int(state.unit(unit.uid).get("attempts", 0)) + 1,
                 cmd=cmd, fingerprint=fingerprint, error=None,
                 host=_hostname(), pid=os.getpid())
    state.save()
    heartbeat.set_unit(unit.uid)
    _write_status(cfg, state, current=unit)

    _ensure_dir(pid_path.parent)
    t0 = time.time()
    try:
        rc = _run_live(cfg, cmd, log_path, pid_path=pid_path)
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)

        if unit.kind == "eval":
            from experiments.metrics import finalize_eval
            proto = cfg.eval_protocol
            model_dir = cfg.run_output / str(unit.model_key)
            data = finalize_eval(
                model_dir, unit.out_drive, run_id=unit.key,
                name=getattr(unit.spec, "notes", "") or unit.key,
                eval_seconds=time.time() - t0,
                iteration=proto["iteration"], no_images=proto["no_images"],
                backend=proto["backend"],
                boundary_band=proto["boundary_band"],
                classes=proto["classes"], lpips_net=proto["lpips_net"],
                skip_train=proto["skip_train"], skip_test=proto["skip_test"],
                write=True)
            _log(f"eval {unit.key}: PSNR train="
                 f"{(data.get('splits', {}).get('train') or {}).get('psnr')}")
            bad = _validate_paths([unit.out_drive])
            if bad:
                raise RuntimeError("invalid eval JSON: " + "; ".join(bad))
            state.update(unit.uid, state="done", finished=now_iso(),
                         duration_s=round(time.time() - t0, 1),
                         error=None, metrics=data.get("splits", {}),
                         gpu=data.get("gpu"))
        else:
            bad = _validate_paths(_expected_local(cfg, unit))
            if bad:
                raise RuntimeError("missing local artifacts: " + "; ".join(bad))
            _sync_unit(cfg, state, unit)
            bad = _validate_paths(_expected_drive(cfg, unit))
            if bad:
                raise RuntimeError("missing Drive artifacts: " + "; ".join(bad))
            state.update(unit.uid, state="done", finished=now_iso(),
                         duration_s=round(time.time() - t0, 1), error=None)
        _copy_log(cfg, unit)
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
        with contextlib.suppress(OSError):
            pid_path.unlink()
        heartbeat.set_unit(None)


def _deps_ok(cfg: Config, state: State, unit: Unit) -> bool:
    return all(state.unit(d).get("state") == "done" for d in unit.deps)


# --------------------------------------------------------------------------- #
# status / manifest                                                             #
# --------------------------------------------------------------------------- #
def _write_status(cfg: Config, state: State, current: Optional[Unit] = None) -> None:
    units = state.data.get("units", {})
    counts: Dict[str, int] = {}
    for rec in units.values():
        key = str(rec.get("state", "pending"))
        counts[key] = counts.get(key, 0) + 1
    runner = _read_json(cfg.runner_drive, default={}) or {}
    lines = [
        "# SciArt job status",
        "",
        f"- Tag: `{cfg.tag}` | phase: `{cfg.phase}`",
        f"- Updated: {now_iso()}",
        f"- Host: {_hostname()} | runner heartbeat: {runner.get('heartbeat', '-')}",
        f"- Current: `{runner.get('unit') or '-'}`",
        f"- Done: {counts.get('done', 0)} | failed: {counts.get('failed', 0)} "
        f"| pending: {counts.get('pending', 0)} | running: {counts.get('running', 0)}",
        "",
        "| unit | state | duration | attempts | error |",
        "|---|---|---|---|---|",
    ]
    for uid in sorted(units):
        rec = units[uid]
        if current is not None and uid == current.uid:
            state_label = "running"
        else:
            state_label = str(rec.get("state", "pending"))
        err = str(rec.get("error") or "").replace("|", "\\|")[:160]
        lines.append(
            f"| `{uid}` | {state_label} | "
            f"{_fmt_seconds(rec.get('duration_s'))} | "
            f"{rec.get('attempts', 0)} | {err} |")
    lines += [
        "",
        "Resume with:",
        "",
        "```bash",
        "python scripts/sciart_job.py run --resume",
        "```",
        "",
    ]
    text = "\n".join(lines)
    for path in (cfg.status_drive, cfg.status_local):
        try:
            _atomic_text(path, text)
        except OSError as exc:
            _log(f"warning: could not write status {path}: {exc}")


def write_manifest(cfg: Config, state: State) -> None:
    units = state.data.get("units", {})
    payload = {
        "generated": now_iso(),
        "tag": cfg.tag,
        "git_sha": state.data.get("run_meta", {}).get("git_sha"),
        "units": {
            uid: {
                "state": rec.get("state"),
                "duration_s": rec.get("duration_s"),
                "manifest": rec.get("manifest", {}),
                "out_drive": str(cfg.out_drive),
            }
            for uid, rec in units.items()
        },
    }
    for path in (cfg.manifest_drive, cfg.job_local / "manifest.json"):
        try:
            _atomic_json(path, payload)
        except OSError as exc:
            _log(f"warning: could not write manifest {path}: {exc}")


# --------------------------------------------------------------------------- #
# commands                                                                      #
# --------------------------------------------------------------------------- #
def cmd_setup(cfg: Config, args: argparse.Namespace) -> int:
    with RunnerLock(cfg):
        state = State(cfg)
        state, meta = setup(cfg, state)
        _write_status(cfg, state)
        write_manifest(cfg, state)
    print(json.dumps(meta, indent=2))
    return 0


def cmd_status(cfg: Config, args: argparse.Namespace) -> int:
    state = State(cfg)
    units = build_units(cfg)
    counts: Dict[str, int] = {}
    for u in units:
        key = str(state.unit(u.uid).get("state", "pending"))
        counts[key] = counts.get(key, 0) + 1
    if getattr(args, "json", False):
        print(json.dumps(state.snapshot(), indent=2))
        return 0
    print(f"tag={cfg.tag} phase={cfg.phase} units={len(units)}")
    print("state counts:", json.dumps(counts, sort_keys=True))
    for u in units:
        rec = state.unit(u.uid)
        print(f"{u.uid:46s} {str(rec.get('state', 'pending')):9s} "
              f"{_fmt_seconds(rec.get('duration_s')):>8s} "
              f"{str(rec.get('error') or '')[:100]}")
    _write_status(cfg, state)
    return 0


def cmd_run(cfg: Config, args: argparse.Namespace) -> int:
    state = State(cfg)
    if cfg.dry_run:
        units = select_units(cfg, build_units(cfg))
        for u in units:
            print(f"{u.uid}: {' '.join(_cmd_for_unit(cfg, u))}")
        return 0

    heartbeat = Heartbeat(cfg)
    ok = True
    # Lock before setup: a second runner must not rebuild extensions or reset
    # the Drive ledger while the first one is working.
    with RunnerLock(cfg):
        # Reload after taking the lock: another runner may have finished while
        # this process was starting.
        state = State(cfg)
        # Start the heartbeat before setup: a silent model copy / extension
        # build must not let the Colab CLI's 10 s read timeout drop the client.
        heartbeat.start()
        try:
            heartbeat.set_unit("setup")
            _log("starting setup")
            state, _ = setup(cfg, state)
            _write_status(cfg, state)

            units = select_units(cfg, build_units(cfg))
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

            heartbeat.set_unit(None)
            for u in units:
                if _is_done(cfg, state, u):
                    _log(f"skip {u.uid} (done)")
                    continue
                if not _deps_ok(cfg, state, u):
                    state.update(u.uid, state="blocked",
                                 error="dependency not done")
                    state.save()
                    _log(f"blocked {u.uid}")
                    ok = False
                    continue
                # Compute finished but the state update did not, or the
                # Drive copy did not: recover without re-running the unit.
                fp_ok = (state.unit(u.uid).get("fingerprint")
                         == _unit_fingerprint(cfg, state, u))
                if u.kind != "eval" and fp_ok and _local_ok(cfg, u):
                    if _drive_ok(cfg, u):
                        _log(f"adopt completed artifacts {u.uid}")
                        state.update(u.uid, state="done", error=None,
                                     finished=now_iso())
                        state.save()
                        _write_status(cfg, state)
                        continue
                    _log(f"sync pending {u.uid}")
                    _sync_unit(cfg, state, u)
                    if _drive_ok(cfg, u):
                        state.update(u.uid, state="done", error=None,
                                     finished=now_iso())
                        state.save()
                        _write_status(cfg, state)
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
            state.save()
            _write_status(cfg, state)
            write_manifest(cfg, state)

    if any(u.kind == "eval" and state.unit(u.uid).get("state") == "done"
           for u in units):
        cmd_aggregate(cfg, args)
    return 0 if ok else 1


def cmd_sync(cfg: Config, args: argparse.Namespace) -> int:
    state = State(cfg)
    _ensure_drive(cfg)
    with RunnerLock(cfg):
        state = State(cfg)
        for u in build_units(cfg):
            if u.kind == "eval":
                continue
            if _local_ok(cfg, u) and not _drive_ok(cfg, u):
                _log(f"sync {u.uid}")
                _sync_unit(cfg, state, u)
            if (state.data.get("run_meta") and _local_ok(cfg, u)
                    and _drive_ok(cfg, u)
                    and state.unit(u.uid).get("fingerprint")
                    == _unit_fingerprint(cfg, state, u)):
                if state.unit(u.uid).get("state") != "done":
                    state.update(u.uid, state="done", error=None,
                                 finished=now_iso())
            _copy_log(cfg, u)
        state.save()
        write_manifest(cfg, state)
        _write_status(cfg, state)
    return 0


def cmd_eval(cfg: Config, args: argparse.Namespace) -> int:
    state = State(cfg)
    heartbeat = Heartbeat(cfg)
    ok = True
    with RunnerLock(cfg):
        state = State(cfg)
        heartbeat.start()
        try:
            heartbeat.set_unit("setup")
            state, _ = setup(cfg, state)
            _write_status(cfg, state)
            units = [u for u in build_units(cfg) if u.kind == "eval"]
            if getattr(args, "eval_all", False):
                pass
            elif getattr(args, "only", None):
                patterns = [p for p in args.only if p]
                units = [u for u in units
                         if any(p in u.uid or p in u.key for p in patterns)]
            elif cfg.phase not in ("full", "selection", "recovery"):
                selected = {u.uid for u in select_units(cfg, build_units(cfg))}
                units = [u for u in units if u.uid in selected]
            if cfg.force_eval:
                for u in units:
                    if u.out_drive and u.out_drive.exists():
                        u.out_drive.unlink()
                    state.update(u.uid, state="pending")
                state.save()

            heartbeat.set_unit(None)
            for u in units:
                if _is_done(cfg, state, u):
                    _log(f"skip {u.uid} (done)")
                    continue
                if not _deps_ok(cfg, state, u):
                    _log(f"skip {u.uid}: model not done")
                    continue
                if not _prepare_unit(cfg, state, u):
                    _log(f"skip {u.uid}: model unavailable")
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
        finally:
            heartbeat.stop()
            state.save()
            _write_status(cfg, state)
    cmd_aggregate(cfg, args)
    return 0 if ok else 1


def cmd_aggregate(cfg: Config, args: argparse.Namespace) -> int:
    from experiments.metrics import CSV_COLUMNS, to_row

    rows: List[Dict[str, Any]] = []
    for path in sorted(cfg.eval_drive.glob("*.json")):
        data = _read_json(path)
        if not isinstance(data, dict):
            continue
        row = to_row(data, run_id=data.get("run_id"),
                     name=data.get("name"))
        # The current --no_images protocol evaluates train only; surface its
        # boundary/interior/per-class numbers explicitly instead of leaving
        # the Test-only columns blank.
        train = (data.get("splits") or {}).get("train") or {}
        row["Train PSNR band"] = train.get("psnr_boundary")
        row["Train PSNR interior"] = train.get("psnr_interior")
        row["Train PSNR class 2"] = train.get("psnr_class_2")
        row["Train PSNR class 3"] = train.get("psnr_class_3")
        row["Train PSNR class 4"] = train.get("psnr_class_4")
        row["GPU"] = data.get("gpu", "")
        row["Eval protocol"] = _canonical(data.get("eval_protocol") or {})
        row["Git SHA"] = data.get("git_sha", "")
        rows.append(row)
    columns = list(CSV_COLUMNS) + [
        "Train PSNR band", "Train PSNR interior",
        "Train PSNR class 2", "Train PSNR class 3", "Train PSNR class 4",
        "GPU", "Eval protocol", "Git SHA"]
    text_lines: List[str] = []
    import io
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow({c: row.get(c, "") for c in columns})
    text_lines.append(buf.getvalue())
    text = "".join(text_lines)

    # Preserve a pre-existing hand-maintained sheet once.
    legacy = cfg.out_drive / "metrics_legacy.csv"
    if cfg.metrics_out.exists() and not legacy.exists():
        shutil.copyfile(cfg.metrics_out, legacy)
        _log(f"backed up old metrics -> {legacy}")
    for path in (cfg.metrics_drive, cfg.metrics_out):
        _atomic_text(path, text)
    _log(f"aggregated {len(rows)} eval rows -> {cfg.metrics_out}")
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
    p.add_argument("--with-images", dest="with_images", action="store_true",
                   default=True,
                   help="restore dataset/images (needed for eval GT frames)")
    p.add_argument("--no-images", dest="with_images", action="store_false",
                   help="do not restore dataset/images")
    p.add_argument("--dataset-source", default=None,
                   help="prepared dataset directory or zip to restore "
                        "(override the Drive candidate search)")
    p.add_argument("--force-dataset", action="store_true",
                   help="remove the local dataset and restore it again")
    p.add_argument("--min-free-gb", type=float, default=20.0)
    p.add_argument("--stale-after", type=int, default=300)
    p.add_argument("--force", action="store_true")
    p.add_argument("--keep-done", action="store_true")
    p.add_argument("--dry-run", action="store_true")


def _add_run_opts(p: argparse.ArgumentParser) -> None:
    p.add_argument("--phase", default=None,
                   choices=["smoke", "tier0", "tier1", "full", "selection",
                            "recovery"])
    p.add_argument("--resume", action="store_true",
                   help="accepted for symmetry; resume is the default")
    p.add_argument("--keep-going", action="store_true")
    p.add_argument("--max-units", type=int, default=0)
    p.add_argument("--only", action="append", default=[])
    p.add_argument("--update-repo", action="store_true")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Resumable SciArt pruning/recovery supervisor")
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="prepare Drive/repo/extensions/data")
    _add_common(p_setup)
    p_setup.add_argument("--update-repo", action="store_true")
    p_setup.set_defaults(func=cmd_setup)

    p_run = sub.add_parser("run", help="run pending units")
    _add_common(p_run)
    _add_run_opts(p_run)
    p_run.set_defaults(func=cmd_run)

    p_sup = sub.add_parser("supervise", help="setup + run")
    _add_common(p_sup)
    _add_run_opts(p_sup)
    p_sup.set_defaults(func=cmd_supervise)

    p_status = sub.add_parser("status", help="print/write job status")
    _add_common(p_status)
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=cmd_status)

    p_sync = sub.add_parser("sync", help="copy completed units to Drive")
    _add_common(p_sync)
    p_sync.set_defaults(func=cmd_sync)

    p_eval = sub.add_parser("eval", help="evaluate completed models")
    _add_common(p_eval)
    _add_run_opts(p_eval)
    p_eval.add_argument("--all", action="store_true", dest="eval_all")
    p_eval.add_argument("--force-eval", action="store_true")
    p_eval.set_defaults(func=cmd_eval)

    p_agg = sub.add_parser("aggregate", help="rebuild metrics.csv from eval JSONs")
    _add_common(p_agg)
    p_agg.set_defaults(func=cmd_aggregate)

    args = parser.parse_args(argv)
    if getattr(args, "only", None) and isinstance(args.only, str):
        args.only = [args.only]
    if getattr(args, "only", None):
        # allow comma-separated --only a,b
        vals: List[str] = []
        for item in args.only:
            vals.extend(x for x in str(item).split(",") if x)
        args.only = vals
    cfg = config_from_args(args)
    if getattr(args, "force_eval", False):
        cfg.force_eval = True
    return int(args.func(cfg, args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
