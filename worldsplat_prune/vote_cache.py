"""Persistent cache for the per-Gaussian semantic vote bundle.

The vote pass (:func:`worldsplat_prune.vote.vote_classes_over_views`) renders
every camera and is by far the most expensive part of a pruning run.  Every
selection arm of one scene shares the same model, labels, cameras and vote
parameters, so the bundle can be computed once and reused.

This module deliberately contains no torch import at module scope: the
fingerprint helpers are cheap, stdlib-only (plus numpy for the array IO), and
the bundle conversion imports torch lazily.  That keeps the cache usable from
the job supervisor and from tests without a GPU.

Cache layout (one directory per vote configuration)::

    <cache_dir>/
        bundle.npz          # seg, purity, boundary_dist, n_views, front_frac
        meta.json           # the VoteBundle.meta dict
        fingerprint.json    # identity of model / data / cameras / vote params
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

CACHE_SCHEMA = 1
BUNDLE_NAME = "bundle.npz"
META_NAME = "meta.json"
FINGERPRINT_NAME = "fingerprint.json"
ARRAY_NAMES = ("seg", "purity", "boundary_dist", "n_views", "front_frac")

_LABEL_SUFFIXES = {".npy", ".png", ".tif", ".tiff", ".bmp"}


# --------------------------------------------------------------------------- #
# canonical JSON / hashing                                                      #
# --------------------------------------------------------------------------- #
def canonical_json(obj: Any) -> str:
    """Stable JSON used for fingerprints (sorted keys, no whitespace)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def digest_strings(values: Iterable[str]) -> str:
    h = hashlib.sha256()
    for value in values:
        h.update(str(value).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def file_identity(path: str | os.PathLike[str], *, hash_contents: bool = True,
                  cache_hash: bool = True) -> Dict[str, Any]:
    """Identity of one file, optionally reusing a ``<path>.sha256`` sidecar.

    The sidecar avoids re-reading a multi-GB PLY for every arm: the first
    process pays for the hash, later processes reuse it while ``size`` and
    ``mtime_ns`` still match.  If the sidecar cannot be written (read-only
    model dir), the identity is still returned.
    """
    p = Path(path)
    st = p.stat()
    identity: Dict[str, Any] = {
        "path": str(p.resolve()),
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
    }
    if not hash_contents:
        return identity

    sidecar = p.with_name(p.name + ".sha256.json")
    cached: Optional[Dict[str, Any]] = None
    if cache_hash and sidecar.exists():
        try:
            cached = json.loads(sidecar.read_text())
        except (OSError, ValueError):
            cached = None
    if (cached
            and int(cached.get("size", -1)) == identity["size"]
            and int(cached.get("mtime_ns", -1)) == identity["mtime_ns"]
            and cached.get("sha256")):
        identity["sha256"] = cached["sha256"]
        return identity

    identity["sha256"] = sha256_file(p)
    if cache_hash:
        try:
            atomic_write_json(sidecar, {k: identity[k] for k in
                                        ("size", "mtime_ns", "sha256")})
        except OSError:
            pass
    return identity


def dir_identity(path: str | os.PathLike[str], *,
                 suffixes: Optional[Iterable[str]] = None,
                 hash_contents: bool = False) -> Dict[str, Any]:
    """Stable identity of a directory tree.

    By default this hashes relative names + sizes, not mtimes or contents, so a
    Drive copy to a fresh VM does not invalidate the cache.  ``hash_contents``
    is available for small, safety-critical trees (e.g. ``sparse/0``).
    """
    root = Path(path)
    wanted = {s.lower() for s in suffixes} if suffixes else None
    entries = []
    n_bytes = 0
    if root.exists():
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            if wanted is not None and p.suffix.lower() not in wanted:
                continue
            st = p.stat()
            entry: Dict[str, Any] = {
                "path": p.relative_to(root).as_posix(),
                "size": int(st.st_size),
            }
            if hash_contents:
                entry["sha256"] = sha256_file(p)
            entries.append(entry)
            n_bytes += int(st.st_size)
    return {
        "path": str(root.resolve()),
        "n": len(entries),
        "bytes": n_bytes,
        "digest": hashlib.sha256(canonical_json(entries).encode("utf-8")).hexdigest(),
    }


def build_fingerprint(*, model: Mapping[str, Any], dataset: Mapping[str, Any],
                      cameras: Mapping[str, Any], vote: Mapping[str, Any],
                      git_sha: Optional[str] = None,
                      extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Full identity of one vote configuration, plus a short cache key."""
    payload: Dict[str, Any] = {
        "schema": CACHE_SCHEMA,
        "model": dict(model),
        "dataset": dict(dataset),
        "cameras": dict(cameras),
        "vote": dict(vote),
        "git_sha": git_sha,
    }
    if extra:
        payload["extra"] = dict(extra)
    payload["key"] = hashlib.sha256(
        canonical_json(payload).encode("utf-8")).hexdigest()
    return payload


# --------------------------------------------------------------------------- #
# atomic JSON / bundle IO                                                       #
# --------------------------------------------------------------------------- #
def atomic_write_json(path: str | os.PathLike[str], obj: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp",
                                    dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True, default=str)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                # Some FUSE mounts (notably Drive) reject fsync; the replace
                # below is still atomic enough for our small state files.
                pass
        try:
            os.replace(tmp_name, target)
        except OSError:
            if target.exists():
                target.unlink()
            shutil.move(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return target


def read_json(path: str | os.PathLike[str],
              default: Optional[Any] = None) -> Optional[Any]:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def cache_files(cache_dir: str | os.PathLike[str]) -> Dict[str, Path]:
    root = Path(cache_dir)
    return {
        "bundle": root / BUNDLE_NAME,
        "meta": root / META_NAME,
        "fingerprint": root / FINGERPRINT_NAME,
    }


def is_valid(cache_dir: str | os.PathLike[str],
             expected: Optional[Mapping[str, Any]] = None) -> bool:
    """True when a complete cache exists and (optionally) matches ``expected``."""
    files = cache_files(cache_dir)
    if not all(p.is_file() and p.stat().st_size > 0 for p in files.values()):
        return False
    if expected is None:
        return True
    stored = read_json(files["fingerprint"], default={}) or {}
    return (int(stored.get("schema", -1)) == CACHE_SCHEMA
            and stored.get("key") == expected.get("key"))


def save_arrays(cache_dir: str | os.PathLike[str], arrays: Mapping[str, Any],
                meta: Mapping[str, Any], fingerprint: Mapping[str, Any]) -> Path:
    """Atomically write ``bundle.npz`` + ``meta.json`` + ``fingerprint.json``."""
    import numpy as np

    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    files = cache_files(root)

    payload = {name: np.asarray(arrays[name]) for name in ARRAY_NAMES
               if name in arrays}
    fd, tmp_name = tempfile.mkstemp(prefix="bundle.", suffix=".npz.tmp",
                                    dir=str(root))
    os.close(fd)
    try:
        with open(tmp_name, "wb") as f:
            np.savez_compressed(f, **payload)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        try:
            os.replace(tmp_name, files["bundle"])
        except OSError:
            if files["bundle"].exists():
                files["bundle"].unlink()
            shutil.move(tmp_name, files["bundle"])
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)

    atomic_write_json(files["meta"], dict(meta))
    atomic_write_json(files["fingerprint"], dict(fingerprint))
    return files["bundle"]


def load_arrays(cache_dir: str | os.PathLike[str]) -> Dict[str, Any]:
    import numpy as np

    files = cache_files(cache_dir)
    with np.load(files["bundle"], allow_pickle=False) as z:
        return {name: z[name] for name in z.files}


def load_meta(cache_dir: str | os.PathLike[str]) -> Dict[str, Any]:
    return dict(read_json(cache_files(cache_dir)["meta"], default={}) or {})


def load_fingerprint(cache_dir: str | os.PathLike[str]) -> Dict[str, Any]:
    return dict(read_json(cache_files(cache_dir)["fingerprint"], default={}) or {})


# --------------------------------------------------------------------------- #
# bundle conversion (torch imported lazily)                                     #
# --------------------------------------------------------------------------- #
def bundle_arrays(bundle: Any) -> Dict[str, Any]:
    """``VoteBundle`` -> numpy arrays ready for :func:`save_arrays`."""
    out = {
        "seg": bundle.seg.detach().cpu().numpy(),
        "purity": bundle.purity.detach().cpu().numpy(),
        "boundary_dist": bundle.boundary_dist.detach().cpu().numpy(),
        "n_views": bundle.n_views.detach().cpu().numpy(),
    }
    front = getattr(bundle, "front_frac", None)
    if front is not None:
        out["front_frac"] = front.detach().cpu().numpy()
    return out


def arrays_to_bundle(arrays: Mapping[str, Any], meta: Mapping[str, Any],
                     device: Any = "cuda") -> Any:
    """numpy arrays -> :class:`worldsplat_prune.vote.VoteBundle` on ``device``."""
    import torch

    from worldsplat_prune.vote import VoteBundle

    def _t(name, dtype, required=True):
        if name not in arrays:
            if required:
                raise KeyError(f"vote cache is missing array {name!r}")
            return None
        return torch.as_tensor(arrays[name], dtype=dtype, device=device)

    return VoteBundle(
        seg=_t("seg", torch.long),
        purity=_t("purity", torch.float32),
        boundary_dist=_t("boundary_dist", torch.float32),
        n_views=_t("n_views", torch.long),
        meta=dict(meta),
        front_frac=_t("front_frac", torch.float32, required=False),
    )


__all__ = [
    "CACHE_SCHEMA",
    "BUNDLE_NAME",
    "META_NAME",
    "FINGERPRINT_NAME",
    "ARRAY_NAMES",
    "canonical_json",
    "digest_strings",
    "sha256_file",
    "file_identity",
    "dir_identity",
    "build_fingerprint",
    "atomic_write_json",
    "read_json",
    "cache_files",
    "is_valid",
    "save_arrays",
    "load_arrays",
    "load_meta",
    "load_fingerprint",
    "bundle_arrays",
    "arrays_to_bundle",
    "_LABEL_SUFFIXES",
]
