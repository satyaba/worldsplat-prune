#!/usr/bin/env python3
"""Diagnose a failing `pip install [--no-build-isolation] -e <gsplat>` build.

Prints the toolchain (python/torch/nvcc/gcc/GPU/RAM), checks torch-CUDA vs nvcc,
runs the build verbosely, writes the full log, then classifies the failure and
prints only the lines that explain it.

Usage (Colab or shell):
    python scripts/diagnose_gsplat_build.py
    python scripts/diagnose_gsplat_build.py --gsplat-dir /content/gsplat
    python scripts/diagnose_gsplat_build.py --editable False      # non-editable
    python scripts/diagnose_gsplat_build.py --save-log /content/drive/.../gsplat_build.log
"""
from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def _env_report(gsplat_dir: Path) -> dict:
    info = {}
    print("=" * 72)
    print("ENVIRONMENT")
    print("=" * 72)

    try:
        import torch
    except Exception as e:  # pragma: no cover
        print("torch import FAILED:", repr(e))
        return info

    print(f"python        : {sys.version.split()[0]}   ({platform.platform()})")
    print(f"torch         : {torch.__version__}   | torch.version.cuda = {torch.version.cuda}")
    print(f"cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        cap = torch.cuda.get_device_capability(0)
        print(f"gpu           : {p.name}   sm_{cap[0]}{cap[1]}   {p.total_memory / 1024**3:.1f} GB")
        info["cap"] = f"{cap[0]}.{cap[1]}"
    print(f"CUDA_HOME     : {os.environ.get('CUDA_HOME')}")
    print(f"CUDA_PATH     : {os.environ.get('CUDA_PATH')}")
    print(f"MAX_JOBS      : {os.environ.get('MAX_JOBS')}")
    print(f"TORCH_CUDA_ARCH_LIST: {os.environ.get('TORCH_CUDA_ARCH_LIST')}")

    nvcc = shutil.which("nvcc")
    print(f"nvcc          : {nvcc}")
    if nvcc:
        out = _run([nvcc, "--version"]).stdout
        m = re.search(r"release (\d+\.\d+)", out)
        info["nvcc"] = m.group(1) if m else None
        print(f"  nvcc release: {info['nvcc']}")

    gcc = shutil.which("gcc")
    if gcc:
        print(f"gcc           : {_run([gcc, '--version']).stdout.splitlines()[0]}")

    try:
        mi = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":")
            mi[k.strip()] = v.strip()
        print(f"RAM           : total {mi.get('MemTotal')} | available {mi.get('MemAvailable')}")
    except Exception:
        pass
    for d in ("/content", "/"):
        try:
            print(f"disk {d:9s}: {shutil.disk_usage(d).free / 1e9:.1f} GB free")
        except Exception:
            pass

    try:
        rev = _run(["git", "-C", str(gsplat_dir), "rev-parse", "--short", "HEAD"]).stdout.strip()
        desc = _run(["git", "-C", str(gsplat_dir), "describe", "--tags", "--always"]).stdout.strip()
        print(f"gsplat        : {gsplat_dir}  @ {rev or '?'}  ({desc or '?'})")
    except Exception:
        pass

    info["torch_cuda"] = torch.version.cuda
    return info


def _alignment_check(info: dict) -> None:
    print("\n" + "=" * 72)
    print("CUDA ALIGNMENT CHECK  (torch CUDA major must equal nvcc CUDA major)")
    print("=" * 72)
    tc, nv = info.get("torch_cuda"), info.get("nvcc")
    if not nvcc_present():
        print("nvcc NOT on PATH -> point CUDA_HOME at a matching toolkit.")
        return
    if tc and nv:
        same = tc.split(".")[0] == nv.split(".")[0]
        print(f"torch CUDA {tc}  vs  nvcc {nv}  ->  {'OK' if same else 'MISMATCH (build WILL fail)'}")
    else:
        print(f"torch CUDA {tc} | nvcc {nv}")


def nvcc_present() -> bool:
    return shutil.which("nvcc") is not None


def _classify(rc: int, out: str) -> None:
    print("\n" + "=" * 72)
    print("DIAGNOSIS")
    print("=" * 72)
    lines = out.splitlines()

    def hits(*keys):
        return [l for l in lines if any(k.lower() in l.lower() for k in keys)]

    killed = rc in (-9, 137) or any("killed" in l.lower() for l in lines)
    if rc == 0:
        print("[OK] build succeeded.")
        return
    if killed:
        print("[OOM / SIGKILL] the build process was killed -> set MAX_JOBS=1 and")
        print("               TORCH_CUDA_ARCH_LIST to ONE arch (your GPU's sm_XX);")
        print("               free RAM (restart the runtime) and retry.")
        return

    categories = [
        ("CUDA mismatch", ["mismatches the version", "CUDA_MISMATCH"]),
        ("torch not visible at build", ["No module named 'torch'", 'No module named "torch"']),
        ("nvcc / CUDA_HOME missing", ["nvcc: not found", "no cuda runtime", "cannot find cuda",
                                      "nvcc not found", "CUDA_HOME"]),
        ("compiler error", ["fatal error", "unsupported GNU version", "allow-unsupported-compiler",
                            "error: command", "Error compiling objects"]),
        ("silent failure", ["No available output"]),
    ]
    found = False
    for name, keys in categories:
        h = hits(*keys)
        if h:
            found = True
            print(f"\n[{name}]")
            print("\n".join(h[-12:]))
    if not found:
        print("no known signature matched -- see the tail below / the full log.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gsplat-dir", default=os.environ.get("GSPLAT_DIR", "/content/gsplat"))
    ap.add_argument("--editable", default="True", help="True -> `pip install -e`, else plain install")
    ap.add_argument("--log", default="/content/gsplat_build.log")
    ap.add_argument("--save-log", default=None, help="also copy the log here (e.g. Drive)")
    ap.add_argument("--max-jobs", default=os.environ.get("MAX_JOBS", "1"))
    args = ap.parse_args()

    gsplat_dir = Path(args.gsplat_dir)
    if not gsplat_dir.exists():
        print(f"ERROR: {gsplat_dir} does not exist -- clone gsplat first:")
        print("  git clone --depth 1 https://github.com/nerfstudio-project/gsplat.git "
              f"{gsplat_dir}")
        return 2

    info = _env_report(gsplat_dir)
    _alignment_check(info)

    # sensible defaults for the build
    os.environ["MAX_JOBS"] = str(args.max_jobs)
    if "cap" in info and not os.environ.get("TORCH_CUDA_ARCH_LIST"):
        os.environ["TORCH_CUDA_ARCH_LIST"] = info["cap"]
    print(f"\nusing MAX_JOBS={os.environ['MAX_JOBS']} "
          f"TORCH_CUDA_ARCH_LIST={os.environ.get('TORCH_CUDA_ARCH_LIST')}")

    print("\n" + "=" * 72)
    print("BUILD (verbose; full log is written regardless of outcome)")
    print("=" * 72)
    cmd = [sys.executable, "-m", "pip", "install", "-v", "--no-build-isolation"]
    if str(args.editable).lower() in ("1", "true", "yes"):
        cmd += ["-e", str(gsplat_dir)]
    else:
        cmd += [str(gsplat_dir)]
    print("$ " + " ".join(cmd), flush=True)

    t0 = time.time()
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, env=os.environ.copy())
    out, rc = proc.stdout, proc.returncode
    log = Path(args.log)
    log.write_text(out)
    print(f"exit code: {rc}   ({time.time() - t0:.0f}s)   log -> {log}")

    _classify(rc, out)

    # always show the tail -- this is what usually names the real problem
    print("\n" + "=" * 72)
    print("LAST 45 NON-EMPTY LOG LINES")
    print("=" * 72)
    print("\n".join([l for l in out.splitlines() if l.strip()][-45:]))

    if rc == 0:
        print("\n" + "=" * 72)
        print("IMPORT CHECK")
        print("=" * 72)
        try:
            import gsplat  # noqa: F401
            from gsplat.cuda._backend import _C  # noqa: F401  (triggers JIT if unbuilt)
            print("import OK:", getattr(gsplat, "__version__", "?"))
        except Exception as e:
            print("import FAILED:", repr(e))

    if args.save_log:
        try:
            dst = Path(args.save_log)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(log, dst)
            print("log copied ->", dst)
        except Exception as e:
            print("could not copy log:", repr(e))

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
