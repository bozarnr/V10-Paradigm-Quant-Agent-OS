#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build all 4 V10 C++17 AVX2+FMA shared libraries from `cpp/*.cpp`.

Usage:
    python scripts/build_cpp.py
    python scripts/build_cpp.py --out-dir artifacts/bin --force
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src._native_lib import find_gxx_executable, shared_lib_ext  # noqa: E402

KERNEL_SPECS: List[tuple[str, str]] = [
    ("v10_holographic_lob_and_cep", "cpp/v10_holographic_lob_and_cep.cpp"),
    ("v10_jit_causal_automata", "cpp/v10_jit_causal_automata.cpp"),
    ("v10_kkt_and_mirage_fp", "cpp/v10_kkt_and_mirage_fp.cpp"),
    ("v10_mutable_exchange_and_mppc", "cpp/v10_mutable_exchange_and_mppc.cpp"),
]


def build_all_kernels(
    out_dir: Optional[Path] = None,
    force: bool = False,
    quiet: bool = False,
) -> Dict[str, Path]:
    target_dir = Path(out_dir) if out_dir is not None else (REPO_ROOT / "artifacts" / "bin")
    target_dir.mkdir(parents=True, exist_ok=True)
    ext = shared_lib_ext()

    gxx_exe, cxx_bin = find_gxx_executable()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    if cxx_bin is not None:
        sep = ";" if sys.platform.startswith("win") else ":"
        env["PATH"] = f"{cxx_bin}{sep}{env.get('PATH', '')}"

    built: Dict[str, Path] = {}
    for stem, rel_src in KERNEL_SPECS:
        src_path = REPO_ROOT / rel_src
        out_path = target_dir / f"{stem}{ext}"
        if out_path.is_file() and not force:
            if out_path.stat().st_mtime >= src_path.stat().st_mtime:
                built[stem] = out_path
                continue

        t0 = time.perf_counter()
        cmd = [
            gxx_exe,
            "-std=c++17",
            "-O3",
            "-mavx2",
            "-mfma",
            "-shared",
        ]
        if sys.platform.startswith("win"):
            cmd.extend(["-static", "-static-libgcc", "-static-libstdc++"])
        else:
            cmd.append("-fPIC")
        cmd.extend([str(src_path), "-o", str(out_path)])

        subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
        elapsed = time.perf_counter() - t0
        if not quiet:
            print(f"[build_cpp] Built {out_path.name} ({out_path.stat().st_size:,} bytes) in {elapsed:.2f}s")
        built[stem] = out_path

    return built


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile V10 C++17 AVX2+FMA kernels.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: artifacts/bin)")
    parser.add_argument("--force", action="store_true", help="Rebuild even if outputs are up to date")
    parser.add_argument("--quiet", action="store_true", help="Suppress build progress messages")
    args = parser.parse_args()
    build_all_kernels(out_dir=args.out_dir, force=args.force, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
