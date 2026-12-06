# -*- coding: utf-8 -*-
"""Pytest session bootstrap: builds C++17 AVX2 shared libraries into a temporary
directory when prebuilt binaries are absent in `artifacts/bin/`, leaving zero
compiled `.dll`/`.so` artifacts inside the repository after tests complete.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

from scripts.build_cpp import KERNEL_SPECS, build_all_kernels  # noqa: E402
from src._native_lib import resolve_bin_dir, shared_lib_ext  # noqa: E402

_TEMP_BIN_DIR: str | None = None


def pytest_configure(config) -> None:
    global _TEMP_BIN_DIR
    bin_dir = resolve_bin_dir()
    ext = shared_lib_ext()
    all_present = all((bin_dir / f"{stem}{ext}").is_file() for stem, _ in KERNEL_SPECS)
    if not all_present:
        _TEMP_BIN_DIR = tempfile.mkdtemp(prefix="v10_test_bin_")
        os.environ["V10_BIN_DIR"] = _TEMP_BIN_DIR
        build_all_kernels(out_dir=Path(_TEMP_BIN_DIR), quiet=True)


def pytest_unconfigure(config) -> None:
    global _TEMP_BIN_DIR
    if _TEMP_BIN_DIR is not None:
        shutil.rmtree(_TEMP_BIN_DIR, ignore_errors=True)
        os.environ.pop("V10_BIN_DIR", None)
        _TEMP_BIN_DIR = None
