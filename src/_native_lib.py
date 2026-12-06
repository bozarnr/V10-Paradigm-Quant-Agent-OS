# -*- coding: utf-8 -*-
"""Portable C++17 AVX2 shared-library path and compiler discovery helpers."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
from typing import Optional, Tuple

SUITE_ROOT: Path = Path(__file__).resolve().parent.parent


def shared_lib_ext() -> str:
    if sys.platform.startswith("win"):
        return ".dll"
    if sys.platform == "darwin":
        return ".dylib"
    return ".so"


def resolve_bin_dir() -> Path:
    override = os.environ.get("V10_BIN_DIR", "").strip()
    if override:
        return Path(override)
    return SUITE_ROOT / "artifacts" / "bin"


def resolve_native_lib_path(stem: str) -> Path:
    return resolve_bin_dir() / f"{stem}{shared_lib_ext()}"


def find_gxx_executable() -> Tuple[str, Optional[Path]]:
    """Locate a C++17 compiler (`g++`) and optional runtime bin directory."""
    env_bin = os.environ.get("V10_CXX_BIN_DIR", "").strip()
    if env_bin:
        p = Path(env_bin)
        for cand in ("g++.exe", "g++"):
            exe = p / cand
            if exe.is_file():
                return str(exe), p

    which_gxx = shutil.which("g++") or shutil.which("g++.exe")
    if which_gxx:
        p = Path(which_gxx).resolve().parent
        return str(which_gxx), p

    if sys.platform.startswith("win"):
        msys_ucrt = Path(r"C:\msys64\ucrt64\bin")
        exe = msys_ucrt / "g++.exe"
        if exe.is_file():
            return str(exe), msys_ucrt

    raise FileNotFoundError(
        "Could not locate a C++17 g++ compiler. Install g++ (e.g. MSYS2 UCRT64 on Windows "
        "or build-essential on Linux) or set V10_CXX_BIN_DIR."
    )


def register_native_dll_dir(extra_dir: Optional[Path] = None) -> None:
    """Register runtime DLL search directories on Windows when supported."""
    if not hasattr(os, "add_dll_directory"):
        return
    dirs = []
    if extra_dir is not None:
        dirs.append(Path(extra_dir))
    try:
        _, cxx_bin = find_gxx_executable()
        if cxx_bin is not None:
            dirs.append(cxx_bin)
    except FileNotFoundError:
        pass
    for d in dirs:
        if d.is_dir():
            try:
                os.add_dll_directory(str(d))
            except OSError:
                pass
