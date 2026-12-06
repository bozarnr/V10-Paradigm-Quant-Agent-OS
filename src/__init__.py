import os as _os

_os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
_os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

from ._native_lib import register_native_dll_dir as _register_native_dll_dir

_register_native_dll_dir()

"""V10.3 Twelve-Paradigm Native Quant & Portfolio Agent OS (`Python + C++17 AVX2`)."""

__version__ = "10.3.0"
