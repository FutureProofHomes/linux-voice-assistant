from __future__ import annotations
import os, sys, platform, ctypes
from importlib.resources import files, as_file
from pathlib import Path
from typing import Iterator

# Optional override via env
ENV_FILE = "LVA_TFLITE_LIB"     # absolute path to the .so/.dylib
ENV_DIR  = "LVA_TFLITE_DIR"     # directory containing the file


def _plat_dir() -> str:
    mach = platform.machine().lower()
    if sys.platform == "darwin":
        if mach in {"arm64", "aarch64"}:
            return "mac_arm64"
        raise RuntimeError(f"Unsupported macOS arch: {mach}")
    if sys.platform.startswith("linux"):
        if mach in {"x86_64", "amd64"}:
            return "linux_amd64"
        if mach in {"aarch64", "arm64"}:
            return "linux_arm64"
        raise RuntimeError(f"Unsupported Linux arch: {mach}")
    raise RuntimeError(f"Unsupported platform: {sys.platform} / {mach}")


def _lib_filename() -> str:
    return "libtensorflowlite_c.dylib" if sys.platform == "darwin" else "libtensorflowlite_c.so"


def _candidates() -> Iterator[Path]:
    p = os.environ.get(ENV_FILE)
    if p:
        yield Path(p)

    d = os.environ.get(ENV_DIR)
    if d:
        yield Path(d) / _lib_filename()

    # package resource (installed or editable)
    if files is not None:
        try:
            res = files("linux_voice_assistant._libs") / _plat_dir() / _lib_filename()
            with as_file(res) as tmp:
                yield Path(tmp)
        except Exception:
            pass

    # dev-tree fallback relative to this file
    here = Path(__file__).resolve().parent
    yield here / _plat_dir() / _lib_filename()


def tflite_lib_path() -> Path:
    for cand in _candidates():
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Could not locate {_lib_filename()} for {_plat_dir()}. "
        f"Set {ENV_FILE} or {ENV_DIR}, or install the package with data files."
    )

def load_tflite() -> ctypes.CDLL:
    path = tflite_lib_path()
    return ctypes.CDLL(str(path))
