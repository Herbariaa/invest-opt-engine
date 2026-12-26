"""ctypes bridge to the optional C++ core (``cpp/liboptengine``)."""

from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

_CPP_DIR = Path(__file__).resolve().parent / "cpp"
_LIB_NAMES = ("liboptengine.dylib", "liboptengine.so")
_MESSAGES = {0: "ok", 1: "invalid arguments", 2: "failed to converge"}


def library_path() -> Path | None:
    override = os.environ.get("OPTENGINE_LIB")
    if override:
        path = Path(override).expanduser()
        return path if path.is_file() else None
    for name in _LIB_NAMES:
        candidate = _CPP_DIR / name
        if candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=1)
def _load() -> ctypes.CDLL | None:
    path = library_path()
    if path is None:
        return None
    try:
        library = ctypes.CDLL(str(path))
        library.solve_mean_variance.argtypes = [
            ctypes.POINTER(ctypes.c_double),  # mu
            ctypes.POINTER(ctypes.c_double),  # cov
            ctypes.c_int,  # n
            ctypes.c_double,  # risk_aversion
            ctypes.POINTER(ctypes.c_double),  # lower
            ctypes.POINTER(ctypes.c_double),  # upper
            ctypes.c_double,  # tol
            ctypes.c_int,  # max_iter
            ctypes.POINTER(ctypes.c_double),  # weights_out
            ctypes.POINTER(ctypes.c_int),  # iterations_out
            ctypes.POINTER(ctypes.c_int),  # converged_out
        ]
        library.solve_mean_variance.restype = ctypes.c_int
        return library
    except (OSError, AttributeError):
        return None


def native_available() -> bool:
    """True when the compiled shared library can be loaded."""
    return _load() is not None


def native_solve(
    mu: np.ndarray,
    cov: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    risk_aversion: float,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, int, bool, str]:
    library = _load()
    if library is None:
        raise RuntimeError("native library not available")
    n = mu.shape[0]
    weights = np.empty(n, dtype=np.float64)
    iterations = ctypes.c_int(0)
    converged = ctypes.c_int(0)
    status = library.solve_mean_variance(
        mu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        cov.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n,
        risk_aversion,
        lower.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        upper.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tol,
        max_iter,
        weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(iterations),
        ctypes.byref(converged),
    )
    if status not in _MESSAGES:
        raise RuntimeError(f"native solver returned unknown status {status}")
    if status == 1:
        raise ValueError("native solver rejected the inputs")
    return weights, int(iterations.value), bool(converged.value), _MESSAGES[status]
