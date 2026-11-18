"""Checked NumPy adapter; MPI scheduling and HDF5 stay outside the native kernels."""
import ctypes as ct
from pathlib import Path
import sys
import numpy as np

_EXT = "dylib" if sys.platform == "darwin" else "so"
_LIB = ct.CDLL(str(Path(__file__).parent / "target" / "release" / f"libmaarsy_native.{_EXT}"))
_P = ct.c_void_p
_LIB.maarsy_image.argtypes = [_P, ct.c_size_t, ct.c_size_t, _P, ct.c_double, ct.c_size_t, _P]
_LIB.maarsy_mf.argtypes = [_P, ct.c_size_t, ct.c_size_t, ct.c_size_t, _P, ct.c_size_t, ct.c_size_t, _P]
_LIB.maarsy_line_fit.argtypes = [_P, _P, _P, ct.c_size_t, _P]


def image(z, baseline, radius=0.105, grid=31):
    z = np.ascontiguousarray(z, dtype=np.complex128)
    baseline = np.ascontiguousarray(baseline, dtype=np.float64)
    if z.ndim != 2 or baseline.shape != (z.shape[1], 2):
        raise ValueError("cross-correlations and baselines do not align")
    if not len(z):
        return np.empty((0, 3))
    out = np.empty((len(z), 3))
    code = _LIB.maarsy_image(z.ctypes.data, len(z), z.shape[1], baseline.ctypes.data, radius, grid, out.ctypes.data)
    if code:
        raise ValueError(f"native image error {code}")
    return out


def matched_filter(z, codes, nfft):
    z = np.ascontiguousarray(z, dtype=np.complex128)
    codes = np.ascontiguousarray(codes, dtype=np.complex128)
    if z.ndim != 3 or codes.ndim != 2 or codes.shape[0] != 2:
        raise ValueError("expected [pulse,range,channel] and [2,code_length]")
    if nfft < codes.shape[1]:
        raise ValueError("FFT shorter than code")
    out = np.empty((*z.shape, nfft), dtype=np.complex128)
    code = _LIB.maarsy_mf(z.ctypes.data, *z.shape, codes.ctypes.data, codes.shape[1], nfft, out.ctypes.data)
    if code:
        raise ValueError(f"native matched filter error {code}")
    return out


def line_fit(t, xyz, weights):
    t = np.ascontiguousarray(t, dtype=np.float64)
    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    if xyz.shape != (len(t), 3) or weights.shape != t.shape or np.any(weights < 0):
        raise ValueError("invalid trajectory arrays")
    if not all(np.all(np.isfinite(a)) for a in [t, xyz, weights]):
        raise ValueError("nonfinite trajectory arrays")
    out = np.empty(6)
    code = _LIB.maarsy_line_fit(t.ctypes.data, xyz.ctypes.data, weights.ctypes.data, len(t), out.ctypes.data)
    if code:
        raise ValueError(f"native trajectory error {code}")
    return out
