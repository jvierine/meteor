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
_LIB.maarsy_drag_forward.argtypes = [_P, _P, ct.c_size_t, _P, _P, _P, ct.c_size_t, _P, _P]
_LIB.maarsy_drag_fit.argtypes = [_P, _P, _P, _P, ct.c_size_t, _P, _P, _P, ct.c_size_t, _P,
                                _P, ct.c_size_t, ct.c_uint32, _P, _P, _P, _P]
_LIB.maarsy_correlations.argtypes = [_P,ct.c_size_t,ct.c_size_t,ct.c_size_t,_P,ct.c_size_t,ct.c_size_t,
                                    _P,_P,ct.c_size_t,ct.c_size_t,_P,ct.c_size_t,_P,_P]
_LIB.maarsy_cross_phases.argtypes = [_P,ct.c_size_t,_P,_P]


def cross_phases(raw_correlations):
    z=np.ascontiguousarray(raw_correlations,dtype=np.complex128)
    phase=np.empty(z.shape,dtype=np.float64);valid=np.empty(z.shape,dtype=np.uint8)
    code=_LIB.maarsy_cross_phases(z.ctypes.data,z.size,phase.ctypes.data,valid.ctypes.data)
    if code:raise ValueError(f"native phase extraction error {code}")
    return phase,valid.astype(bool)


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


def correlations(z,codes,ranges,dopplers,pairs,nfft,incoh=4):
    z=np.ascontiguousarray(z,dtype=np.complex128)
    codes=np.ascontiguousarray(codes,dtype=np.complex128)
    ranges=np.ascontiguousarray(ranges,dtype=np.uintp)
    dopplers=np.ascontiguousarray(dopplers,dtype=np.uintp)
    pairs=np.ascontiguousarray(pairs,dtype=np.uintp)
    if z.ndim!=3 or codes.ndim!=2 or codes.shape[0]!=2 or pairs.ndim!=2 or pairs.shape[1]!=2 or ranges.ndim!=1 or ranges.shape!=dopplers.shape:
        raise ValueError("invalid correlation arrays")
    if nfft<codes.shape[1] or len(ranges)+incoh>len(z)+1 or incoh<1:
        raise ValueError("invalid correlation extents")
    xc=np.empty((len(ranges),len(pairs)),dtype=complex);pp=np.empty(len(z),dtype=complex)
    code=_LIB.maarsy_correlations(z.ctypes.data,*z.shape,codes.ctypes.data,codes.shape[1],nfft,
        ranges.ctypes.data,dopplers.ctypes.data,len(ranges),incoh,pairs.ctypes.data,len(pairs),xc.ctypes.data,pp.ctypes.data)
    if code:raise ValueError(f"native correlation error {code}")
    return xc,pp


class DragFitter:
    """Full native MSIS objective/optimisation; no Python evaluation callback."""

    def __init__(self, height_coeff, heights, rho, dt=0.001, wavelength=299792458./53.5e6,
                 range_gate=299792458./500000./2, minimum_range=0., snr_roughness=False):
        self.coeff = np.ascontiguousarray(height_coeff, dtype=np.float64)
        self.heights = np.ascontiguousarray(heights, dtype=np.float64)
        self.rho = np.ascontiguousarray(rho, dtype=np.float64)
        self.config = np.array([dt, wavelength, range_gate, minimum_range, float(snr_roughness)])
        if self.coeff.shape != (10,) or self.heights.ndim != 1 or self.rho.shape != self.heights.shape or len(self.rho) < 2:
            raise ValueError("invalid atmosphere/height model")
        if not all(np.all(np.isfinite(a)) for a in [self.coeff, self.heights, self.rho, self.config]):
            raise ValueError("nonfinite atmosphere")
        if np.any(np.diff(self.heights) <= 0) or np.any(self.rho < 0) or dt <= 0 or wavelength <= 0 or range_gate <= 0:
            raise ValueError("invalid atmosphere or radar sampling")

    @classmethod
    def from_reference(cls, model, **kwargs):
        # Recover the reference quadratic without changing its height convention.
        p0 = np.array([0., 0., 95000.])
        f = lambda d: model.enu2h(p0+1000.*np.asarray(d))/1000.
        a = np.zeros(10)
        a[0] = f([0,0,0])
        for j in range(3):
            d = np.eye(3)[j]
            plus, minus = f(d), f(-d)
            a[j+1] = (plus-minus)/2
            a[j+4] = (plus+minus)/2-a[0]
        for k,(i,j) in enumerate([(0,1),(0,2),(1,2)]):
            a[7+k] = f(np.eye(3)[i]+np.eye(3)[j])-a[0]-a[i+1]-a[j+1]-a[i+4]-a[j+4]
        return cls(a, model.rhof.x, model.rhof.y, **kwargs)

    @staticmethod
    def _times(t):
        t = np.ascontiguousarray(t, dtype=np.float64)
        if t.ndim != 1 or len(t) == 0 or not np.all(np.isfinite(t)) or np.any(t < 0):
            raise ValueError("invalid trajectory times")
        return t

    def forward(self, x, t):
        x = np.ascontiguousarray(x, dtype=np.float64)
        t = self._times(t)
        if x.shape != (7,) or not np.all(np.isfinite(x)):
            raise ValueError("invalid initial state")
        out = np.empty((len(t), 4))
        code = _LIB.maarsy_drag_forward(x.ctypes.data, t.ctypes.data, len(t), self.coeff.ctypes.data,
            self.heights.ctypes.data, self.rho.ctypes.data, len(self.rho), self.config.ctypes.data, out.ctypes.data)
        if code:
            raise ValueError(f"native drag forward error {code}")
        return out

    def fit(self, t, xyz, phase, snr, starts, maxeval=10000):
        t = self._times(t)
        xyz, phase, snr, starts = [np.ascontiguousarray(a, dtype=np.float64) for a in [xyz, phase, snr, starts]]
        if len(t) < 5 or xyz.shape != (len(t),3) or phase.shape != t.shape or snr.shape != t.shape:
            raise ValueError("invalid observed arrays")
        if starts.ndim != 2 or starts.shape[1] != 7 or len(starts) < 1 or maxeval < 20:
            raise ValueError("invalid restart/evaluation configuration")
        if not all(np.all(np.isfinite(a)) for a in [xyz, phase, snr, starts]) or np.any(snr <= 0):
            raise ValueError("nonfinite measurements or nonpositive SNR")
        result, covariance, std, predicted = np.empty(11), np.empty((7,7)), np.empty(4), np.empty((len(t),4))
        code = _LIB.maarsy_drag_fit(t.ctypes.data, xyz.ctypes.data, phase.ctypes.data, snr.ctypes.data, len(t),
            self.coeff.ctypes.data, self.heights.ctypes.data, self.rho.ctypes.data, len(self.rho),
            self.config.ctypes.data, starts.ctypes.data, len(starts), maxeval,
            result.ctypes.data, covariance.ctypes.data, std.ctypes.data, predicted.ctypes.data)
        if code:
            raise RuntimeError(f"native drag fit failed ({code})")
        return dict(xhat=result[:7], cost=float(result[7]), optimizer_status=int(result[8]),
                    evaluations=int(result[9]), covariance_valid=bool(result[10]), cov=covariance,
                    resid_std=std, predicted=predicted,
                    converged=int(result[8]) in (1,2,3,4))
