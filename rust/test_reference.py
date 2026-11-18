"""Independent FFT, imaging and straight-line trajectory parity checks."""
import numpy as np
from native import image, matched_filter, line_fit

rng = np.random.default_rng(20261118)
z = rng.normal(size=(3, 11, 2)) + 1j*rng.normal(size=(3, 11, 2))
codes = rng.choice([-1., 1.], size=(2, 4)).astype(complex)
actual = matched_filter(z, codes, 32)
ref = np.zeros_like(actual)
for p in range(3):
    for r in range(11):
        for c in range(2):
            a = np.zeros(4, complex)
            n = min(4, 11-r)
            a[:n] = z[p, r:r+n, c]*codes[p % 2, :n].conj()
            ref[p, r, c] = np.fft.fft(a, 32)
np.testing.assert_allclose(actual, ref, atol=1e-12)
b = rng.normal(size=(21, 2))*35
lm = rng.uniform(-0.04, 0.04, (20, 2))
vis = np.exp(1j*(lm@b.T))
out = image(vis, b)
np.testing.assert_allclose(out[:, :2], lm, atol=1e-5)
assert np.min(out[:, 2]) > 0.999999
t = np.linspace(0, 0.15, 30)
w = rng.uniform(0.2, 3, len(t))
p = np.array([100., -500., 100000.])+t[:, None]*np.array([30000., 10000., -40000.])+rng.normal(size=(30, 3))*10
ref = np.linalg.lstsq(np.column_stack([np.ones(len(t)), t])*np.sqrt(w[:, None]), p*np.sqrt(w[:, None]), rcond=None)[0]
np.testing.assert_allclose(line_fit(t, p, w), np.r_[ref[0], ref[1]], atol=1e-7)
print("PASS: Rust/Python FFT, direction sign/axes, coherence and weighted trajectory parity")
