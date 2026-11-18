"""Independent FFT, imaging and straight-line trajectory parity checks."""
import numpy as np
from native import image, matched_filter, line_fit, cross_phases, correlations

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
raw=np.array([1+1j,-2+3j,0j,complex(np.nan,0)])
ph,valid=cross_phases(raw)
np.testing.assert_allclose(ph[:2],np.angle(raw[:2]),atol=1e-15)
assert valid.tolist()==[True,True,False,False] and np.all(np.isnan(ph[2:]))
z=rng.normal(size=(16,11,4))+1j*rng.normal(size=(16,11,4))
codes=rng.choice([-1.,1.],size=(2,4))
pairs=np.array([[0,1],[1,2],[2,3]])
inc=4;n=len(z)-inc+1
rg=rng.integers(0,11,n);fd=rng.integers(0,32,n)
xc,pp=correlations(z,codes,rg,fd,pairs,32,inc)
def selected(p,r,c,f):
    length=min(4,11-r)
    return np.fft.fft(z[p,r:r+length,c]*codes[p%2,:length].conj(),32)[f]
for i in range(n):
    for b,(a,c) in enumerate(pairs):
        expected=sum(selected(i+k,rg[i],a,fd[i])*selected(i+k,rg[i],c,fd[i]).conj() for k in range(inc))
        np.testing.assert_allclose(xc[i,b],expected,atol=1e-11)
    if i+inc+2<n:
        expected=sum(selected(i+k,rg[i+k],0,fd[i])*selected(i+k+1,rg[i+k],0,fd[i]).conj() for k in range(inc))
        np.testing.assert_allclose(pp[i],expected,atol=1e-11)
    else:assert pp[i]==0
print("PASS: Rust/Python FFT, correlations, raw-phase/validity, direction signs, coherence and weighted trajectory parity")
