//! MAARSY numerical kernels. C ABI arrays are contiguous, interleaved complex f64.
use num_complex::Complex64 as C;
use rustfft::FftPlanner;
use std::slice;
mod trajectory;
pub use trajectory::{maarsy_drag_fit, maarsy_drag_forward};
#[cfg(feature = "pipeline")]
pub mod study;

/// Preserve uncalibrated baseline phases and per-baseline validity for sidecars.
#[no_mangle]
pub unsafe extern "C" fn maarsy_cross_phases(
    z: *const C,
    n: usize,
    phase: *mut f64,
    valid: *mut u8,
) -> i32 {
    let z = slice::from_raw_parts(z, n);
    let phase = slice::from_raw_parts_mut(phase, n);
    let valid = slice::from_raw_parts_mut(valid, n);
    for i in 0..n {
        let good = z[i].re.is_finite() && z[i].im.is_finite() && z[i].norm_sqr() > 0.;
        valid[i] = u8::from(good);
        phase[i] = if good { z[i].arg() } else { f64::NAN };
    }
    0
}

/// Forward, unnormalised FFT matched-filter bank. Missing end samples are zero.
/// voltage shape [pulse,range,channel]; code shape [2,code_len].
#[no_mangle]
pub unsafe extern "C" fn maarsy_mf(
    z: *const C,
    np: usize,
    nr: usize,
    nc: usize,
    codes: *const C,
    nt: usize,
    nf: usize,
    out: *mut C,
) -> i32 {
    if np == 0 || nr == 0 || nc == 0 || nt == 0 || nf < nt {
        return -1;
    }
    let z = slice::from_raw_parts(z, np * nr * nc);
    let codes = slice::from_raw_parts(codes, 2 * nt);
    let out = slice::from_raw_parts_mut(out, np * nr * nc * nf);
    let fft = FftPlanner::<f64>::new().plan_fft_forward(nf);
    let mut scratch = vec![C::new(0., 0.); fft.get_inplace_scratch_len()];
    for p in 0..np {
        for r in 0..nr {
            for c in 0..nc {
                let base = ((p * nr + r) * nc + c) * nf;
                let row = &mut out[base..base + nf];
                row.fill(C::new(0., 0.));
                for j in 0..nt.min(nr - r) {
                    row[j] = z[(p * nr + r + j) * nc + c] * codes[(p % 2) * nt + j].conj();
                }
                fft.process_with_scratch(row, &mut scratch);
            }
        }
    }
    0
}

/// Phase-only beamforming with a circular search domain, then local refinement.
/// baseline contains k*[dx,dy], output [l,m,coherence] per observation.
#[no_mangle]
pub unsafe extern "C" fn maarsy_image(
    z: *const C,
    n: usize,
    nb: usize,
    baseline: *const f64,
    radius: f64,
    grid: usize,
    out: *mut f64,
) -> i32 {
    if n == 0 || nb < 3 || grid < 3 || radius <= 0. || radius >= 1. {
        return -1;
    }
    let z = slice::from_raw_parts(z, n * nb);
    let b = slice::from_raw_parts(baseline, 2 * nb);
    let out = slice::from_raw_parts_mut(out, 3 * n);
    let step = 2. * radius / (grid - 1) as f64;
    let mut coords = Vec::new();
    let mut steering = Vec::new();
    for j in 0..grid {
        for i in 0..grid {
            let l = -radius + i as f64 * step;
            let m = -radius + j as f64 * step;
            if l * l + m * m <= radius * radius {
                coords.push((l, m));
                for k in 0..nb {
                    steering.push(C::from_polar(1., -b[2 * k] * l - b[2 * k + 1] * m));
                }
            }
        }
    }
    for row in 0..n {
        let meas: Vec<C> = z[row * nb..(row + 1) * nb]
            .iter()
            .map(|v| {
                if v.norm() > 0. && v.re.is_finite() && v.im.is_finite() {
                    v / v.norm()
                } else {
                    C::new(0., 0.)
                }
            })
            .collect();
        let valid = meas.iter().filter(|v| v.norm_sqr() > 0.).count();
        if valid < 3 {
            out[3 * row..3 * row + 3].fill(f64::NAN);
            continue;
        }
        let score = |l: f64, m: f64| {
            if l * l + m * m > radius * radius {
                return -1.;
            }
            meas.iter()
                .enumerate()
                .map(|(k, v)| *v * C::from_polar(1., -b[2 * k] * l - b[2 * k + 1] * m))
                .sum::<C>()
                .norm_sqr()
        };
        let mut best = -1.;
        let mut lm = (0., 0.);
        for (i, c) in coords.iter().enumerate() {
            let val = (0..nb)
                .map(|k| meas[k] * steering[i * nb + k])
                .sum::<C>()
                .norm_sqr();
            if val > best {
                best = val;
                lm = *c;
            }
        }
        // Exact beamformer gradient/Hessian avoids hundreds of trigonometric
        // fine-grid evaluations per pulse while retaining the coarse alias search.
        for _ in 0..10 {
            let mut s = C::new(0., 0.);
            let mut ds = [C::new(0., 0.); 2];
            let mut dd = [C::new(0., 0.); 3];
            for k in 0..nb {
                let q = meas[k] * C::from_polar(1., -b[2 * k] * lm.0 - b[2 * k + 1] * lm.1);
                let x = b[2 * k];
                let y = b[2 * k + 1];
                s += q;
                ds[0] += q * C::new(0., -x);
                ds[1] += q * C::new(0., -y);
                dd[0] -= q * x * x;
                dd[1] -= q * x * y;
                dd[2] -= q * y * y;
            }
            let g = [2. * (s.conj() * ds[0]).re, 2. * (s.conj() * ds[1]).re];
            let h = [
                2. * (ds[0].norm_sqr() + (s.conj() * dd[0]).re),
                2. * ((ds[0].conj() * ds[1]).re + (s.conj() * dd[1]).re),
                2. * (ds[1].norm_sqr() + (s.conj() * dd[2]).re),
            ];
            let determinant = h[0] * h[2] - h[1] * h[1];
            if determinant <= 0. || h[0] >= 0. {
                break;
            }
            let mut dl = (-h[2] * g[0] + h[1] * g[1]) / determinant;
            let mut dm = (h[1] * g[0] - h[0] * g[1]) / determinant;
            let length = dl.hypot(dm);
            if length < 1e-12 {
                break;
            }
            if length > step {
                dl *= step / length;
                dm *= step / length;
            }
            let mut improved = false;
            for _ in 0..12 {
                let candidate = (lm.0 + dl, lm.1 + dm);
                let val = score(candidate.0, candidate.1);
                if val > best {
                    best = val;
                    lm = candidate;
                    improved = true;
                    break;
                }
                dl *= 0.5;
                dm *= 0.5;
            }
            if !improved {
                break;
            }
        }
        out[3 * row] = lm.0;
        out[3 * row + 1] = lm.1;
        out[3 * row + 2] = best.sqrt() / valid as f64;
    }
    0
}

/// Weighted straight-line diagnostic trajectory, with epoch supplied by caller.
/// This is NOT a replacement for the production MSIS drag fit.
#[no_mangle]
pub unsafe extern "C" fn maarsy_line_fit(
    t: *const f64,
    xyz: *const f64,
    weights: *const f64,
    n: usize,
    out: *mut f64,
) -> i32 {
    if n < 3 {
        return -1;
    }
    let t = slice::from_raw_parts(t, n);
    let p = slice::from_raw_parts(xyz, n * 3);
    let w = slice::from_raw_parts(weights, n);
    let out = slice::from_raw_parts_mut(out, 6);
    let sw: f64 = w.iter().sum();
    if !sw.is_finite() || sw <= 0. {
        return -2;
    }
    let mt = t.iter().zip(w).map(|(a, b)| a * b).sum::<f64>() / sw;
    let st = t
        .iter()
        .zip(w)
        .map(|(a, b)| b * (a - mt).powi(2))
        .sum::<f64>();
    if st <= 0. || !st.is_finite() {
        return -2;
    }
    for j in 0..3 {
        let mp = (0..n).map(|i| w[i] * p[3 * i + j]).sum::<f64>() / sw;
        let slope = (0..n)
            .map(|i| w[i] * (t[i] - mt) * (p[3 * i + j] - mp))
            .sum::<f64>()
            / st;
        out[j] = mp - slope * mt;
        out[j + 3] = slope;
    }
    0
}

/// Selected-bin interferometer and pulse-to-pulse correlations. Range/Doppler
/// choices follow the reference, including its lagged range-gate convention.
#[no_mangle]
pub unsafe extern "C" fn maarsy_correlations(
    z: *const C,
    np: usize,
    nr: usize,
    nc: usize,
    codes: *const C,
    nt: usize,
    nf: usize,
    ranges: *const usize,
    dopplers: *const usize,
    n: usize,
    incoh: usize,
    pairs: *const usize,
    nb: usize,
    xc: *mut C,
    pp: *mut C,
) -> i32 {
    if nt == 0 || nf < nt || incoh == 0 || n + incoh > np + 1 || nb == 0 {
        return -1;
    }
    let z = slice::from_raw_parts(z, np * nr * nc);
    let codes = slice::from_raw_parts(codes, 2 * nt);
    let ranges = slice::from_raw_parts(ranges, n);
    let dopplers = slice::from_raw_parts(dopplers, n);
    let pairs = slice::from_raw_parts(pairs, 2 * nb);
    let xc = slice::from_raw_parts_mut(xc, n * nb);
    let pp = slice::from_raw_parts_mut(pp, np);
    pp.fill(C::new(0., 0.));
    if ranges.iter().any(|r| *r >= nr)
        || dopplers.iter().any(|d| *d >= nf)
        || pairs.iter().any(|c| *c >= nc)
    {
        return -2;
    }
    let sample = |p: usize, r: usize, ch: usize, fd: usize| -> C {
        (0..nt.min(nr - r))
            .map(|j| {
                z[(p * nr + r + j) * nc + ch]
                    * codes[(p % 2) * nt + j].conj()
                    * C::from_polar(
                        1.,
                        -std::f64::consts::TAU * fd as f64 * j as f64 / nf as f64,
                    )
            })
            .sum()
    };
    for i in 0..n {
        for b in 0..nb {
            xc[i * nb + b] = (0..incoh)
                .map(|lag| {
                    sample(i + lag, ranges[i], pairs[2 * b], dopplers[i])
                        * sample(i + lag, ranges[i], pairs[2 * b + 1], dopplers[i]).conj()
                })
                .sum();
        }
        if i + incoh + 2 < n {
            pp[i] = (0..incoh)
                .map(|lag| {
                    sample(i + lag, ranges[i + lag], 0, dopplers[i])
                        * sample(i + lag + 1, ranges[i + lag], 0, dopplers[i]).conj()
                })
                .sum();
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fft_gate() {
        unsafe {
            let z = vec![C::new(1., 0.); 4];
            let codes = vec![C::new(1., 0.); 4];
            let mut out = vec![C::new(0., 0.); 16];
            assert_eq!(
                maarsy_mf(z.as_ptr(), 1, 4, 1, codes.as_ptr(), 2, 4, out.as_mut_ptr()),
                0
            );
            assert!((out[0].re - 2.).abs() < 1e-12);
            assert!((out[12].re - 1.).abs() < 1e-12);
        }
    }
    #[test]
    fn line() {
        unsafe {
            let t = [0., 1., 2.];
            let p = [1., 2., 3., 3., 5., 7., 5., 8., 11.];
            let w = [1., 1., 1.];
            let mut o = [0.; 6];
            assert_eq!(
                maarsy_line_fit(t.as_ptr(), p.as_ptr(), w.as_ptr(), 3, o.as_mut_ptr()),
                0
            );
            assert_eq!(o, [1., 2., 3., 2., 3., 4.]);
        }
    }
    #[test]
    fn image_direction() {
        unsafe {
            let b = [1., 3., 4., -2., -3., 5., 7., 8.];
            let z: Vec<C> = b
                .chunks(2)
                .map(|b| C::from_polar(1., b[0] * 0.02 - b[1] * 0.03))
                .collect();
            let mut out = [0.; 3];
            assert_eq!(
                maarsy_image(z.as_ptr(), 1, 4, b.as_ptr(), 0.105, 31, out.as_mut_ptr()),
                0
            );
            assert!(
                (out[0] - 0.02).abs() < 1e-5 && (out[1] + 0.03).abs() < 1e-5 && out[2] > 0.999999
            );
        }
    }
}
