//! Native implementation of the reference MSIS drag model and fitting objective.
//! Legacy stepping and propagation-time conventions are deliberately preserved.
use nalgebra::SMatrix;
use nlopt::{Algorithm, Nlopt, Target};
use std::{f64::consts::PI, slice};

fn norm(p: &[f64]) -> f64 {
    p.iter().map(|v| v * v).sum::<f64>().sqrt()
}
fn wrap(v: f64) -> f64 {
    v.sin().atan2(v.cos())
}
pub(crate) fn lerp(x: f64, grid: &[f64], y: &[f64]) -> Option<f64> {
    if x < grid[0] || x > grid[grid.len() - 1] || !x.is_finite() {
        return None;
    }
    let j = grid
        .partition_point(|v| *v <= x)
        .saturating_sub(1)
        .min(grid.len() - 2);
    Some(y[j] + (y[j + 1] - y[j]) * (x - grid[j]) / (grid[j + 1] - grid[j]))
}
pub(crate) fn height(p: &[f64; 3], a: &[f64]) -> f64 {
    let x = p[0] / 1000.;
    let y = p[1] / 1000.;
    let z = (p[2] - 95000.) / 1000.;
    1000.
        * (a[0]
            + a[1] * x
            + a[2] * y
            + a[3] * z
            + a[4] * x * x
            + a[5] * y * y
            + a[6] * z * z
            + a[7] * x * y
            + a[8] * x * z
            + a[9] * y * z)
}

pub struct Context<'a> {
    pub(crate) t: &'a [f64],
    pub(crate) measured: &'a [f64],
    pub(crate) phase: &'a [f64],
    pub(crate) snr: &'a [f64],
    pub(crate) coeff: &'a [f64],
    pub(crate) heights: &'a [f64],
    pub(crate) density: &'a [f64],
    // dt, wavelength, range_gate, m_range, SNR-roughness-enabled
    pub(crate) config: &'a [f64],
    #[cfg(feature = "pipeline")]
    pub(crate) gcrs: Option<&'a crate::study::gcrs::Geometry>,
}
impl Context<'_> {
    fn forward(&self, x: &[f64], out: &mut [f64]) -> bool {
        #[cfg(feature = "pipeline")]
        if let Some(geometry) = self.gcrs {
            return geometry.forward(x, self.t, self.coeff, self.heights, self.density, self.config, out);
        }
        let n = self.t.len();
        let dt = self.config[0];
        let wavelength = self.config[1];
        let vmax = norm(&x[3..6]);
        if x.len() != 7 || x[6] <= 0. || vmax <= 0. || !x.iter().all(|v| v.is_finite()) {
            return false;
        }
        let direction = [x[3] / vmax, x[4] / vmax, x[5] / vmax];
        let end = self.t.iter().copied().fold(0., f64::max) + 10. * dt;
        if end > 30. || self.t.iter().any(|t| *t < 0.) {
            return false;
        }
        let mut position = [x[0], x[1], x[2]];
        let mut speed = vmax;
        let mut times = Vec::with_capacity((end / dt) as usize + 2);
        let mut ps = Vec::with_capacity(times.capacity());
        let mut t = 0.;
        while t <= end {
            times.push(t);
            ps.push(position);
            let rho = match lerp(
                height(&position, self.coeff).clamp(0., 200000.),
                self.heights,
                self.density,
            ) {
                Some(r) => r,
                None => return false,
            };
            let k = 0.75 * rho / x[6];
            speed = 1. / (1. / speed + k * dt);
            // Preserve the Python reference's updated-speed distance convention.
            let distance = if k.abs() < 1e-30 {
                speed * dt
            } else {
                (k * dt * speed).ln_1p() / k
            };
            for j in 0..3 {
                position[j] += direction[j] * distance;
            }
            if !position.iter().all(|v| v.is_finite()) {
                return false;
            }
            t += dt;
        }
        let at = |t: f64| -> Option<[f64; 3]> {
            if t < 0. || t > *times.last().unwrap() {
                return None;
            }
            let j = times
                .partition_point(|v| *v <= t)
                .saturating_sub(1)
                .min(times.len() - 2);
            let f = (t - times[j]) / (times[j + 1] - times[j]);
            Some(std::array::from_fn(|k| {
                ps[j][k] + f * (ps[j + 1][k] - ps[j][k])
            }))
        };
        for i in 0..n {
            let p = match at(self.t[i]) {
                Some(p) => p,
                None => return false,
            };
            let range = norm(&p);
            let corrected = match at(self.t[i] + range / 299792458.) {
                Some(p) => p,
                None => return false,
            };
            let next = match at(self.t[i] + dt) {
                Some(p) => p,
                None => return false,
            };
            out[4 * i..4 * i + 3].copy_from_slice(&corrected);
            // Reference uses unshifted ranges for pulse-to-pulse phase.
            out[4 * i + 3] = wrap(4. * PI * (norm(&next) - range) / wavelength);
        }
        true
    }

    fn objective(&self, x: &[f64]) -> f64 {
        let mut out = vec![0.; 4 * self.t.len()];
        if !self.forward(x, &mut out) {
            return 1e100;
        }
        let mut cost = 0.;
        let mut previous_snr = 0.;
        for i in 0..self.t.len() {
            let w = self.snr[i].min(100.);
            for j in 0..3 {
                cost += w
                    * if j == 2 { 16. } else { 1. }
                    * (out[4 * i + j] - self.measured[3 * i + j]).powi(2);
            }
            cost += 1e6 * w * wrap(self.phase[i] - out[4 * i + 3]).powi(2);
            if self.config[4] > 0.5 {
                let gate = (norm(&out[4 * i..4 * i + 3]) - self.config[3]) / self.config[2];
                let fraction = (gate.ceil() - gate).min(gate - gate.floor());
                let snr = 10. * (self.snr[i] / (1. - fraction).powi(2)).log10();
                if i > 0 {
                    cost += 1e6 * (snr - previous_snr).abs();
                }
                previous_snr = snr;
            }
        }
        if cost.is_finite() {
            cost
        } else {
            1e100
        }
    }
}

fn physical(q: &[f64]) -> Vec<f64> {
    let mut x: Vec<f64> = q[..6].iter().map(|v| v * 1000.).collect();
    x.push(10f64.powf(q[6]));
    x
}

/// Native forward model, output [east,north,up,wrapped pulse phase] per pulse.
#[no_mangle]
pub unsafe extern "C" fn maarsy_drag_forward(
    x: *const f64,
    t: *const f64,
    n: usize,
    coeff: *const f64,
    heights: *const f64,
    rho: *const f64,
    nh: usize,
    config: *const f64,
    out: *mut f64,
) -> i32 {
    if n < 1 || nh < 2 {
        return -1;
    }
    let c = Context {
        t: slice::from_raw_parts(t, n),
        measured: &[],
        phase: &[],
        snr: &[],
        coeff: slice::from_raw_parts(coeff, 10),
        heights: slice::from_raw_parts(heights, nh),
        density: slice::from_raw_parts(rho, nh),
        config: slice::from_raw_parts(config, 5),
        #[cfg(feature = "pipeline")]
        gcrs: None,
    };
    if c.forward(
        slice::from_raw_parts(x, 7),
        slice::from_raw_parts_mut(out, 4 * n),
    ) {
        0
    } else {
        -2
    }
}

/// Full native bounded multi-start fit. No callback crosses into Python.
/// result: parameters[7],cost,NLopt status,evaluation count,covariance status.
/// covariance follows reference residual-standard-deviation finite differences.
#[no_mangle]
pub unsafe extern "C" fn maarsy_drag_fit(
    t: *const f64,
    xyz: *const f64,
    phase: *const f64,
    snr: *const f64,
    n: usize,
    coeff: *const f64,
    heights: *const f64,
    rho: *const f64,
    nh: usize,
    config: *const f64,
    starts: *const f64,
    ns: usize,
    maxeval: u32,
    result: *mut f64,
    cov: *mut f64,
    stddev: *mut f64,
    predicted: *mut f64,
) -> i32 {
    if n < 5 || nh < 2 || ns < 1 || maxeval < 20 {
        return -1;
    }
    let c = Context {
        t: slice::from_raw_parts(t, n),
        measured: slice::from_raw_parts(xyz, 3 * n),
        phase: slice::from_raw_parts(phase, n),
        snr: slice::from_raw_parts(snr, n),
        coeff: slice::from_raw_parts(coeff, 10),
        heights: slice::from_raw_parts(heights, nh),
        density: slice::from_raw_parts(rho, nh),
        config: slice::from_raw_parts(config, 5),
        #[cfg(feature = "pipeline")]
        gcrs: None,
    };
    fit_context(&c, slice::from_raw_parts(starts, ns * 7), maxeval,
        slice::from_raw_parts_mut(result, 11), slice::from_raw_parts_mut(cov, 49),
        slice::from_raw_parts_mut(stddev, 4), slice::from_raw_parts_mut(predicted, n * 4))
}

pub(crate) fn fit_context(c: &Context<'_>, starts: &[f64], maxeval: u32,
    result: &mut [f64], covariance: &mut [f64], stddev: &mut [f64], out: &mut [f64]) -> i32 {
    let n = c.t.len();
    let lower = [-30., -30., 50., -700., -700., -1000., -4.];
    let upper = [30., 30., 150., 700., 700., 1000., 0.];
    let mut best = 1e100;
    let mut bestx = Vec::new();
    let mut best_status = 0.;
    let mut evaluations = 0usize;
    for start in starts.chunks(7) {
        let mut q: Vec<f64> = start[..6].iter().map(|v| v / 1000.).collect();
        q.push(start[6].max(1e-4).log10());
        for j in 0..7 {
            q[j] = q[j].clamp(lower[j], upper[j]);
        }
        // Two optimiser passes match the reference's restart-from-solution strategy.
        for pass in 0..2 {
            let f = |q: &[f64], _: Option<&mut [f64]>, calls: &mut usize| {
                *calls += 1;
                c.objective(&physical(q))
            };
            let mut opt = Nlopt::new(Algorithm::Neldermead, 7, f, Target::Minimize, 0usize);
            if opt.set_lower_bounds(&lower).is_err() || opt.set_upper_bounds(&upper).is_err() {
                return -3;
            }
            let steps = if pass == 0 {
                [0.1, 0.1, 0.1, 1., 1., 1., 0.15]
            } else {
                [0.01, 0.01, 0.01, 0.1, 0.1, 0.1, 0.03]
            };
            if opt.set_initial_step(&steps).is_err()
                || opt.set_xtol_abs(&[1e-7; 7]).is_err()
                || opt.set_ftol_rel(1e-10).is_err()
                || opt.set_maxeval(maxeval).is_err()
            {
                return -3;
            }
            let status = match opt.optimize(&mut q) {
                Ok((status, _)) => status as i32,
                Err((status, _)) => status as i32,
            };
            evaluations += opt.recover_user_data();
            let x = physical(&q);
            let value = c.objective(&x);
            if value < best {
                best = value;
                bestx = x;
                best_status = status as f64;
            }
        }
    }
    if bestx.is_empty() || best >= 1e99 {
        return -4;
    }
    result[..7].copy_from_slice(&bestx);
    result[7] = best;
    result[8] = best_status;
    result[9] = evaluations as f64;
    result[10] = 0.;
    c.forward(&bestx, out);
    let mut residuals = vec![0.; n * 4];
    for i in 0..n {
        for j in 0..3 {
            residuals[4 * i + j] = out[4 * i + j] - c.measured[3 * i + j];
        }
        residuals[4 * i + 3] = wrap(c.phase[i] - out[4 * i + 3]);
    }
    for j in 0..4 {
        let mean = (0..n).map(|i| residuals[4 * i + j]).sum::<f64>() / n as f64;
        stddev[j] = ((0..n)
            .map(|i| (residuals[4 * i + j] - mean).powi(2))
            .sum::<f64>()
            / n as f64)
            .sqrt();
    }
    covariance.fill(f64::NAN);
    if stddev.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return 0;
    }
    let steps = [50., 50., 50., 50., 50., 50., 0.1 * bestx[6] + 1e-4];
    let mut differences = vec![[0.; 7]; 4 * n];
    for j in 0..7 {
        let mut x = bestx.clone();
        x[j] += steps[j];
        let mut dp = vec![0.; 4 * n];
        if !c.forward(&x, &mut dp) {
            return 0;
        }
        for i in 0..n {
            for k in 0..4 {
                let diff = if k == 3 {
                    wrap(dp[4 * i + k] - out[4 * i + k])
                } else {
                    dp[4 * i + k] - out[4 * i + k]
                };
                differences[4 * i + k][j] = diff / stddev[k];
            }
        }
    }
    let mut normal = SMatrix::<f64, 7, 7>::zeros();
    for row in &differences {
        for j in 0..7 {
            for k in 0..7 {
                normal[(j, k)] += row[j] * row[k];
            }
        }
    }
    let sv = normal.svd(false, false).singular_values;
    if sv.min() <= sv.max() * 1e-14 {
        return 0;
    }
    if let Some(inverse) = normal.try_inverse() {
        for j in 0..7 {
            for k in 0..7 {
                covariance[j * 7 + k] = inverse[(j, k)] * steps[j] * steps[k];
            }
        }
        result[10] = 1.;
    }
    0
}
