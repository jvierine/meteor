//! Shared native trajectory sensitivity and nonlinear refinement.
use anyhow::{ensure, Result};
use nalgebra::{DMatrix, DVector, Matrix3, Vector3};
pub struct Measurements<'a> {
    pub time: &'a [f64],
    pub xyz: &'a [f64],
    pub phase: &'a [f64],
    pub snr: &'a [f64],
}
pub struct NativeFit {
    pub result: [f64; 11],
    pub covariance: Vec<f64>,
    pub std: [f64; 4],
    pub predicted: Vec<f64>,
}
pub fn fit_observations(
    observation: Measurements<'_>,
    geometry: &super::gcrs::Geometry,
    coeff: &[f64],
    heights: &[f64],
    density: &[f64],
    config: &[f64],
    starts: &[f64],
    maxeval: u32,
) -> Result<NativeFit> {
    let n = observation.time.len();
    ensure!(
        n >= 5
            && observation.xyz.len() == 3 * n
            && observation.phase.len() == n
            && observation.snr.len() == n
            && coeff.len() == 10
            && heights.len() == density.len()
            && config.len() == 5
            && starts.len() % 7 == 0,
        "trajectory input shapes"
    );
    let c = crate::trajectory::Context {
        t: observation.time,
        measured: observation.xyz,
        phase: observation.phase,
        snr: observation.snr,
        coeff,
        heights,
        density,
        config,
        gcrs: Some(geometry),
    };
    let mut fit = NativeFit {
        result: [0.; 11],
        covariance: vec![0.; 49],
        std: [0.; 4],
        predicted: vec![0.; 4 * n],
    };
    let status = crate::trajectory::fit_context(
        &c,
        starts,
        maxeval,
        &mut fit.result,
        &mut fit.covariance,
        &mut fit.std,
        &mut fit.predicted,
    );
    ensure!(status == 0, "native fit status {status}");
    Ok(fit)
}
pub fn radiant_from_gcrs(
    state: &[f64; 6],
    ecliptic: &Matrix3<f64>,
    solar: f64,
) -> Result<[f64; 6]> {
    let r = Vector3::from_column_slice(&state[..3]);
    let v = Vector3::from_column_slice(&state[3..]);
    let mu = 3.986004418e14;
    let energy = v.norm_squared() - 2. * mu / r.norm();
    ensure!(energy > 0., "Earth-bound state");
    let h = r.cross(&v);
    let ecc = v.cross(&h) / mu - r / r.norm();
    let e = ecc.norm();
    ensure!(e > 1., "elliptic state");
    let p = ecc / e;
    let q = h.normalize().cross(&p);
    let nu = -(-1. / e).acos();
    let u = -(-nu.sin() * p + (e + nu.cos()) * q).normalize();
    let ec = ecliptic * u;
    Ok([
        u.y.atan2(u.x).to_degrees().rem_euclid(360.),
        u.z.asin().to_degrees(),
        energy.sqrt(),
        (ec.y.atan2(ec.x).to_degrees() - solar + 180.).rem_euclid(360.) - 180.,
        ec.z.asin().to_degrees(),
        solar,
    ])
}
pub fn wrap(a: f64) -> f64 {
    a.sin().atan2(a.cos())
}
pub fn physical(q: &[f64]) -> [f64; 7] {
    [
        q[0] * 1000.,
        q[1] * 1000.,
        q[2] * 1000.,
        q[3] * 1000.,
        q[4] * 1000.,
        q[5] * 1000.,
        10_f64.powf(q[6]),
    ]
}
pub fn parameters(x: &[f64]) -> Vec<f64> {
    let mut q = x[..6].iter().map(|v| v / 1000.).collect::<Vec<_>>();
    q.push(x[6].log10());
    q
}
pub fn jacobian(
    q: &[f64],
    forward: &impl Fn(&[f64]) -> Result<Vec<f64>>,
    weight: &[f64],
) -> Result<DMatrix<f64>> {
    let mut j = DMatrix::zeros(weight.len(), 7);
    for k in 0..7 {
        let mut a = q.to_vec();
        let mut b = q.to_vec();
        a[k] += 0.001;
        b[k] -= 0.001;
        let a = forward(&physical(&a))?;
        let b = forward(&physical(&b))?;
        for r in 0..weight.len() {
            j[(r, k)] = weight[r]
                * if r % 4 == 3 {
                    wrap(a[r] - b[r]) / 0.002
                } else {
                    (a[r] - b[r]) / 0.002
                };
        }
    }
    Ok(j)
}
pub fn refine(
    mut q: Vec<f64>,
    target: &[f64],
    forward: &impl Fn(&[f64]) -> Result<Vec<f64>>,
    weight: &[f64],
) -> Result<(Vec<f64>, usize, bool)> {
    let bound = |q: &mut Vec<f64>| {
        for (k, (lo, hi)) in [
            (-30., 30.),
            (-30., 30.),
            (50., 150.),
            (-700., 700.),
            (-700., 700.),
            (-1000., 1000.),
            (-4., 0.),
        ]
        .iter()
        .enumerate()
        {
            q[k] = q[k].clamp(*lo, *hi);
        }
    };
    bound(&mut q);
    let residual = |q: &[f64]| -> Result<DVector<f64>> {
        let y = forward(&physical(q))?;
        Ok(DVector::from_iterator(
            weight.len(),
            (0..weight.len()).map(|i| {
                weight[i]
                    * if i % 4 == 3 {
                        wrap(target[i] - y[i])
                    } else {
                        target[i] - y[i]
                    }
            }),
        ))
    };
    for iteration in 0..12 {
        let r = residual(&q)?;
        let cost = r.norm_squared();
        let svd = jacobian(&q, forward, weight)?.svd(true, true);
        let tol = svd.singular_values[0] * 1e-10;
        let step = svd.solve(&r, tol).map_err(|e| anyhow::anyhow!(e))?;
        if step.rows(0, 6).norm() < 1e-7 && step[6].abs() < 1e-5 {
            return Ok((q, iteration, true));
        }
        let mut improved = false;
        for alpha in [1., 0.5, 0.25, 0.125, 0.0625, 0.03125] {
            let mut candidate: Vec<_> = q
                .iter()
                .zip(step.iter())
                .map(|(a, d)| a + alpha * d)
                .collect();
            bound(&mut candidate);
            let next = residual(&candidate)?.norm_squared();
            if next < cost {
                q = candidate;
                improved = true;
                if cost - next < 1e-8 * cost.max(1.) {
                    return Ok((q, iteration + 1, true));
                }
                break;
            }
        }
        if !improved {
            return Ok((q, iteration + 1, true));
        }
    }
    Ok((q, 12, false))
}
