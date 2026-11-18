//! Inertial drag/gravity propagation with a rotating radar and atmosphere.
use super::radiant::Frames;
use anyhow::{ensure, Result};
use nalgebra::{Matrix3, UnitQuaternion, Vector3};

pub struct Geometry {
    origin: Vector3<f64>,
    enu: Matrix3<f64>,
    duration: f64,
    spin: Matrix3<f64>,
    rotations: Vec<Matrix3<f64>>,
}
impl Geometry {
    pub fn new(frames: &Frames, epoch: f64, duration: f64) -> Result<Self> {
        let duration = duration.max(0.1) + 0.1;
        ensure!(duration < 31., "invalid trajectory duration");
        let r0 = frames.orientation(epoch)?;
        let derivative = frames.orientation(epoch + 0.5)? - frames.orientation(epoch - 0.5)?;
        let (origin, enu) = site();
        let raw_spin = derivative * r0.transpose();
        let spin = (raw_spin - raw_spin.transpose()) / 2.;
        let start = UnitQuaternion::from_matrix(&r0);
        let end = UnitQuaternion::from_matrix(&frames.orientation(epoch + duration)?);
        let rotations = (0..=(duration / 0.0005).ceil() as usize + 1).map(|i| start.slerp(&end, i as f64 * 0.0005 / duration).to_rotation_matrix().into_inner()).collect();
        Ok(Self { origin, enu, duration, spin, rotations })
    }
    fn rotation(&self, t: f64) -> Matrix3<f64> {
        let index = (t / 0.0005).max(0.);
        let i = (index.floor() as usize).min(self.rotations.len() - 2);
        self.rotations[i] + (self.rotations[i + 1] - self.rotations[i]) * (index - i as f64)
    }
    pub fn state(&self, initial: &[f64]) -> [f64; 6] {
        let rotation = self.rotation(0.);
        let r = rotation * (self.origin + self.enu * Vector3::from_column_slice(&initial[..3]));
        let v = rotation * self.enu * Vector3::from_column_slice(&initial[3..6]) + self.spin * r;
        [r.x, r.y, r.z, v.x, v.y, v.z]
    }
    fn local(&self, r: Vector3<f64>, t: f64) -> Vector3<f64> {
        self.enu.transpose() * (self.rotation(t).transpose() * r - self.origin)
    }
    pub fn forward(&self, initial: &[f64], times: &[f64], coeff: &[f64], heights: &[f64], density: &[f64], config: &[f64], out: &mut [f64]) -> bool {
        if initial.len() != 7 || initial[6] <= 0. || !initial.iter().all(|v| v.is_finite()) || times.iter().any(|t| *t < 0.) { return false; }
        let state = self.state(initial);
        let mut r = Vector3::from_column_slice(&state[..3]);
        let mut v = Vector3::from_column_slice(&state[3..]);
        let dt = config[0];
        let end = times.iter().copied().fold(0., f64::max) + 10. * dt;
        if end >= self.duration || dt <= 0. { return false; }
        let acceleration = |r: Vector3<f64>, v: Vector3<f64>, t: f64| -> Option<Vector3<f64>> {
            let local = self.local(r, t);
            let h = crate::trajectory::height(&[local.x, local.y, local.z], coeff).clamp(0., 200000.);
            let rho = crate::trajectory::lerp(h, heights, density)?;
            let relative = v - self.spin * r;
            Some(-3.986004418e14 * r / r.norm().powi(3) - 0.75 * rho / initial[6] * relative.norm() * relative)
        };
        let mut positions = Vec::new();
        let steps = (end / dt).ceil() as usize + 1;
        for i in 0..=steps {
            positions.push(r);
            let t = i as f64 * dt;
            let Some(a) = acceleration(r, v, t) else { return false; };
            let r2 = r + 0.5 * dt * v; let v2 = v + 0.5 * dt * a;
            let Some(a2) = acceleration(r2, v2, t + 0.5 * dt) else { return false; };
            let r3 = r + 0.5 * dt * v2; let v3 = v + 0.5 * dt * a2;
            let Some(a3) = acceleration(r3, v3, t + 0.5 * dt) else { return false; };
            let r4 = r + dt * v3; let v4 = v + dt * a3;
            let Some(a4) = acceleration(r4, v4, t + dt) else { return false; };
            r += dt / 6. * (v + 2. * v2 + 2. * v3 + v4);
            v += dt / 6. * (a + 2. * a2 + 2. * a3 + a4);
            if !r.iter().chain(v.iter()).all(|x| x.is_finite()) { return false; }
        }
        let at = |t: f64| {
            let index = t / dt;
            let i = index.floor() as usize;
            self.local(positions[i] + (positions[i + 1] - positions[i]) * (index - i as f64), t)
        };
        for (i, t) in times.iter().copied().enumerate() {
            let range = at(t).norm();
            // Retain the reference transmit-pulse timestamp and one-way delay convention.
            let p = at(t + range / 299792458.);
            out[4 * i..4 * i + 3].copy_from_slice(p.as_slice());
            let phase = 4. * std::f64::consts::PI * (at(t + dt).norm() - range) / config[1];
            out[4 * i + 3] = phase.sin().atan2(phase.cos());
        }
        true
    }
}

fn site() -> (Vector3<f64>, Matrix3<f64>) {
    let lat = 69.29836217360676_f64.to_radians();
    let lon = 16.04139069818655_f64.to_radians();
    let enu = Matrix3::from_row_slice(&[-lon.sin(), -lat.sin()*lon.cos(), lat.cos()*lon.cos(), lon.cos(), -lat.sin()*lon.sin(), lat.cos()*lon.sin(), 0., lat.cos(), lat.sin()]);
    let e2 = 6.6943799901413165e-3;
    let n = 6378137. / (1. - e2 * lat.sin().powi(2)).sqrt();
    (Vector3::new((n + 1.)*lat.cos()*lon.cos(), (n + 1.)*lat.cos()*lon.sin(), (n*(1.-e2) + 1.)*lat.sin()), enu)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn per_pulse_rotation_and_velocity_include_earth_rotation() {
        let frames = Frames::zero_eop_fixture();
        let epoch = 1671062400.;
        let g = Geometry::new(&frames, epoch, 1.).unwrap();
        for t in [0., 0.12345, 0.5, 1.] {
            assert!((g.rotation(t) - frames.orientation(epoch + t).unwrap()).norm() < 2e-9);
        }
        let state = g.state(&[0., 0., 95000., 0., 0., 0., 0.1]);
        let v = Vector3::from_column_slice(&state[3..]);
        assert!(v.norm() > 160. && v.norm() < 180.);
        assert!((v - g.spin * Vector3::from_column_slice(&state[..3])).norm() < 1e-10);
    }
    #[test]
    fn vacuum_fall_matches_independent_short_arc_gravity() {
        let frames = Frames::zero_eop_fixture();
        let g = Geometry::new(&frames, 1671062400., 0.3).unwrap();
        let state = [0., 0., 100000., 0., 0., 0., 0.1];
        let mut out = [0.; 8];
        assert!(g.forward(&state, &[0., 0.2], &[95.,0.,0.,1.,0.,0.,0.,0.,0.,0.], &[0.,200000.], &[0.,0.], &[0.001,299792458./53.5e6,150.,80000.,0.], &mut out));
        let r = Vector3::from_column_slice(&g.state(&state)[..3]).norm();
        let t = 0.2 + 100000. / 299792458.;
        let expected = 100000. - 0.5 * 3.986004418e14 / (r*r) * t*t;
        assert!((out[6] - expected).abs() < 0.002, "{} vs {expected}", out[6]);
    }
    #[test]
    fn inertial_fit_recovers_a_synthetic_entry_from_a_perturbed_start() {
        let g = Geometry::new(&Frames::zero_eop_fixture(), 1671062400., 0.3).unwrap();
        let truth = [100., -200., 100000., 6000., 14000., -30000., 0.05];
        let times: Vec<_> = (0..100).map(|i| i as f64 * 0.002).collect();
        let coeff = [95.,0.,0.,1.,0.,0.,0.,0.,0.,0.];
        let heights = [0.,200000.]; let density = [5e-9,5e-9];
        let config = [0.001,299792458./53.5e6,150.,80000.,0.];
        let mut measurements = vec![0.;times.len()*4];
        assert!(g.forward(&truth, &times, &coeff, &heights, &density, &config, &mut measurements));
        let xyz: Vec<_> = measurements.chunks_exact(4).flat_map(|p| p[..3].iter().copied()).collect();
        let phase: Vec<_> = measurements.chunks_exact(4).map(|p|p[3]).collect();
        let snr = vec![63.;times.len()];
        let context = crate::trajectory::Context { t:&times, measured:&xyz, phase:&phase, snr:&snr, coeff:&coeff, heights:&heights, density:&density, config:&config, gcrs:Some(&g) };
        let start = [110.,-210.,100005.,6020.,13980.,-29970.,0.055];
        let mut result = [0.;11]; let mut covariance = [0.;49]; let mut std = [0.;4]; let mut predicted=vec![0.;measurements.len()];
        assert_eq!(crate::trajectory::fit_context(&context, &start, 10000, &mut result, &mut covariance, &mut std, &mut predicted), 0);
        assert!((0..3).map(|i|(result[i]-truth[i]).powi(2)).sum::<f64>().sqrt() < 0.05, "{result:?}");
        assert!((3..6).map(|i|(result[i]-truth[i]).powi(2)).sum::<f64>().sqrt() < 1., "{result:?}");
    }
}
