//! Correlated ECEF sampling and circular-aware WMPL ensemble statistics.
use anyhow::{ensure, Context, Result};
use nalgebra::{DMatrix, DVector};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};
pub const D: usize = 16;
pub struct Worker {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}
impl Worker {
    pub fn start(python: &Path, worker: &Path, root: &Path, ephemeris: &Path) -> Result<Self> {
        let mut child = Command::new(python)
            .arg("-u")
            .arg(worker)
            .arg("--wmpl-root")
            .arg(root)
            .arg("--ephemeris")
            .arg(ephemeris)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        Ok(Self {
            input: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
        })
    }
    pub fn query(&mut self, epoch: f64, states: &[Vec<f64>], frame: &str) -> Result<Vec<Vec<f64>>> {
        serde_json::to_writer(
            &mut self.input,
            &json!({"epoch":epoch,"states":states,"frame":frame}),
        )?;
        self.input.write_all(b"\n")?;
        self.input.flush()?;
        let mut line = String::new();
        ensure!(self.output.read_line(&mut line)? > 0, "WMPL worker exited");
        let v: Value = serde_json::from_str(&line).context("WMPL response")?;
        ensure!(
            v["epoch_jd_utc"].as_f64().is_some_and(|jd|
                (jd - (2440587.5 + epoch / 86400.)).abs() <= 1e-8),
            "WMPL reference epoch differs from the archived state epoch: {v}"
        );
        let rows = v["rows"]
            .as_array()
            .context(format!("WMPL adapter error: {v}"))?;
        ensure!(rows.len() == states.len(), "WMPL changed sample count");
        Ok(rows
            .iter()
            .map(|r| (0..D).map(|i| r[i].as_f64().unwrap_or(f64::NAN)).collect())
            .collect())
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
pub fn factor(cov: &[f64]) -> Result<(DMatrix<f64>, bool)> {
    ensure!(
        cov.len() == 36 && cov.iter().all(|v| v.is_finite()),
        "missing/nonfinite ECEF covariance"
    );
    let scale: Vec<_> = (0..6)
        .map(|i| {
            if cov[6 * i + i] > 0. {
                cov[6 * i + i].sqrt()
            } else {
                1.
            }
        })
        .collect();
    ensure!(
        (0..6).all(|i| cov[6 * i + i] >= 0.),
        "negative covariance diagonal"
    );
    let m = DMatrix::from_fn(6, 6, |i, j| cov[6 * i + j] / scale[i] / scale[j]);
    ensure!((&m - m.transpose()).amax() < 1e-6, "asymmetric covariance");
    let eig = ((m.clone() + m.transpose()) * 0.5).symmetric_eigen();
    ensure!(
        eig.eigenvalues.min() >= -1e-10 * eig.eigenvalues.max().max(1.),
        "ECEF covariance is not positive semidefinite"
    );
    let clipped = eig.eigenvalues.min() < 0.;
    let l = DMatrix::from_diagonal(&DVector::from_vec(scale))
        * eig.eigenvectors
        * DMatrix::from_diagonal(&eig.eigenvalues.map(|x| x.max(0.).sqrt()));
    Ok((l, clipped))
}
pub fn samples(
    state: &[f64],
    l: &DMatrix<f64>,
    count: usize,
    name: &str,
    seed: u64,
) -> Vec<Vec<f64>> {
    let mut h = Sha256::new();
    h.update(name.as_bytes());
    h.update(seed.to_le_bytes());
    h.update(b"wmpl-ecef-covariance-v1");
    let mut rng = StdRng::from_seed(h.finalize().into());
    (0..count)
        .map(|_| {
            let mut z = vec![0.; 6];
            for k in (0..6).step_by(2) {
                let radius = (-2. * rng.gen::<f64>().max(f64::MIN_POSITIVE).ln()).sqrt();
                let a = std::f64::consts::TAU * rng.gen::<f64>();
                z[k] = radius * a.cos();
                z[k + 1] = radius * a.sin();
            }
            let d = l * DVector::from_vec(z);
            (0..6).map(|i| state[i] + d[i]).collect()
        })
        .collect()
}
fn angular(i: usize) -> bool {
    matches!(i, 3 | 4 | 5 | 7 | 9 | 11)
}
pub fn quantile(v: &[f64], p: f64) -> f64 {
    let mut a: Vec<_> = v.iter().copied().filter(|v| v.is_finite()).collect();
    if a.is_empty() {
        return f64::NAN;
    }
    a.sort_by(f64::total_cmp);
    let x = p * (a.len() - 1) as f64;
    a[x.floor() as usize] + x.fract() * (a[x.ceil() as usize] - a[x.floor() as usize])
}
pub struct Stats {
    pub sigma: Vec<f64>,
    pub cov: Vec<f64>,
    pub counts: Vec<u32>,
    pub quantiles: Vec<f64>,
    pub radius: [f64; 2],
    pub valid: u32,
    pub hyper_fraction: f64,
}
pub fn moments(rows: &[Vec<f64>], nominal: &[f64]) -> Stats {
    let center: Vec<_> = (0..D)
        .map(|i| {
            if nominal[i].is_finite() {
                nominal[i]
            } else {
                rows.iter()
                    .map(|r| r[i])
                    .find(|x| x.is_finite())
                    .unwrap_or(f64::NAN)
            }
        })
        .collect();
    let values: Vec<Vec<_>> = rows
        .iter()
        .map(|r| {
            (0..D)
                .map(|i| {
                    if angular(i) && r[i].is_finite() {
                        center[i] + (r[i] - center[i] + 180.).rem_euclid(360.) - 180.
                    } else {
                        r[i]
                    }
                })
                .collect()
        })
        .collect();
    let mut cov = vec![f64::NAN; D * D];
    let mut counts = vec![0; D * D];
    for i in 0..D {
        for j in 0..D {
            let valid: Vec<_> = values
                .iter()
                .filter(|r| r[i].is_finite() && r[j].is_finite())
                .collect();
            let n = valid.len();
            counts[D * i + j] = n as u32;
            if n > 1 {
                let a = valid.iter().map(|r| r[i]).sum::<f64>() / n as f64;
                let b = valid.iter().map(|r| r[j]).sum::<f64>() / n as f64;
                cov[D * i + j] =
                    valid.iter().map(|r| (r[i] - a) * (r[j] - b)).sum::<f64>() / (n - 1) as f64;
            }
        }
    }
    let sigma = (0..D)
        .map(|i| {
            if cov[D * i + i].is_finite() {
                cov[D * i + i].max(0.).sqrt()
            } else {
                f64::NAN
            }
        })
        .collect();
    let qs = (0..D)
        .flat_map(|i| {
            let v: Vec<_> = values.iter().map(|r| r[i]).collect();
            [0.025, 0.5, 0.975].map(|p| quantile(&v, p))
        })
        .collect();
    let sep: Vec<_> = rows
        .iter()
        .filter(|r| r[7].is_finite() && r[8].is_finite())
        .map(|r| {
            let b = r[8].to_radians();
            let b0 = nominal[8].to_radians();
            (b.sin() * b0.sin() + b.cos() * b0.cos() * (r[7] - nominal[7]).to_radians().cos())
                .clamp(-1., 1.)
                .acos()
                .to_degrees()
        })
        .collect();
    let valid = rows.iter().filter(|r| r[6].is_finite()).count() as u32;
    let hyper = rows
        .iter()
        .filter(|r| r[1].is_finite() && r[1] >= 1.)
        .count();
    Stats {
        sigma,
        cov,
        counts,
        quantiles: qs,
        radius: [quantile(&sep, 0.68), quantile(&sep, 0.95)],
        valid,
        hyper_fraction: if valid > 0 {
            hyper as f64 / valid as f64
        } else {
            f64::NAN
        },
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn circular_errors_are_not_wrapping_artifacts() {
        let mut nominal = vec![0.; D];
        nominal[7] = 179.;
        let mut rows = vec![vec![0.; D]; 2];
        rows[0][7] = 179.;
        rows[1][7] = -179.;
        let s = moments(&rows, &nominal);
        assert!((s.sigma[7] - 2_f64.sqrt()).abs() < 1e-12);
        assert_eq!(s.quantiles[7 * 3 + 1], 180.);
    }
    #[test]
    fn preserves_cross_covariance() {
        let mut c = DMatrix::<f64>::identity(6, 6) * 4.;
        c[(0, 3)] = 2.;
        c[(3, 0)] = 2.;
        let raw: Vec<_> = (0..6)
            .flat_map(|i| (0..6).map(move |j| (i, j)))
            .map(|(i, j)| c[(i, j)])
            .collect();
        let (l, _) = factor(&raw).unwrap();
        assert!((&l * l.transpose() - c).amax() < 1e-10);
        let s = samples(&[0.; 6], &l, 50000, "test", 1);
        let cross = s.iter().map(|s| s[0] * s[3]).sum::<f64>() / s.len() as f64;
        assert!((cross - 2.).abs() < 0.1);
    }
    #[test]
    fn rejects_indefinite_covariance() {
        let mut c = vec![0.; 36];
        for i in 0..6 {
            c[6 * i + i] = 1.;
        }
        c[1] = 2.;
        c[6] = 2.;
        assert!(factor(&c).is_err());
    }
}
