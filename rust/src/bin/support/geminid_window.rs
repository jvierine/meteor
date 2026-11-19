//! External moving shower reference; no fixed equatorial admission window.
use anyhow::{ensure, Result};
pub struct MovingShower {
    pub table: Vec<f64>,
}
impl MovingShower {
    pub fn load(path: &std::path::Path) -> Result<Self> {
        let table = hdf5::File::open(path)?
            .dataset("solar_longitude_sce_longitude_beta_vg_dispersion")?
            .read_raw::<f64>()?;
        ensure!(
            table.len() >= 10 && table.len() % 5 == 0,
            "invalid shower reference"
        );
        ensure!(
            table
                .chunks_exact(5)
                .all(|r| r.iter().all(|v| v.is_finite())),
            "nonfinite reference"
        );
        ensure!(
            table
                .chunks_exact(5)
                .zip(table.chunks_exact(5).skip(1))
                .all(|(a, b)| b[0] > a[0]),
            "unordered reference"
        );
        Ok(Self { table })
    }
    pub fn separation(&self, r: &[f64; 6]) -> Result<f64> {
        let t = &self.table;
        let n = t.len() / 5;
        ensure!(
            r[5] >= t[0] - 1. && r[5] <= t[5 * (n - 1)] + 1.,
            "outside shower reference dates"
        );
        let j = (0..n)
            .take_while(|i| t[5 * i] <= r[5])
            .last()
            .unwrap_or(0)
            .min(n - 2);
        let w = ((r[5] - t[5 * j]) / (t[5 * (j + 1)] - t[5 * j])).clamp(0., 1.);
        let lon = t[5 * j + 1] + w * (t[5 * (j + 1) + 1] - t[5 * j + 1]);
        let lat = t[5 * j + 2] + w * (t[5 * (j + 1) + 2] - t[5 * j + 2]);
        Ok((r[4].to_radians().sin() * lat.to_radians().sin()
            + r[4].to_radians().cos() * lat.to_radians().cos() * (r[3] - lon).to_radians().cos())
        .clamp(-1., 1.)
        .acos()
        .to_degrees())
    }
    pub fn member(&self, r: &[f64; 6], radius: f64, lo: f64, hi: f64) -> Result<bool> {
        Ok(r[2] >= lo && r[2] <= hi && self.separation(r)? <= radius)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn moving_selection_wraps_and_follows_epoch() {
        let s = MovingShower {
            table: vec![250., 359., 10., 34., 1.5, 252., 361., 10., 34., 1.5],
        };
        assert!(s
            .member(&[0., 0., 34000., 0., 10., 251.], 0.1, 30000., 40000.)
            .unwrap());
        assert!(!s
            .member(&[0., 0., 34000., 0., 10., 250.], 0.1, 30000., 40000.)
            .unwrap());
        // RA/Dec are deliberately irrelevant to SCE membership.
        assert!(s
            .member(&[90., -80., 34000., 0., 10., 251.], 0.1, 30000., 40000.)
            .unwrap());
    }
    #[test]
    fn projected_longitude_interval_is_not_the_spherical_cone() {
        let s = MovingShower {
            table: vec![250., 209., 11., 34., 1.5, 252., 209., 11., 34., 1.5],
        };
        assert!(s
            .member(&[0., 0., 34000., 213., 11., 251.], 5., 30000., 40000.)
            .unwrap());
        assert!(!s
            .member(&[0., 0., 34000., 213., 15., 251.], 5., 30000., 40000.)
            .unwrap());
        assert!(!s
            .member(&[0., 0., 29999., 209., 11., 251.], 5., 30000., 40000.)
            .unwrap());
    }
}
