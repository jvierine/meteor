//! SOFA transformations, measured IERS Earth orientation, and Earth asymptotes.
use anyhow::{ensure, Context, Result};
use nalgebra::{Matrix3, Vector3};
use std::path::Path;

pub struct Frames {
    eop: Vec<[f64; 4]>,
}
impl Frames {
    #[cfg(test)]
    pub(crate) fn zero_eop_fixture() -> Self {
        Self { eop: vec![[59000., 0., 0., 0.], [61000., 0., 0., 0.], [62000., 0., 0., 0.]] }
    }
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let mut eop = Vec::new();
        for line in text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        {
            let v: Vec<f64> = line
                .split_whitespace()
                .map(str::parse)
                .collect::<std::result::Result<_, _>>()?;
            ensure!(v.len() >= 8, "invalid IERS C04 row");
            eop.push([v[4], v[5], v[6], v[7]]);
        }
        ensure!(eop.len() > 2, "empty IERS C04 table");
        Ok(Self { eop })
    }
    pub fn orientation(&self, epoch: f64) -> Result<Matrix3<f64>> {
        let day = 40587. + epoch / 86400.;
        let j = self.eop.partition_point(|v| v[0] <= day).saturating_sub(1);
        ensure!(
            j + 1 < self.eop.len() && day >= self.eop[0][0],
            "IERS table does not cover event"
        );
        let a = self.eop[j];
        let b = self.eop[j + 1];
        let f = (day - a[0]) / (b[0] - a[0]);
        let interp = |k: usize| a[k] + f * (b[k] - a[k]);
        let xp = interp(1).to_radians() / 3600.;
        let yp = interp(2).to_radians() / 3600.;
        let dut1 = interp(3);
        let (tai1, tai2) =
            sofars::ts::utctai(2400000.5, day).map_err(|e| anyhow::anyhow!("UTC to TAI: {e}"))?;
        let (tt1, tt2) =
            sofars::ts::taitt(tai1, tai2).map_err(|e| anyhow::anyhow!("TAI to TT: {e}"))?;
        let r = sofars::pnp::c2t06a(tt1, tt2, 2400000.5, day + dut1 / 86400., xp, yp);
        Ok(Matrix3::from_fn(|i, j| r[i][j]).transpose())
    }
    /// [RA,Dec,geocentric speed, sun-relative ecliptic lon,lat,solar lon].
    pub fn radiant(&self, state: &[f64], epoch: f64) -> Result<[f64; 6]> {
        ensure!(
            state.len() >= 6 && state[..6].iter().all(|v| v.is_finite()),
            "invalid fitted state"
        );
        let lat = 69.29836217360676f64.to_radians();
        let lon = 16.04139069818655f64.to_radians();
        let rotation = Matrix3::from_row_slice(&[
            -lon.sin(),
            -lat.sin() * lon.cos(),
            lat.cos() * lon.cos(),
            lon.cos(),
            -lat.sin() * lon.sin(),
            lat.cos() * lon.sin(),
            0.,
            lat.cos(),
            lat.sin(),
        ]);
        let a = 6378137.;
        let e2 = 6.6943799901413165e-3;
        let n = a / (1. - e2 * lat.sin().powi(2)).sqrt();
        let origin = Vector3::new(
            (n + 1.) * lat.cos() * lon.cos(),
            (n + 1.) * lat.cos() * lon.sin(),
            (n * (1. - e2) + 1.) * lat.sin(),
        );
        let r_ecef = origin + rotation * Vector3::from_column_slice(&state[..3]);
        let v_ecef = rotation * Vector3::from_column_slice(&state[3..6]);
        let matrix = self.orientation(epoch)?;
        let derivative = self.orientation(epoch + 0.5)? - self.orientation(epoch - 0.5)?;
        let r = matrix * r_ecef;
        let v = matrix * v_ecef + derivative * r_ecef;
        let mu = 3.986004418e14;
        let energy = v.norm_squared() - 2. * mu / r.norm();
        ensure!(energy > 0., "Earth-bound fitted state");
        let h = r.cross(&v);
        let ecc = v.cross(&h) / mu - r / r.norm();
        let e = ecc.norm();
        ensure!(e > 1., "no incoming asymptote");
        let p = ecc / e;
        let q = h.normalize().cross(&p);
        let nu = (-1. / e).acos() * -1.;
        let u = -(-nu.sin() * p + (e + nu.cos()) * q).normalize();
        let ecliptic = sofars::coords::ecm06(2451545., 0.);
        let ecliptic = Matrix3::from_fn(|i, j| ecliptic[i][j]);
        let ec = ecliptic * u;
        let ra = u.y.atan2(u.x).to_degrees().rem_euclid(360.);
        let dec = u.z.asin().to_degrees();
        let day = 40587. + epoch / 86400.;
        let (tai1, tai2) =
            sofars::ts::utctai(2400000.5, day).map_err(|e| anyhow::anyhow!("UTC to TAI: {e}"))?;
        let (tt1, tt2) =
            sofars::ts::taitt(tai1, tai2).map_err(|e| anyhow::anyhow!("TAI to TT: {e}"))?;
        let (earth, _) =
            sofars::eph::epv00(tt1, tt2).context("SOFA ephemeris outside valid interval")?;
        let sun = ecliptic * (-Vector3::from_column_slice(&earth[0]));
        let slon = sun.y.atan2(sun.x).to_degrees().rem_euclid(360.);
        let longitude = (ec.y.atan2(ec.x).to_degrees() - slon + 180.).rem_euclid(360.) - 180.;
        Ok([
            ra,
            dec,
            energy.sqrt(),
            longitude,
            ec.z.asin().to_degrees(),
            slon,
        ])
    }
}

pub fn geminid(reference: &[f64; 6]) -> bool {
    geminid_with_limits(reference, 10., 28000., 42000.)
}
pub fn geminid_with_limits(reference: &[f64;6], radius_deg:f64, speed_min:f64, speed_max:f64)->bool {
    let ra = reference[0].to_radians();
    let dec = reference[1].to_radians();
    let cosine = dec.sin() * 32.5f64.to_radians().sin()
        + dec.cos() * 32.5f64.to_radians().cos() * (ra - 113.2f64.to_radians()).cos();
    cosine.clamp(-1., 1.).acos().to_degrees() < radius_deg
        && reference[2] > speed_min
        && reference[2] < speed_max
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn geminid_membership_requires_both_radiant_and_geocentric_velocity() {
        let mut r=[113.2,32.5,35000.,0.,0.,262.];
        assert!(geminid_with_limits(&r,5.,30000.,40000.));
        r[2]=50000.;assert!(!geminid_with_limits(&r,5.,30000.,40000.));
        r[2]=35000.;r[0]=140.;assert!(!geminid_with_limits(&r,5.,30000.,40000.));
    }
}
