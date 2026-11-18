//! Read-only catalogue convention audit; derived columns are atomic HDF5 sidecars.
#[cfg(feature = "pipeline")]
mod audit {
    use anyhow::{ensure, Result};
    use clap::Parser;
    use maarsy_native::study::{
        io,
        radiant::{geminid, Frames},
    };
    use nalgebra::{Matrix3, Vector3};
    use serde_json::json;
    use std::path::PathBuf;
    const AU: f64 = 149597870700.;
    const MU: f64 = 1.32712440018e20;
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        catalogue: PathBuf,
        #[arg(long)]
        eop: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        inventory_root: Option<PathBuf>,
        /// Compact, row-addressable 2016--2023 detection/orbit epoch index.
        #[arg(long)]
        epoch_index: Option<PathBuf>,
        #[arg(long, default_value = "20221212")]
        start_day: String,
        #[arg(long, default_value = "20221216")]
        end_day: String,
    }
    fn wrap(v: f64) -> f64 {
        (v + 180.).rem_euclid(360.) - 180.
    }
    fn quantile(v: &[f64], q: f64) -> f64 {
        let mut v: Vec<_> = v.iter().copied().filter(|v| v.is_finite()).collect();
        v.sort_by(f64::total_cmp);
        if v.is_empty() {
            return f64::NAN;
        }
        let p = q * (v.len() - 1) as f64;
        v[p.floor() as usize] + (v[p.ceil() as usize] - v[p.floor() as usize]) * p.fract()
    }
    fn earth(epoch: f64) -> Result<(Vector3<f64>, f64)> {
        let day = 40587. + epoch / 86400.;
        let (a, b) = sofars::ts::utctai(2400000.5, day).map_err(|e| anyhow::anyhow!("UTC: {e}"))?;
        let (a, b) = sofars::ts::taitt(a, b).map_err(|e| anyhow::anyhow!("TT: {e}"))?;
        let (p, _) = sofars::eph::epv00(a, b)
            .ok_or_else(|| anyhow::anyhow!("epv00 outside supported dates"))?;
        let r = sofars::coords::ecm06(2451545., 0.);
        let r = Matrix3::from_fn(|i, j| r[i][j]);
        let sun = r * -Vector3::from_column_slice(&p[0]);
        Ok((
            r * Vector3::from_column_slice(&p[1]) * (AU / 86400.),
            sun.y.atan2(sun.x).to_degrees().rem_euclid(360.),
        ))
    }
    // Catalogue a is AU, angles are degrees, and the anomaly is true anomaly.
    fn velocity(k: &[f64]) -> Result<Vector3<f64>> {
        let p = k[0] * AU * (1. - k[1] * k[1]);
        ensure!(p > 0. && p.is_finite(), "invalid orbital semilatus rectum");
        let (si, ci) = k[2].to_radians().sin_cos();
        let (sw, cw) = k[3].to_radians().sin_cos();
        let (so, co) = k[4].to_radians().sin_cos();
        let (sn, cn) = k[5].to_radians().sin_cos();
        let x = -(MU / p).sqrt() * sn;
        let y = (MU / p).sqrt() * (k[1] + cn);
        Ok(Vector3::new(
            (co * cw - so * sw * ci) * x + (-co * sw - so * cw * ci) * y,
            (so * cw + co * sw * ci) * x + (-so * sw + co * cw * ci) * y,
            sw * si * x + cw * si * y,
        ))
    }
    pub fn run() -> Result<()> {
        let a = Args::parse();
        ensure!(
            a.start_day.len() == 8 && a.end_day.len() == 8 && a.start_day <= a.end_day,
            "invalid YYYYMMDD range"
        );
        ensure!(!a.output.exists(), "output exists; choose a new audit path");
        std::fs::create_dir_all(a.output.parent().unwrap())?;
        let f = hdf5::File::open(&a.catalogue)?;
        let read = |k: &str| -> Result<Vec<f64>> { Ok(f.dataset(k)?.read_raw::<f64>()?) };
        let epoch = read("t0")?;
        let kep_epoch = read("kepler_t0")?;
        let k = read("kepler")?;
        let x = read("msis_xhat")?;
        let v = read("vels")?;
        let legacy = read("slon")?;
        let stored_sun = read("sun_lon")?;
        let names = io::strings(&f.dataset("fn")?)?;
        let above = if f.link_exists("above_atmos_kepler") {
            Some((read("above_atmos_kepler")?, read("above_atmos_kepler_t0")?))
        } else {
            None
        };
        let n = epoch.len();
        ensure!(
            k.len() == 6 * n
                && x.len() == 7 * n
                && kep_epoch.len() == n
                && v.len() == n
                && legacy.len() == n
                && names.len() == n
                && stored_sun.len() == n,
            "catalogue dimensions"
        );
        let frames = Frames::load(&a.eop)?;
        let mut rows = Vec::<[f64; 19]>::new();
        let mut selected_names = Vec::new();
        let mut issues = Vec::new();
        for i in 0..n {
            if !names[i].starts_with("202212") && !names[i].contains("/202212") {
                continue;
            }
            let basename = std::path::Path::new(&names[i])
                .file_name()
                .unwrap()
                .to_string_lossy();
            if &basename[..8] < a.start_day.as_str() || &basename[..8] > a.end_day.as_str() {
                continue;
            }
            let row = (|| -> Result<[f64; 19]> {
                let r = frames.radiant(&x[i * 7..i * 7 + 7], epoch[i])?;
                let (ev, sun_orbit) = earth(kep_epoch[i])?;
                let (_, sun_detection) = earth(epoch[i])?;
                let vg = velocity(&k[i * 6..i * 6 + 6])? - ev;
                let direction = -vg.normalize();
                let lambda = direction.y.atan2(direction.x).to_degrees();
                let beta = direction.z.asin().to_degrees();
                // The historical helper uses atan2(x,y), then adds Sun+pi.
                // Also test its literal a-in-metres call against AU catalogue input.
                let literal_direction =
                    -(velocity(&k[i * 6..i * 6 + 6])? * AU.sqrt() - ev).normalize();
                let literal_lambda = literal_direction.y.atan2(literal_direction.x).to_degrees();
                let speed_ground = x[i * 7 + 3..i * 7 + 6]
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt()
                    / 1000.;
                let above_vg = if let Some((ak, at)) = &above {
                    (velocity(&ak[i * 6..i * 6 + 6])? - earth(at[i])?.0).norm() / 1000.
                } else {
                    f64::NAN
                };
                Ok([
                    epoch[i],
                    kep_epoch[i],
                    v[i],
                    speed_ground,
                    r[2] / 1000.,
                    vg.norm() / 1000.,
                    above_vg,
                    legacy[i],
                    stored_sun[i],
                    sun_orbit,
                    sun_detection,
                    wrap(lambda - sun_orbit),
                    wrap(lambda - sun_detection),
                    beta,
                    r[3],
                    r[4],
                    if geminid(&r) { 1. } else { 0. },
                    wrap(270. - lambda + sun_orbit),
                    wrap(270. - literal_lambda + sun_orbit),
                ])
            })();
            match row {
                Ok(r) => {
                    rows.push(r);
                    selected_names.push(names[i].clone());
                }
                Err(e) => issues.push(format!("{}: {e:#}", names[i])),
            }
        }
        ensure!(!rows.is_empty(), "no selected rows");
        let temporary = a.output.with_extension("partial.h5");
        let out = hdf5::File::create(&temporary)?;
        let cols = [
            "t_detection_unix",
            "kep_t0",
            "vels_km_s",
            "ground_speed_from_state_km_s",
            "Vg_detection_two_body_km_s",
            "Vg_orbit_epoch_km_s",
            "Vg_above_atmos_orbit_epoch_km_s",
            "legacy_slon_deg",
            "legacy_sun_lon_deg",
            "sun_lon_orbit_epoch_deg",
            "sun_lon_detection_deg",
            "lambda_minus_sun_orbit_epoch_deg",
            "lambda_minus_sun_detection_deg",
            "beta_orbit_deg",
            "lambda_minus_sun_from_detection_state_deg",
            "beta_from_detection_state_deg",
            "reference_geminid",
            "legacy_azimuth_convention_with_AU_conversion_deg",
            "legacy_literal_helper_without_AU_conversion_deg",
        ];
        for (j, key) in cols.iter().enumerate() {
            io::data(
                &out,
                key,
                &rows.iter().map(|r| r[j]).collect::<Vec<_>>(),
                &[rows.len()],
            )?;
        }
        io::text_data(&out, "event_name", &selected_names)?;
        io::text_data(&out, "excluded_events", &issues)?;
        io::text_attr(&out, "source_catalogue", &a.catalogue.to_string_lossy())?;
        io::text_attr(&out,"convention","J2000 mean ecliptic; orbital geocentric velocity subtracts heliocentric Earth velocity at kep_t0. Changing the solar reference leaves that radiant fixed. AU and true-anomaly catalogue units are converted explicitly.")?;
        io::text_attr(&out,"Vg_detection_two_body_definition","Earth-rotation and gravity corrected detected state; no extrapolation for atmospheric deceleration")?;
        io::text_attr(&out,"Vg_orbit_epoch_definition","relative Earth speed at finite 0.01 AU boundary, not exactly infinite-distance asymptotic speed")?;
        let g: Vec<_> = rows.iter().filter(|r| r[16] > 0.).collect();
        let delta = |a: usize, b: usize| g.iter().map(|r| r[a] - r[b]).collect::<Vec<_>>();
        let mut inventory = Vec::new();
        let epoch_index = if let Some(path) = &a.epoch_index {
            ensure!(
                a.inventory_root.is_some() && !path.exists(),
                "epoch index needs inventory root and a new output path"
            );
            Some(hdf5::File::create(path.with_extension("partial.h5"))?)
        } else {
            None
        };
        if let Some(root) = a.inventory_root {
            for year in 2016..=2023 {
                for month in 1..=12 {
                    let p = root.join(format!("{year}/{month:02}/kep_collect.h5"));
                    if !p.is_file() {
                        continue;
                    }
                    let h = hdf5::File::open(&p)?;
                    let count = h.dataset("t0")?.size();
                    let key = if h.link_exists("kep_t0") {
                        Some("kep_t0")
                    } else if h.link_exists("kepler_t0") {
                        Some("kepler_t0")
                    } else {
                        None
                    };
                    let valid = if let Some(key) = key {
                        h.dataset(key)?
                            .read_raw::<f64>()?
                            .iter()
                            .filter(|v| v.is_finite())
                            .count()
                    } else {
                        0
                    };
                    if let Some(index) = &epoch_index {
                        let g = index.create_group(&format!("{year}{month:02}"))?;
                        io::text_attr(&g, "source_catalogue", &p.to_string_lossy())?;
                        let t = h.dataset("t0")?.read_raw::<f64>()?;
                        let kt = if let Some(key) = key {
                            h.dataset(key)?.read_raw::<f64>()?
                        } else {
                            vec![f64::NAN; count]
                        };
                        ensure!(kt.len() == count, "epoch shape mismatch");
                        let names = io::strings(&h.dataset("fn")?)?;
                        let names: Vec<hdf5::types::FixedAscii<96>> = names
                            .iter()
                            .map(|name| {
                                let base = std::path::Path::new(name)
                                    .file_name()
                                    .unwrap()
                                    .to_string_lossy();
                                hdf5::types::FixedAscii::from_ascii(base.as_bytes())
                            })
                            .collect::<std::result::Result<_, _>>()?;
                        g.new_dataset_builder()
                            .with_data(&t)
                            .deflate(6)
                            .create("t_detection_unix")?;
                        g.new_dataset_builder()
                            .with_data(&kt)
                            .deflate(6)
                            .create("kep_t0")?;
                        g.new_dataset_builder()
                            .with_data(&names)
                            .deflate(6)
                            .create("event_name")?;
                    }
                    inventory.push(json!({"month":format!("{year}{month:02}"),"rows":count,"orbit_epoch_key":key,"finite_orbit_epochs":valid}));
                }
            }
        }
        if let Some(index) = epoch_index {
            io::text_attr(&index,"convention","Original catalogue row order within each YYYYMM group; kep_t0 is Unix UTC at the stored finite-distance orbit epoch; no orbit recomputation")?;
            drop(index);
            let path = a.epoch_index.as_ref().unwrap();
            std::fs::rename(path.with_extension("partial.h5"), path)?;
        }
        let summary = json!({"selected_rows":rows.len(),"excluded_rows":issues.len(),"reference_geminids":g.len(),
            "ground_minus_orbit_Vg_km_s_q16_q50_q84":[quantile(&delta(3,5),0.16),quantile(&delta(3,5),0.5),quantile(&delta(3,5),0.84)],
            "vels_minus_state_max_abs_km_s":rows.iter().map(|r|(r[2]-r[3]).abs()).fold(0.,f64::max),
            "orbit_lookback_hours_q16_q50_q84":[quantile(&delta(0,1),0.16)/3600.,quantile(&delta(0,1),0.5)/3600.,quantile(&delta(0,1),0.84)/3600.],
            "sun_advance_deg_q16_q50_q84":[quantile(&delta(10,9),0.16),quantile(&delta(10,9),0.5),quantile(&delta(10,9),0.84)],
            "legacy_slon_minus_standard_orbit_deg_median":quantile(&g.iter().map(|r|wrap(r[7]-r[11])).collect::<Vec<_>>(),0.5),
            "legacy_azimuth_correct_units_abs_error_deg_median":quantile(&g.iter().map(|r|wrap(r[7]-r[17]).abs()).collect::<Vec<_>>(),0.5),
            "legacy_literal_helper_abs_error_deg_median":quantile(&g.iter().map(|r|wrap(r[7]-r[18]).abs()).collect::<Vec<_>>(),0.5),
            "inventory":inventory});
        io::text_attr(&out, "summary_json", &serde_json::to_string(&summary)?)?;
        drop(out);
        std::fs::rename(temporary, &a.output)?;
        std::fs::write(
            a.output.with_extension("json"),
            serde_json::to_string_pretty(&summary)?,
        )?;
        println!("{}", serde_json::to_string_pretty(&summary)?);
        Ok(())
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn circular_orbit_units_and_orientation() {
            let v = velocity(&[1., 0., 0., 0., 0., 0.]).unwrap();
            assert!((v.y - 29784.6918).abs() < 0.001);
            assert!(v.x.abs() < 1e-10 && v.z.abs() < 1e-10);
            let v = velocity(&[1., 0., 90., 0., 0., 0.]).unwrap();
            assert!(v.y.abs() < 1e-10 && (v.z - 29784.6918).abs() < 0.001);
        }
        #[test]
        fn changing_sun_reference_keeps_radiant_fixed() {
            let lambda = 113.;
            let old_sun = 262.;
            let new_sun = 262.5;
            assert!((wrap(lambda - new_sun) - wrap(lambda - old_sun) + 0.5).abs() < 1e-12);
        }
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    audit::run()
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    panic!("enable pipeline")
}
