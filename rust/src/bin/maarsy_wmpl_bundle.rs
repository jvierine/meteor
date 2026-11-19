//! Lossless radar observations and paired fitted states for secondary WMPL checks.
#[cfg(feature = "pipeline")]
mod export {
    use anyhow::{ensure, Result};
    use clap::Parser;
    use maarsy_native::study::{alias, io, radiant::Frames};
    use nalgebra::{Matrix3, Vector3};
    use serde_json::json;
    use std::path::PathBuf;
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        fits: PathBuf,
        #[arg(long)]
        calibration: PathBuf,
        #[arg(long)]
        eop: PathBuf,
        #[arg(long)]
        output: PathBuf,
        /// Export exactly the selected paired sample, without another shower cut.
        #[arg(long)]
        event_list: Option<PathBuf>,
    }
    fn station() -> (Vector3<f64>, Matrix3<f64>) {
        let lat = 69.29836217360676_f64.to_radians();
        let lon = 16.04139069818655_f64.to_radians();
        let n = 6378137. / (1. - 6.6943799901413165e-3 * lat.sin().powi(2)).sqrt();
        (
            Vector3::new(
                (n + 1.) * lat.cos() * lon.cos(),
                (n + 1.) * lat.cos() * lon.sin(),
                (n * (1. - 6.6943799901413165e-3) + 1.) * lat.sin(),
            ),
            Matrix3::from_row_slice(&[
                -lon.sin(),
                -lat.sin() * lon.cos(),
                lat.cos() * lon.cos(),
                lon.cos(),
                -lat.sin() * lon.sin(),
                lat.cos() * lon.sin(),
                0.,
                lat.cos(),
                lat.sin(),
            ]),
        )
    }
    fn angles(l: f64, m: f64) -> [f64; 2] {
        [
            (-l).atan2(-m).rem_euclid(std::f64::consts::TAU),
            (1. - l * l - m * m).sqrt().asin(),
        ]
    }
    pub fn run() -> Result<()> {
        let a = Args::parse();
        ensure!(!a.output.exists(), "choose a new bundle output");
        std::fs::create_dir_all(a.output.parent().unwrap())?;
        let frames = Frames::load(&a.eop)?;
        let cal = hdf5::File::open(&a.calibration)?;
        ensure!(
            cal.dataset("calibration_accepted")?.read_scalar::<bool>()?,
            "calibration not accepted"
        );
        let phase: [f64; 16] = cal
            .dataset("phase_correction_rad")?
            .read_raw::<f64>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("phase shape"))?;
        let tmp = a.output.with_extension("partial.h5");
        let out = hdf5::File::create(&tmp)?;
        io::text_attr(&out, "schema", "maarsy-radar-wmpl-comparison-v1")?;
        io::text_attr(&out,"wmpl_contract","WMPL meastype=2: azimuth east of north and elevation, radians; relative times in seconds from reference JD UTC. One physical observing station. Stock WMPL trajectory solver requires >=2 stations and cannot use these radar ranges/Dopplers directly. No independent WMPL trajectory fit is implied.")?;
        io::text_attr(&out,"uncertainty","Raw baseline uncertainty/background retained, NaN if absent in source; no fabricated independent angular errors. Fit covariance excludes antenna calibration uncertainty.")?;
        io::text_attr(&out,"timing","epoch is original voltage t0; all pulse indices and relative times retained, including original fitting mask. Range/LOS retains the reference one-way light-time convention; no extra shift applied.")?;
        io::text_attr(&out,"phase_convention","arg(z_a conj(z_b)); corrected phase = raw + updated_phase_b - updated_phase_a. Doppler phase = 4*pi*(range(t+IPP)-range(t))/wavelength, positive receding, modulo 2*pi.")?;
        io::data(
            &out,
            "station_geodetic_lat_lon_height_deg_m",
            &[69.29836217360676, 16.04139069818655, 1.],
            &[3],
        )?;
        io::data(&out, "reference_phase_deg", &io::PHASE_DEG, &[16])?;
        io::data(&out, "phase_correction_rad", &phase, &[16])?;
        let (origin, rotation) = station();
        io::data(&out, "station_ecef_m", origin.as_slice(), &[3])?;
        let mut paths: Vec<_> = std::fs::read_dir(&a.fits)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.to_string_lossy().ends_with("_event.ud3.h5"))
            .collect();
        paths.sort();
        if let Some(path) = &a.event_list {
            let h = hdf5::File::open(path)?;
            let selected: std::collections::HashSet<_> = io::strings(&h.dataset("event_name")?)?
                .into_iter()
                .collect();
            paths.retain(|p| selected.contains(p.file_name().unwrap().to_string_lossy().as_ref()));
            ensure!(
                paths.len() == selected.len(),
                "selected bundle events missing from fits"
            );
        }
        let mut transport = Vec::new();
        let mut count = 0;
        let mut pulses = 0;
        for path in paths {
            let fit = hdf5::File::open(&path)?;
            if !fit.dataset("geminid_member")?.read_scalar::<bool>()? {
                continue;
            }
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let day = &name[..8];
            let job = io::Job {
                mode: "wmpl-bundle".into(),
                day: day.into(),
                folder: a.root.join(&day[..4]).join(&day[4..6]),
                names: vec![name.clone()],
            };
            let (events, errors) = io::read_events(&job);
            ensure!(
                events.len() == 1 && errors.is_empty(),
                "source unreadable: {errors:?}"
            );
            let e = &events[0];
            let np = e.time.len();
            let nb = e.pairs.len();
            let g = out.create_group(&name)?;
            io::scalar(&g, "epoch_utc_unix", &e.epoch)?;
            io::scalar(&g, "reference_jd_utc", &(2440587.5 + e.epoch / 86400.))?;
            io::text_attr(&g, "source_event", &e.path.to_string_lossy())?;
            for (key, values) in [
                ("relative_time_s", &e.time),
                ("range_m", &e.range),
                ("snr_linear", &e.snr),
                ("doppler_phase_rad", &e.doppler),
            ] {
                io::data(&g, key, values, &[np])?;
            }
            io::data(&g, "pulse_index", &e.pulse, &[np])?;
            io::data(
                &g,
                "source_row_index",
                &e.row.iter().map(|v| *v as u64).collect::<Vec<_>>(),
                &[np],
            )?;
            io::data(&g, "original_fit_mask", &e.fit_keep, &[np])?;
            io::data(&g, "raw_cross_correlation", &e.raw, &[np, nb])?;
            io::data(
                &g,
                "raw_cross_correlation_background",
                &e.background,
                &[np, nb],
            )?;
            io::data(&g, "raw_cross_correlation_std", &e.std, &[np, nb])?;
            io::data(
                &g,
                "receiver_pairs",
                &e.pairs
                    .iter()
                    .flatten()
                    .map(|v| *v as u64)
                    .collect::<Vec<_>>(),
                &[nb, 2],
            )?;
            io::data(
                &g,
                "receiver_xy_m",
                &e.xy.iter().flatten().copied().collect::<Vec<_>>(),
                &[e.xy.len(), 2],
            )?;
            io::scalar(&g, "range_gate_m", &e.range_gate)?;
            io::scalar(&g, "minimum_range_m", &e.minimum_range)?;
            io::scalar(&g, "ipp_s", &0.001_f64)?;
            io::scalar(&g, "radar_frequency_hz", &53.5e6_f64)?;
            for (label, p) in [("original", [0.; 16]), ("calibrated", phase)] {
                let (directions, _) = alias::image_with_extent(&events, &p, 10.)?;
                let ag = g.create_group(label)?;
                let mut los = Vec::new();
                let mut azel = Vec::new();
                for d in directions.chunks_exact(3) {
                    los.extend([-d[0], -d[1], (1. - d[0] * d[0] - d[1] * d[1]).sqrt()]);
                    azel.extend(angles(d[0], d[1]));
                }
                io::data(&ag, "unit_los_enu", &los, &[np, 3])?;
                io::data(&ag, "azimuth_east_of_north_elevation_rad", &azel, &[np, 2])?;
                io::data(&ag, "internal_l_m_coherence", &directions, &[np, 3])?;
            }
            for case in ["original_enu", "original_gcrs", "calibrated_gcrs"] {
                let source = fit.group(case)?;
                let dest = g.create_group(case)?;
                for key in [
                    "xhat",
                    "cov",
                    "resid_std",
                    "radiant",
                    "initial_gcrs_state_m_mps",
                ] {
                    if source.link_exists(key) {
                        let d = source.dataset(key)?;
                        io::data(&dest, key, &d.read_raw::<f64>()?, &d.shape())?;
                    }
                }
                io::scalar(
                    &dest,
                    "covariance_valid",
                    &source.dataset("covariance_valid")?.read_scalar::<bool>()?,
                )?;
                let x = source.dataset("xhat")?.read_raw::<f64>()?;
                let r = origin + rotation * Vector3::from_column_slice(&x[..3]);
                let v = rotation * Vector3::from_column_slice(&x[3..6]);
                transport.push(json!({"event":name,"case":case,"epoch_utc_unix":e.epoch,"jd_utc":2440587.5+e.epoch/86400.,"position_ecef_m":r.as_slice(),"velocity_ecef_mps":v.as_slice(),"rust_radiant":frames.radiant(&x,e.epoch)?,"first_observed_relative_time_s":e.time[0]}));
            }
            count += 1;
            pulses += np;
        }
        io::scalar(&out, "event_count", &(count as u64))?;
        io::scalar(&out, "pulse_count", &(pulses as u64))?;
        drop(out);
        std::fs::rename(tmp, &a.output)?;
        std::fs::write(
            a.output.with_extension("wmpl_input.json"),
            serde_json::to_vec(
                &json!({"schema":"maarsy-wmpl-orbit-reference-v1","rows":transport}),
            )?,
        )?;
        println!("{count} events, {pulses} observed pulses retained");
        Ok(())
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn enu_to_wmpl_convention() {
            let a = angles(-0.1, 0.);
            assert!((a[0] - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
            assert!((a[1] - 0.1_f64.acos()).abs() < 1e-12);
            let (o, r) = station();
            assert!((r.transpose() * r - Matrix3::identity()).norm() < 1e-14);
            assert!(o.norm() > 6.35e6 && o.norm() < 6.38e6);
        }
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    export::run()
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    panic!("enable pipeline")
}
