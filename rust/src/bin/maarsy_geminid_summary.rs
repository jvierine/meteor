//! Paired radiant histories and direct hourly medians, native HDF5.
#[cfg(feature = "pipeline")]
#[path = "support/geminid_window.rs"]
mod geminid_window;
#[cfg(feature = "pipeline")]
mod pipeline {
    use super::geminid_window::MovingShower;
    use anyhow::{ensure, Result};
    use clap::Parser;
    use maarsy_native::study::{io, radiant::geminid_with_limits};
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use serde_json::json;
    use std::path::PathBuf;
    const CASES: [&str; 3] = ["original_enu", "original_gcrs", "calibrated_gcrs"];
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        /// Restrict reads to event names in an existing broader paired sample.
        #[arg(long)]
        event_list: Option<PathBuf>,
        /// GMN moving SCE radiant reference; membership uses the original state.
        #[arg(long)]
        moving_reference: Option<PathBuf>,
        /// Fix membership on this original-phase state across both phase fits.
        #[arg(long,default_value="reference_radiant",value_parser=["reference_radiant","original_gcrs/radiant"])]
        selection_state: String,
        /// Exclude calibration dates without changing shower membership or pulse masks.
        #[arg(long)]
        minimum_epoch_utc: Option<f64>,
        #[arg(long)]
        exclude_utc_date: Vec<String>,
        #[arg(long, default_value_t = 5.)]
        radiant_radius_deg: f64,
        #[arg(long, default_value_t = 30000.)]
        geocentric_speed_min: f64,
        #[arg(long, default_value_t = 40000.)]
        geocentric_speed_max: f64,
    }
    fn quantile(v: &[f64], q: f64) -> f64 {
        let mut sorted = v.to_vec();
        sorted.sort_by(f64::total_cmp);
        let p = q * (sorted.len() - 1) as f64;
        let i = p.floor() as usize;
        sorted[i] + (sorted[p.ceil() as usize] - sorted[i]) * (p - i as f64)
    }
    pub fn run() -> Result<()> {
        let args = Args::parse();
        std::fs::create_dir_all(&args.output)?;
        let moving = args
            .moving_reference
            .as_ref()
            .map(|p| MovingShower::load(p))
            .transpose()?;
        let excluded_days: Vec<f64> = args
            .exclude_utc_date
            .iter()
            .map(|d| {
                chrono::NaiveDate::parse_from_str(d, "%Y%m%d")
                    .map(|d| d.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp() as f64)
            })
            .collect::<std::result::Result<_, _>>()?;
        let mut paths: Vec<_> = std::fs::read_dir(&args.input)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .ends_with("_event.ud3.h5")
            })
            .collect();
        paths.sort();
        if let Some(list) = &args.event_list {
            let h = hdf5::File::open(list)?;
            let allowed: std::collections::HashSet<_> = io::strings(&h.dataset("event_name")?)?
                .into_iter()
                .collect();
            paths.retain(|p| allowed.contains(p.file_name().unwrap().to_string_lossy().as_ref()));
        }
        let mut names = Vec::new();
        let mut excluded = Vec::new();
        let mut epochs = Vec::new();
        let mut all = vec![Vec::<[f64; 6]>::new(); 3];
        let mut members = 0;
        for path in paths {
            let h = hdf5::File::open(&path)?;
            let epoch = h.dataset("epoch_utc_unix")?.read_scalar::<f64>()?;
            if args.minimum_epoch_utc.is_some_and(|t| epoch < t) {
                continue;
            }
            if excluded_days
                .iter()
                .any(|t| epoch >= *t && epoch < *t + 86400.)
            {
                continue;
            }
            if !h.dataset("geminid_member")?.read_scalar::<bool>()? {
                continue;
            }
            let reference_dataset = match h.dataset(&args.selection_state) {
                Ok(d) => d,
                Err(_) => {
                    excluded.push(path.file_name().unwrap().to_string_lossy().into_owned());
                    continue;
                }
            };
            let reference: [f64; 6] = reference_dataset
                .read_raw::<f64>()?
                .try_into()
                .map_err(|_| anyhow::anyhow!("reference radiant dimensions"))?;
            let member = if let Some(table) = &moving {
                table.member(
                    &reference,
                    args.radiant_radius_deg,
                    args.geocentric_speed_min,
                    args.geocentric_speed_max,
                )?
            } else {
                geminid_with_limits(
                    &reference,
                    args.radiant_radius_deg,
                    args.geocentric_speed_min,
                    args.geocentric_speed_max,
                )
            };
            if !member {
                continue;
            }
            members += 1;
            let row = (|| -> Result<Vec<[f64; 6]>> {
                let mut row = Vec::new();
                for case in CASES {
                    let group = h.group(case)?;
                    ensure!(
                        group.dataset("converged")?.read_scalar::<bool>()?,
                        "{case} did not converge"
                    );
                    let r: [f64; 6] = group
                        .dataset("radiant")?
                        .read_raw::<f64>()?
                        .try_into()
                        .map_err(|_| anyhow::anyhow!("radiant dimensions"))?;
                    ensure!(r.iter().all(|v| v.is_finite()), "nonfinite radiant");
                    row.push(r);
                }
                Ok(row)
            })();
            match row {
                Ok(row) => {
                    names.push(path.file_name().unwrap().to_string_lossy().into_owned());
                    epochs.push(h.dataset("epoch_utc_unix")?.read_scalar::<f64>()?);
                    for i in 0..3 {
                        all[i].push(row[i]);
                    }
                }
                Err(e) => excluded.push(format!(
                    "{}: {e:#}",
                    path.file_name().unwrap().to_string_lossy()
                )),
            }
        }
        println!(
            "Reference-selected Geminids: {members}; paired converged: {}; excluded: {}",
            epochs.len(),
            excluded.len()
        );
        ensure!(
            epochs.len() >= 20,
            "only {} paired converged Geminids from {members} selected members",
            epochs.len()
        );
        let n = epochs.len();
        let output = hdf5::File::create(args.output.join("radiant_history.h5"))?;
        if let Some(epoch) = args.minimum_epoch_utc {
            io::scalar(&output, "minimum_epoch_utc", &epoch)?;
        }
        io::data(
            &output,
            "excluded_utc_midnight_epochs",
            &excluded_days,
            &[excluded_days.len()],
        )?;
        io::text_data(&output, "event_name", &names)?;
        io::text_data(&output, "excluded_events", &excluded)?;
        io::scalar(&output, "reference_selected_geminids", &(members as u64))?;
        io::text_attr(&output, "membership_state", &args.selection_state)?;
        io::text_attr(
            &output,
            "radiant_selection_reference",
            if moving.is_some() {
                "Original reference state within a spherical cone about the interpolated GMN shower radiant at detection solar longitude; fixed across refits"
            } else {
                "Original reference state within fixed equatorial Geminid cone; fixed across refits"
            },
        )?;
        io::scalar(
            &output,
            "radiant_selection_radius_deg",
            &args.radiant_radius_deg,
        )?;
        io::data(
            &output,
            "geocentric_speed_selection_mps",
            &[args.geocentric_speed_min, args.geocentric_speed_max],
            &[2],
        )?;
        io::data(&output, "epoch_utc_unix", &epochs, &[n])?;
        let hour: Vec<_> = epochs
            .iter()
            .map(|t| (t / 3600. + 16.04139069818655 / 15.).rem_euclid(24.))
            .collect();
        io::data(&output, "local_mean_solar_hour", &hour, &[n])?;
        let frame_offsets: Vec<_> = all[0]
            .iter()
            .zip(&all[1])
            .map(|(a, b)| {
                let (ra, dec) = (a[0].to_radians(), a[1].to_radians());
                let (rb, db) = (b[0].to_radians(), b[1].to_radians());
                (dec.sin() * db.sin() + dec.cos() * db.cos() * (ra - rb).cos())
                    .clamp(-1., 1.)
                    .acos()
                    .to_degrees()
                    * 60.
            })
            .collect();
        io::data(
            &output,
            "ENU_to_GCRS_radiant_separation_arcmin",
            &frame_offsets,
            &[n],
        )?;
        println!(
            "ENU-to-GCRS radiant change: median {:.4}, maximum {:.4} arcmin",
            quantile(&frame_offsets, 0.5),
            quantile(&frame_offsets, 1.)
        );
        io::text_attr(&output,"uncertainty","hourly 95 percent event-resampling intervals; excludes systematic antenna calibration and trajectory model uncertainty")?;
        io::text_attr(&output,"comparison","same reference-selected meteors converged in all three cases; same original pulse masks; geocentric incoming asymptotes, solar longitude at detection")?;
        let longitude_center = quantile(&all[0].iter().map(|r| r[3]).collect::<Vec<_>>(), 0.5);
        io::text_attr(&output,"longitude_representation","canonical angles in radiant dataset; plotted angles unwrapped around the reference-case median")?;
        let mut series = Vec::new();
        for (i, case) in CASES.iter().enumerate() {
            let group = output.create_group(case)?;
            io::data(
                &group,
                "radiant",
                &all[i].iter().flatten().copied().collect::<Vec<_>>(),
                &[n, 6],
            )?;
            let mut axes = Vec::new();
            for axis in [3, 4] {
                let y: Vec<_> = all[i]
                    .iter()
                    .map(|r| {
                        if axis == 3 {
                            longitude_center + (r[axis] - longitude_center + 180.).rem_euclid(360.)
                                - 180.
                        } else {
                            r[axis]
                        }
                    })
                    .collect();
                let center = quantile(&y, 0.5);
                let residual: Vec<_> = y.iter().map(|v| v - center).collect();
                let ag = group.create_group(if axis == 3 { "longitude" } else { "latitude" })?;
                io::scalar(&ag, "center_angle_deg", &center)?;
                io::data(&ag, "median_centered_angle_deg", &residual, &[n])?;
                let mut rng = StdRng::seed_from_u64(20261118 + axis as u64);
                let mut bins = Vec::new();
                for h in 0..24 {
                    let values: Vec<_> = (0..n)
                        .filter(|r| hour[*r] >= h as f64 && hour[*r] < (h + 1) as f64)
                        .map(|r| residual[r])
                        .collect();
                    if values.len() < 5 {
                        continue;
                    }
                    let draws: Vec<_> = (0..200)
                        .map(|_| {
                            quantile(
                                &(0..values.len())
                                    .map(|_| values[rng.gen_range(0..values.len())])
                                    .collect::<Vec<_>>(),
                                0.5,
                            )
                        })
                        .collect();
                    bins.push([
                        h as f64 + 0.5,
                        quantile(&values, 0.5),
                        quantile(&draws, 0.025),
                        quantile(&draws, 0.975),
                        values.len() as f64,
                    ]);
                }
                io::data(
                    &ag,
                    "hourly_median_lower_upper_count",
                    &bins.iter().flatten().copied().collect::<Vec<_>>(),
                    &[bins.len(), 5],
                )?;
                axes.push(json!({"raw":y,"hourly":bins,"center_angle_deg":center}));
            }
            println!("{case}: {n} paired meteors; direct hourly medians");
            series.push(json!({"case":case,"axes":axes}));
        }
        output.flush()?;
        let day: Vec<_> = epochs
            .iter()
            .map(|t| (t - 1669852800.) / 86400. + 1.)
            .collect();
        std::fs::write(
            args.output.join("plot_spec.json"),
            serde_json::to_vec(
                &json!({"kind":"geminid_gcrs","events":n,"reference_selected":members,"excluded":excluded.len(),"minimum_epoch_utc":args.minimum_epoch_utc,"moving_reference":moving.is_some(),"selection_state":args.selection_state,"radiant_radius_deg":args.radiant_radius_deg,"geocentric_speed_bounds_mps":[args.geocentric_speed_min,args.geocentric_speed_max],"december_utc_day":day,"series":series}),
            )?,
        )?;
        Ok(())
    }
    fn moving_member(r: &[f64; 6], table: &[f64], radius: f64, lo: f64, hi: f64) -> Result<bool> {
        let n = table.len() / 5;
        ensure!(
            n >= 2 && table.len() == 5 * n,
            "invalid moving shower table"
        );
        ensure!(
            r[5] >= table[0] - 1. && r[5] <= table[5 * (n - 1)] + 1.,
            "outside shower table dates"
        );
        let j = (0..n)
            .take_while(|i| table[5 * i] <= r[5])
            .last()
            .unwrap_or(0)
            .min(n - 2);
        let w = ((r[5] - table[5 * j]) / (table[5 * (j + 1)] - table[5 * j])).clamp(0., 1.);
        let lon = table[5 * j + 1] + w * (table[5 * (j + 1) + 1] - table[5 * j + 1]);
        let lat = table[5 * j + 2] + w * (table[5 * (j + 1) + 2] - table[5 * j + 2]);
        let cos_sep = r[4].to_radians().sin() * lat.to_radians().sin()
            + r[4].to_radians().cos() * lat.to_radians().cos() * (r[3] - lon).to_radians().cos();
        Ok(r[2] >= lo && r[2] <= hi && cos_sep >= radius.to_radians().cos())
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn moving_cone_wraps_longitude_and_uses_epoch() {
            let t = [250., 359., 10., 34., 1.5, 252., 361., 10., 34., 1.5];
            assert!(
                moving_member(&[0., 0., 34000., 0., 10., 251.], &t, 0.1, 30000., 40000.).unwrap()
            );
            assert!(
                !moving_member(&[0., 0., 34000., 0., 10., 250.], &t, 0.1, 30000., 40000.).unwrap()
            );
        }
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    pipeline::run()
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    eprintln!("Build with --features pipeline");
    std::process::exit(2);
}
