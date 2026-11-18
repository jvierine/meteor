//! Paired constant-speed counterfactual; original fitted directions/positions fixed.
#[cfg(feature = "pipeline")]
mod analysis {
    use anyhow::{ensure, Result};
    use clap::Parser;
    use maarsy_native::study::{io, radiant::Frames};
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use serde_json::json;
    use std::path::PathBuf;
    const CASES: [&str; 2] = ["original_gcrs", "calibrated_gcrs"];
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        fits: PathBuf,
        #[arg(long)]
        summary: PathBuf,
        #[arg(long)]
        eop: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
    }
    fn quantile(v: &[f64], q: f64) -> f64 {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        let p = q * (v.len() - 1) as f64;
        v[p.floor() as usize] + (v[p.ceil() as usize] - v[p.floor() as usize]) * p.fract()
    }
    fn constant_speed(x: &[f64; 7], speed: f64) -> [f64; 7] {
        let mut y = *x;
        let old = x[3..6].iter().map(|v| v * v).sum::<f64>().sqrt();
        for v in &mut y[3..6] {
            *v *= speed / old;
        }
        y
    }
    pub fn run() -> Result<()> {
        let args = Args::parse();
        ensure!(args.bootstrap >= 20, "at least 20 bootstrap draws");
        std::fs::create_dir_all(&args.output)?;
        let product = args.output.join("speed_hypothesis.h5");
        ensure!(!product.exists(), "choose a new output directory");
        let source = hdf5::File::open(&args.summary)?;
        let names = io::strings(&source.dataset("event_name")?)?;
        let epochs = source.dataset("epoch_utc_unix")?.read_raw::<f64>()?;
        let n = names.len();
        ensure!(n >= 20 && epochs.len() == n, "paired sample dimensions");
        let mut states = vec![Vec::<[f64; 7]>::new(); 2];
        let mut speeds = Vec::new();
        for name in &names {
            let h = hdf5::File::open(args.fits.join(name))?;
            for (i, case) in CASES.iter().enumerate() {
                let x: [f64; 7] = h
                    .group(case)?
                    .dataset("xhat")?
                    .read_raw::<f64>()?
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("state shape"))?;
                ensure!(x.iter().all(|v| v.is_finite()), "nonfinite state");
                let v = x[3..6].iter().map(|v| v * v).sum::<f64>().sqrt();
                ensure!(v > 12000., "invalid speed");
                speeds.push(v);
                states[i].push(x);
            }
        }
        let max_speed = quantile(&speeds, 1.);
        let p95_speed = quantile(&speeds, 0.95);
        let frames = Frames::load(&args.eop)?;
        let hour: Vec<_> = epochs
            .iter()
            .map(|t| (t / 3600. + 16.04139069818655 / 15.).rem_euclid(24.))
            .collect();
        // Use the upper bulk speed, not a single extreme fit. The reference
        // is defined from original-phase fits only and applied to both cases.
        let hourly_speeds: Vec<[f64; 3]> = (0..24)
            .filter_map(|h| {
                let v: Vec<_> = (0..n)
                    .filter(|i| hour[*i] >= h as f64 && hour[*i] < (h + 1) as f64)
                    .map(|i| states[0][i][3..6].iter().map(|x| x * x).sum::<f64>().sqrt())
                    .collect();
                (v.len() >= 10).then(|| [h as f64 + 0.5, quantile(&v, 0.5), v.len() as f64])
            })
            .collect();
        ensure!(!hourly_speeds.is_empty(), "no hour has ten events");
        let upper_hourly_speed = hourly_speeds
            .iter()
            .map(|b| b[1])
            .fold(f64::NEG_INFINITY, f64::max);
        println!(
            "Upper hourly-median speed {:.4} km/s (at least ten events/hour)",
            upper_hourly_speed / 1000.
        );
        let out = hdf5::File::create(args.output.join("speed_hypothesis.partial.h5"))?;
        io::text_data(&out, "event_name", &names)?;
        io::data(&out, "epoch_utc_unix", &epochs, &[n])?;
        io::data(&out, "local_mean_solar_hour", &hour, &[n])?;
        io::scalar(&out, "maximum_ground_speed_mps", &max_speed)?;
        io::scalar(&out, "p95_ground_speed_mps", &p95_speed)?;
        io::scalar(
            &out,
            "upper_hourly_median_ground_speed_mps",
            &upper_hourly_speed,
        )?;
        io::data(
            &out,
            "original_hourly_speed_mps_count",
            &hourly_speeds.iter().flatten().copied().collect::<Vec<_>>(),
            &[hourly_speeds.len(), 3],
        )?;
        io::text_attr(&out,"experiment","Same paired events and epochs; positions and ground-relative velocity directions fixed. Replace ground-relative speed with a common constant before Earth-rotation and two-body zenithal-attraction correction. No refitting or re-selection.")?;
        io::text_attr(&out,"uncertainty","200 paired event-resampling draws by default, identical indices across variants/cases; conditional on the fixed speeds; excludes calibration/model systematics")?;
        let mut variants = Vec::new();
        for (variant, fixed) in [
            ("measured_speed", None),
            ("constant_upper_hourly", Some(upper_hourly_speed)),
            ("constant_p95", Some(p95_speed)),
        ] {
            let vg = out.create_group(variant)?;
            let mut series = Vec::new();
            for (case_index, case) in CASES.iter().enumerate() {
                let cg = vg.create_group(case)?;
                let mut radiants = Vec::new();
                for i in 0..n {
                    let x = if let Some(speed) = fixed {
                        constant_speed(&states[case_index][i], speed)
                    } else {
                        states[case_index][i]
                    };
                    radiants.push(frames.radiant(&x, epochs[i])?);
                }
                io::data(
                    &cg,
                    "radiant",
                    &radiants.iter().flatten().copied().collect::<Vec<_>>(),
                    &[n, 6],
                )?;
                let mut axes = Vec::new();
                for (axis_index, axis) in [3, 4].iter().enumerate() {
                    let median =
                        quantile(&radiants.iter().map(|r| r[*axis]).collect::<Vec<_>>(), 0.5);
                    let y: Vec<f64> = radiants
                        .iter()
                        .map(|r| {
                            if *axis == 3 {
                                median + (r[*axis] - median + 180.).rem_euclid(360.) - 180.
                            } else {
                                r[*axis]
                            }
                        })
                        .collect();
                    // Only a constant median is removed for plotting. No trend or
                    // periodic model is fitted; paired event geometry stays fixed.
                    let centered: Vec<_> = y.iter().map(|v| v - median).collect();
                    let mut bins = Vec::new();
                    for h in 0..24 {
                        let v: Vec<_> = (0..n)
                            .filter(|i| hour[*i] >= h as f64 && hour[*i] < (h + 1) as f64)
                            .map(|i| centered[i])
                            .collect();
                        if v.len() >= 5 {
                            let mut rng =
                                StdRng::seed_from_u64(20261118 + h + axis_index as u64 * 24);
                            let draws: Vec<_> = (0..args.bootstrap)
                                .map(|_| {
                                    let sample: Vec<_> = (0..v.len())
                                        .map(|_| v[rng.gen_range(0..v.len())])
                                        .collect();
                                    quantile(&sample, 0.5)
                                })
                                .collect();
                            bins.push([
                                h as f64 + 0.5,
                                quantile(&v, 0.5),
                                quantile(&draws, 0.025),
                                quantile(&draws, 0.975),
                                v.len() as f64,
                            ]);
                        }
                    }
                    let ag = cg.create_group(if axis_index == 0 {
                        "longitude"
                    } else {
                        "latitude"
                    })?;
                    io::data(&ag, "median_centered_angle_deg", &centered, &[n])?;
                    io::scalar(&ag, "center_angle_deg", &median)?;
                    let span = bins.iter().map(|b| b[1]).fold(f64::NEG_INFINITY, f64::max)
                        - bins.iter().map(|b| b[1]).fold(f64::INFINITY, f64::min);
                    io::scalar(&ag, "hourly_median_span_deg", &span)?;
                    io::data(
                        &ag,
                        "hourly_median_ci95_count",
                        &bins.iter().flatten().copied().collect::<Vec<_>>(),
                        &[bins.len(), 5],
                    )?;
                    axes.push(json!({"hourly_median_span_deg":span,"center_angle_deg":median,"hourly":bins}));
                }
                println!(
                    "{variant} {case}: hourly-median spans longitude {:.4}, latitude {:.4} degrees",
                    axes[0]["hourly_median_span_deg"].as_f64().unwrap(),
                    axes[1]["hourly_median_span_deg"].as_f64().unwrap()
                );
                series.push(json!({"case":case,"axes":axes}));
            }
            variants
                .push(json!({"variant":variant,"fixed_ground_speed_mps":fixed,"series":series}));
        }
        let spec = json!({"kind":"speed_hypothesis","events":n,"maximum_ground_speed_mps":max_speed,"upper_hourly_median_ground_speed_mps":upper_hourly_speed,"original_hourly_speed_mps_count":hourly_speeds,"p95_ground_speed_mps":p95_speed,"variants":variants});
        io::text_attr(&out, "summary_json", &serde_json::to_string(&spec)?)?;
        drop(out);
        std::fs::rename(args.output.join("speed_hypothesis.partial.h5"), product)?;
        std::fs::write(
            args.output.join("plot_spec.json"),
            serde_json::to_vec_pretty(&spec)?,
        )?;
        println!(
            "Maximum {:.4}, p95 {:.4} km/s",
            max_speed / 1000.,
            p95_speed / 1000.
        );
        Ok(())
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn speed_replacement_preserves_geometry() {
            let x = [100., 200., 95000., 3000., 4000., -12000., 0.1];
            let y = constant_speed(&x, 39000.);
            assert_eq!(x[..3], y[..3]);
            assert_eq!(x[6], y[6]);
            let old = nalgebra::Vector3::from_column_slice(&x[3..6]);
            let new = nalgebra::Vector3::from_column_slice(&y[3..6]);
            assert!((new.norm() - 39000.).abs() < 1e-10);
            assert!(old.normalize().cross(&new.normalize()).norm() < 1e-14);
        }
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    analysis::run()
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    panic!("enable pipeline")
}
