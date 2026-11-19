//! Full accepted month: calibrated radar fits only; no orbital propagator or shower cut.
#[cfg(feature = "pipeline")]
mod app {
    use anyhow::{ensure, Context, Result};
    use clap::Parser;
    use maarsy_native::study::io::monthly_calibration::MonthlyCalibration;
    use maarsy_native::study::{alias, atmosphere::Atmosphere, fitting, io, radiant::Frames};
    use mpi::traits::*;
    use std::{collections::HashSet, path::PathBuf};
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        month: String,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        eop: PathBuf,
        #[arg(long)]
        height_model: PathBuf,
        #[arg(long)]
        msis_library: PathBuf,
        #[arg(long)]
        msis_parameters: PathBuf,
        #[arg(long)]
        weather: PathBuf,
        #[arg(long, default_value_t = 2)]
        max_starts: usize,
        #[arg(long, default_value_t = 0)]
        maximum: usize,
    }
    pub fn run() -> Result<()> {
        let a = Args::parse();
        ensure!(a.month.len() == 6, "YYYYMM required");
        let date = chrono::NaiveDate::parse_from_str(&format!("{}01", a.month), "%Y%m%d")?;
        let epoch = date.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp() as f64;
        let calibration = MonthlyCalibration::load(&a.root, &format!("{}01", a.month), epoch)?;
        let universe = mpi::initialize().context("MPI initialization")?;
        let world = universe.world();
        std::fs::create_dir_all(a.output.join("fits"))?;
        let folder = a.root.join(&a.month[..4]).join(&a.month[4..6]);
        let mut encoded = if world.rank() == 0 {
            let h = hdf5::File::open(folder.join("kep_collect.h5"))?;
            let source_names = io::strings(&h.dataset("fn")?)?;
            let mut seen = HashSet::new();
            let mut names = Vec::new();
            for source in &source_names {
                let name = std::path::Path::new(source)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned();
                if name.starts_with(&a.month) && seen.insert(name.clone()) {
                    names.push(name);
                }
            }
            if a.maximum > 0 {
                names = names
                    .into_iter()
                    .step_by((seen.len() / a.maximum).max(1))
                    .take(a.maximum)
                    .collect();
            }
            let manifest = hdf5::File::create(a.output.join("manifest.h5"))?;
            io::text_data(&manifest, "source_catalogue_fn", &source_names)?;
            io::text_data(&manifest, "event_name", &names)?;
            calibration.write_provenance(&manifest)?;
            io::text_attr(&manifest,"scope","Every catalogue-accepted source in the month; no radiant, speed, SNR or calibration-date cut. Original trajectory masks and all recorded pulse sidecars remain available in immutable source events.")?;
            io::text_attr(
                &manifest,
                "source_commit",
                option_env!("MAARSY_SOURCE_COMMIT").unwrap_or("unrecorded"),
            )?;
            println!(
                "{} original catalogue rows, {} unique accepted sources, {} MPI ranks",
                source_names.len(),
                names.len(),
                world.size()
            );
            serde_json::to_vec(&names)?
        } else {
            vec![]
        };
        let mut len = encoded.len() as u64;
        world.process_at_rank(0).broadcast_into(&mut len);
        encoded.resize(len as usize, 0);
        world
            .process_at_rank(0)
            .broadcast_into(encoded.as_mut_slice());
        let names: Vec<String> = serde_json::from_slice(&encoded)?;
        let frames = Frames::load(&a.eop)?;
        let atmosphere = Atmosphere::load(&a.msis_library, &a.msis_parameters, &a.weather, true)?;
        let coeff = hdf5::File::open(&a.height_model)?
            .dataset("xhat")?
            .read_raw::<f64>()?;
        let mut counts = [0_u64; 4];
        for (index, name) in names
            .iter()
            .enumerate()
            .skip(world.rank() as usize)
            .step_by(world.size() as usize)
        {
            let dest = a.output.join("fits").join(name);
            if dest.exists() {
                continue;
            }
            let temp = dest.with_extension(format!("rank{}.partial.h5", world.rank()));
            let result = (|| -> Result<()> {
                let job = io::Job {
                    mode: "wmpl-month-fit".into(),
                    day: name[..8].into(),
                    folder: folder.clone(),
                    names: vec![name.clone()],
                };
                let (events, errors) = io::read_events(&job);
                ensure!(
                    events.len() == 1 && errors.is_empty(),
                    "source unreadable: {errors:?}"
                );
                let e = &events[0];
                let (angles, anchor) =
                    alias::image_with_extent(&events, &calibration.correction_rad, 10.)?;
                let fit =
                    fitting::fit_gcrs(e, &angles, &coeff, &atmosphere, a.max_starts, &frames)?;
                let h = hdf5::File::create(&temp)?;
                io::scalar(&h, "epoch_utc_unix", &e.epoch)?;
                io::text_attr(&h, "source_event", &e.path.to_string_lossy())?;
                io::scalar(&h, "source_mtime_unix", &e.mtime)?;
                io::text_attr(&h, "calibration_sha256", &calibration.sha256)?;
                io::data(
                    &h,
                    "phase_correction_rad",
                    &calibration.correction_rad,
                    &[16],
                )?;
                io::data(&h, "pulse_time_s", &e.time, &[e.time.len()])?;
                io::data(&h, "pulse_fit_mask", &e.fit_keep, &[e.fit_keep.len()])?;
                io::data(&h, "snr_linear", &e.snr, &[e.snr.len()])?;
                io::data(&h, "range_m", &e.range, &[e.range.len()])?;
                io::data(&h, "doppler_phase_rad", &e.doppler, &[e.doppler.len()])?;
                io::scalar(&h, "range_gate_m", &e.range_gate)?;
                io::scalar(&h, "minimum_range_m", &e.minimum_range)?;
                io::scalar(&h, "imaging_anchor_index", &(anchor[0] as u64))?;
                io::data(&h, "internal_l_m_phase_score", &angles, &[e.time.len(), 3])?;
                io::data(&h, "height_coefficients", &coeff, &[coeff.len()])?;
                let g = h.create_group("calibrated_gcrs")?;
                fitting::write(&g, &fit)?;
                io::text_attr(&h,"orbit_processing","No orbit calculation in this stage. Physical ENU fitted state and empirical resampled states are passed to unmodified WMPL.")?;
                io::text_attr(&h,"legacy_covariance","Reference covariance is retained for comparison only; it is not the calibrated bootstrap uncertainty.")?;
                h.flush()?;
                drop(h);
                std::fs::rename(&temp, &dest)?;
                counts[0] += 1;
                counts[1] += matches!(fit.result[8] as i32, 1..=4) as u64;
                counts[2] += (fit.result[10] > 0.5) as u64;
                Ok(())
            })();
            if let Err(error) = result {
                counts[3] += 1;
                std::fs::write(
                    a.output.join("fits").join(format!("{name}.error.txt")),
                    format!("{error:#}"),
                )?;
                let _ = std::fs::remove_file(&temp);
            }
            if index % 200 == 0 {
                println!(
                    "rank {} {}/{} fitted/converged/legacy-cov/errors {:?}",
                    world.rank(),
                    index + 1,
                    names.len(),
                    counts
                );
            }
        }
        let mut total = [0_u64; 4];
        world.all_reduce_into(
            &counts[..],
            &mut total[..],
            mpi::collective::SystemOperation::sum(),
        );
        if world.rank() == 0 {
            let h = hdf5::File::create(a.output.join("fit_audit.h5"))?;
            io::data(
                &h,
                "fitted_converged_legacy_covariance_errors",
                &total,
                &[4],
            )?;
            println!("Complete fitted/converged/legacy-cov/errors {:?}", total);
        }
        Ok(())
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    app::run()
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    eprintln!("Build with --features pipeline");
    std::process::exit(2);
}
