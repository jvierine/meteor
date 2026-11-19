//! Refit the full accepted date catalogue BEFORE selecting shower membership.
#[cfg(feature = "pipeline")]
#[path = "support/geminid_window.rs"]
mod geminid_window;
#[cfg(feature = "pipeline")]
mod pipeline {
    use super::geminid_window::MovingShower;
    use anyhow::{ensure, Context, Result};
    use clap::Parser;
    use maarsy_native::study::{alias, atmosphere::Atmosphere, fitting, io, radiant::Frames};
    use mpi::traits::*;
    use std::path::PathBuf;
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        root: PathBuf,
        #[arg(long,num_args=1..)]
        days: Vec<String>,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        moving_reference: PathBuf,
        #[arg(long,num_args=1..)]
        reuse_fits: Vec<PathBuf>,
        #[arg(long)]
        calibration: PathBuf,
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
    }
    const ADMISSION:&str="No angular or speed admission cut: original-phase GCRS imaging/fit for every readable catalogue-accepted source on the requested dates. A moving 15-degree, 28-42 km/s broad context is selected only AFTER this fit; final 5-degree, 30-40 km/s membership is held on original_gcrs/radiant across phase comparisons. No excluded calibration day.";
    pub fn run() -> Result<()> {
        let a = Args::parse();
        let moving = MovingShower::load(&a.moving_reference)?;
        std::fs::create_dir_all(&a.output)?;
        let universe = mpi::initialize().context("MPI initialization")?;
        let world = universe.world();
        let mut encoded = if world.rank() == 0 {
            let mut jobs = Vec::new();
            for day in &a.days {
                for j in io::day_jobs(&a.root, &[day.clone()], 0)? {
                    for name in j.names {
                        jobs.push(io::Job {
                            mode: "geminid-gcrs".into(),
                            day: day.clone(),
                            folder: j.folder.clone(),
                            names: vec![name],
                        });
                    }
                }
            }
            serde_json::to_vec(&jobs)?
        } else {
            vec![]
        };
        let mut len = encoded.len() as u64;
        world.process_at_rank(0).broadcast_into(&mut len);
        encoded.resize(len as usize, 0);
        world
            .process_at_rank(0)
            .broadcast_into(encoded.as_mut_slice());
        let jobs: Vec<io::Job> = serde_json::from_slice(&encoded)?;
        let frames = Frames::load(&a.eop)?;
        let atmosphere = Atmosphere::load(&a.msis_library, &a.msis_parameters, &a.weather, true)?;
        let coeff = hdf5::File::open(&a.height_model)?
            .dataset("xhat")?
            .read_raw::<f64>()?;
        let cal = hdf5::File::open(&a.calibration)?;
        ensure!(
            cal.dataset("calibration_accepted")?.read_scalar::<bool>()?,
            "rejected calibration"
        );
        let phase: [f64; 16] = cal
            .dataset("phase_correction_rad")?
            .read_raw::<f64>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("phase dimensions"))?;
        if world.rank() == 0 {
            println!(
                "{} accepted source events, {} MPI ranks, NO radiant/speed preselection",
                jobs.len(),
                world.size()
            );
        }
        let mut counts = [0_u64; 5]; // considered, reused, newly fitted, context members, errors
        for (index, j) in jobs
            .iter()
            .enumerate()
            .skip(world.rank() as usize)
            .step_by(world.size() as usize)
        {
            let name = &j.names[0];
            let dest = a.output.join(name);
            counts[0] += 1;
            if dest.exists() {
                continue;
            }
            let tmp = dest.with_extension(format!("rank{}.partial.h5", world.rank()));
            let result = (|| -> Result<()> {
                // Cached complete fits are scientifically identical; admission is recalculated
                // from their re-imaged original-phase state, never their old admission flag.
                for folder in &a.reuse_fits {
                    let source = folder.join(name);
                    if !source.is_file() {
                        continue;
                    }
                    let cached = hdf5::File::open(&source)?;
                    let cached_phase = cached
                        .dataset("phase_correction_rad")
                        .and_then(|d| d.read_raw::<f64>())
                        .unwrap_or_default();
                    if cached_phase.len() != 16
                        || cached_phase
                            .iter()
                            .zip(&phase)
                            .any(|(x, y)| !x.is_finite() || (x - y).abs() > 1e-12)
                    {
                        continue;
                    }
                    let reusable = ["original_enu", "original_gcrs", "calibrated_gcrs"]
                        .iter()
                        .all(|case| {
                            cached
                                .group(case)
                                .and_then(|g| g.dataset("radiant"))
                                .is_ok()
                        });
                    if !reusable {
                        continue;
                    }
                    let r: [f64; 6] = cached
                        .dataset("original_gcrs/radiant")?
                        .read_raw::<f64>()?
                        .try_into()
                        .map_err(|_| anyhow::anyhow!("radiant dimensions"))?;
                    let member = moving.member(&r, 15., 28000., 42000.)?;
                    drop(cached);
                    std::fs::copy(source, &tmp)?;
                    let h = hdf5::File::open_rw(&tmp)?;
                    h.dataset("geminid_member")?.write_scalar(&member)?;
                    if !h
                        .attr_names()?
                        .iter()
                        .any(|n| n == "unrestricted_admission")
                    {
                        io::text_attr(&h, "unrestricted_admission", ADMISSION)?;
                    }
                    h.flush()?;
                    drop(h);
                    std::fs::rename(&tmp, &dest)?;
                    counts[1] += 1;
                    counts[3] += member as u64;
                    return Ok(());
                }
                let (events, errors) = io::read_events(j);
                ensure!(
                    errors.is_empty() && events.len() == 1,
                    "unreadable source: {errors:?}"
                );
                let e = &events[0];
                let h = hdf5::File::create(&tmp)?;
                io::scalar(&h, "epoch_utc_unix", &e.epoch)?;
                io::data(
                    &h,
                    "reference_radiant",
                    &frames
                        .radiant(&e.original, e.epoch)
                        .unwrap_or([f64::NAN; 6]),
                    &[6],
                )?;
                io::text_attr(&h, "source_event", &e.path.to_string_lossy())?;
                io::text_attr(
                    &h,
                    "source_commit",
                    option_env!("MAARSY_SOURCE_COMMIT").unwrap_or("unrecorded"),
                )?;
                io::text_attr(&h, "unrestricted_admission", ADMISSION)?;
                io::text_attr(&h,"radiant_columns","RA_deg,Dec_deg,geocentric_speed_mps,lambda_minus_sun_deg,beta_deg,solar_longitude_at_detection_deg")?;
                io::data(&h, "pulse_time_s", &e.time, &[e.time.len()])?;
                io::data(&h, "pulse_fit_mask", &e.fit_keep, &[e.fit_keep.len()])?;
                io::data(&h, "snr_linear", &e.snr, &[e.snr.len()])?;
                io::data(&h, "phase_correction_rad", &phase, &[16])?;
                let (before, _) = alias::image_with_extent(&events, &[0.; 16], 10.)?;
                let g = h.create_group("original_gcrs")?;
                let original =
                    fitting::fit_gcrs(e, &before, &coeff, &atmosphere, a.max_starts, &frames)?;
                fitting::write(&g, &original)?;
                // A bound/invalid new state is recorded as a fit failure, not a preselection.
                let r = frames.radiant(&original.result[..7], e.epoch)?;
                io::data(&g, "radiant", &r, &[6])?;
                let member = moving.member(&r, 15., 28000., 42000.)?;
                io::scalar(&h, "geminid_member", &member)?;
                counts[2] += 1;
                counts[3] += member as u64;
                if member {
                    let (after, _) = alias::image_with_extent(&events, &phase, 10.)?;
                    for (label, angles, inertial) in [
                        ("original_enu", &before, false),
                        ("calibrated_gcrs", &after, true),
                    ] {
                        let g = h.create_group(label)?;
                        let fit = if inertial {
                            fitting::fit_gcrs(e, angles, &coeff, &atmosphere, a.max_starts, &frames)
                        } else {
                            fitting::fit(e, angles, &coeff, &atmosphere, a.max_starts)
                        };
                        match fit {
                            Ok(f) => {
                                fitting::write(&g, &f)?;
                                match frames.radiant(&f.result[..7], e.epoch) {
                                    Ok(r) => io::data(&g, "radiant", &r, &[6])?,
                                    Err(err) => io::text_attr(&g, "error", &format!("{err:#}"))?,
                                }
                            }
                            Err(err) => io::text_attr(&g, "error", &format!("{err:#}"))?,
                        }
                    }
                }
                h.flush()?;
                drop(h);
                std::fs::rename(&tmp, &dest)?;
                Ok(())
            })();
            if let Err(err) = result {
                counts[4] += 1;
                std::fs::write(
                    a.output.join(format!("{name}.error.txt")),
                    format!("{err:#}"),
                )?;
                let _ = std::fs::remove_file(&tmp);
            }
            if index % 100 == 0 {
                println!(
                    "rank {} {}/{} counts {:?}",
                    world.rank(),
                    index + 1,
                    jobs.len(),
                    counts
                );
            }
        }
        let mut total = [0_u64; 5];
        world.all_reduce_into(
            &counts[..],
            &mut total[..],
            mpi::collective::SystemOperation::sum(),
        );
        if world.rank() == 0 {
            let h = hdf5::File::create(a.output.parent().unwrap().join("admission_audit.h5"))?;
            io::data(
                &h,
                "considered_reused_newly_fitted_context_members_errors",
                &total,
                &[5],
            )?;
            io::text_attr(&h, "admission", ADMISSION)?;
            println!(
                "complete: {:?} considered/reused/newly-fitted/context-members/errors",
                total
            );
        }
        Ok(())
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
