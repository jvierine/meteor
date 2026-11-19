//! Moving shower admission from the full accepted catalogue, before re-fitting.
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
        calibration: Option<PathBuf>,
        #[arg(long)]
        eop: Option<PathBuf>,
        #[arg(long)]
        height_model: Option<PathBuf>,
        #[arg(long)]
        msis_library: Option<PathBuf>,
        #[arg(long)]
        msis_parameters: Option<PathBuf>,
        #[arg(long)]
        weather: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        max_events: usize,
        #[arg(long, default_value_t = 2)]
        max_starts: usize,
        #[arg(long)]
        export_file_list: Option<PathBuf>,
        #[arg(long)]
        moving_reference: PathBuf,
        #[arg(long, default_value_t = 15.)]
        preselection_radius_deg: f64,
        #[arg(long)]
        reuse_fits: Option<PathBuf>,
    }
    fn selected(args: &Args) -> Result<Vec<io::Job>> {
        let mut all = Vec::new();
        for day in &args.days {
            for job in io::day_jobs(&args.root, &[day.clone()], 0)? {
                for name in job.names {
                    all.push(io::Job {
                        mode: "geminid-gcrs".into(),
                        day: day.clone(),
                        folder: job.folder.clone(),
                        names: vec![name],
                    });
                }
            }
        }
        if args.max_events > 0 && all.len() > args.max_events {
            ensure!(args.max_events >= 2, "need at least two events");
            all = (0..args.max_events)
                .map(|i| all[i * (all.len() - 1) / (args.max_events - 1)].clone())
                .collect();
        }
        Ok(all)
    }
    pub fn run() -> Result<()> {
        let args = Args::parse();
        let moving = MovingShower::load(&args.moving_reference)?;
        std::fs::create_dir_all(&args.output)?;
        if let Some(path) = &args.export_file_list {
            let jobs = selected(&args)?;
            let mut files: Vec<_> = jobs
                .iter()
                .map(|j| {
                    j.folder
                        .join(&j.names[0])
                        .strip_prefix(&args.root)
                        .unwrap()
                        .to_string_lossy()
                        .into_owned()
                })
                .collect();
            for day in &args.days {
                files.push(format!("{}/{}/kep_collect.h5", &day[..4], &day[4..6]));
            }
            files.sort();
            files.dedup();
            std::fs::write(path, files.join("\n") + "\n")?;
            let h = hdf5::File::create(args.output.join("selection.h5"))?;
            io::text_data(
                &h,
                "event_names",
                &jobs.iter().map(|j| j.names[0].clone()).collect::<Vec<_>>(),
            )?;
            println!("{} accepted source events selected", jobs.len());
            return Ok(());
        }
        let universe = mpi::initialize().context("MPI initialization")?;
        let world = universe.world();
        let mut encoded = if world.rank() == 0 {
            serde_json::to_vec(&selected(&args)?)?
        } else {
            vec![]
        };
        let mut size = encoded.len() as u64;
        world.process_at_rank(0).broadcast_into(&mut size);
        encoded.resize(size as usize, 0);
        world
            .process_at_rank(0)
            .broadcast_into(encoded.as_mut_slice());
        let jobs: Vec<io::Job> = serde_json::from_slice(&encoded)?;
        let frames = Frames::load(args.eop.as_deref().context("--eop required")?)?;
        let atmosphere = Atmosphere::load(
            args.msis_library
                .as_deref()
                .context("--msis-library required")?,
            args.msis_parameters
                .as_deref()
                .context("--msis-parameters required")?,
            args.weather.as_deref().context("--weather required")?,
            true,
        )?;
        let coefficients = hdf5::File::open(
            args.height_model
                .as_deref()
                .context("--height-model required")?,
        )?
        .dataset("xhat")?
        .read_raw::<f64>()?;
        let calibration = hdf5::File::open(
            args.calibration
                .as_deref()
                .context("--calibration required")?,
        )?;
        ensure!(
            calibration
                .dataset("calibration_accepted")?
                .read_scalar::<bool>()?,
            "rejected calibration"
        );
        let phase: [f64; 16] = calibration
            .dataset("phase_correction_rad")?
            .read_raw::<f64>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("phase dimensions"))?;
        if world.rank() == 0 {
            println!(
                "{} source events on {} Rust MPI ranks; no held-out selection",
                jobs.len(),
                world.size()
            );
        }
        let mut errors = 0_i32;
        for job in jobs
            .iter()
            .skip(world.rank() as usize)
            .step_by(world.size() as usize)
        {
            let name = &job.names[0];
            let dest = args.output.join(name);
            if dest.is_file() {
                continue;
            }
            let result = (|| -> Result<()> {
                let (events, read_errors) = io::read_events(job);
                ensure!(
                    read_errors.is_empty() && events.len() == 1,
                    "unreadable accepted source: {read_errors:?}"
                );
                let event = &events[0];
                let original = frames.radiant(&event.original, event.epoch)?;
                // A generous MOVING admission region precedes imaging. The
                // final 5-degree membership is evaluated on the re-imaged
                // original-phase state by maarsy_geminid_summary.
                let member =
                    moving.member(&original, args.preselection_radius_deg, 28000., 42000.)?;
                let temp = dest.with_extension(format!("rank{}.partial.h5", world.rank()));
                if member {
                    if let Some(old) = &args.reuse_fits {
                        let source = old.join(name);
                        if source.is_file() {
                            let cached = hdf5::File::open(&source)?;
                            let reusable = ["original_enu", "original_gcrs", "calibrated_gcrs"]
                                .iter()
                                .all(|case| cached.link_exists(&format!("{case}/radiant")));
                            drop(cached);
                            if reusable {
                                std::fs::copy(source, &temp)?;
                                let cached = hdf5::File::open_rw(&temp)?;
                                io::text_attr(&cached,"moving_admission","Full accepted date catalogue, moving 15-degree SCE guard at detection epoch, 28-42 km/s; existing identical per-event fits reused; final moving core is selected on original_gcrs/radiant")?;
                                cached.flush()?;
                                drop(cached);
                                std::fs::rename(temp, &dest)?;
                                return Ok(());
                            }
                        }
                    }
                }
                let h = hdf5::File::create(&temp)?;
                io::scalar(&h, "epoch_utc_unix", &event.epoch)?;
                io::scalar(&h, "geminid_member", &member)?;
                io::data(&h, "reference_radiant", &original, &[6])?;
                io::text_attr(&h, "source_event", &event.path.to_string_lossy())?;
                io::text_attr(
                    &h,
                    "source_commit",
                    option_env!("MAARSY_SOURCE_COMMIT").unwrap_or("unrecorded"),
                )?;
                io::text_attr(&h, "radiant_columns", "RA_deg,Dec_deg,geocentric_speed_mps,lambda_minus_sun_deg,beta_deg,solar_longitude_at_detection_deg")?;
                io::text_attr(&h, "selection", "Full accepted date catalogue, moving SCE admission at detection solar longitude BEFORE imaging; original pulse masks; no fixed RA/Dec cone; no excluded calibration day")?;
                io::scalar(
                    &h,
                    "moving_admission_radius_deg",
                    &args.preselection_radius_deg,
                )?;
                io::text_attr(&h, "dynamics_comparison", "GCRS adds per-pulse Earth orientation, a rotating atmosphere and central Earth gravity; fixed-ENU reference omits those dynamics")?;
                if member {
                    let (before, _) = alias::image_with_extent(&events, &[0.; 16], 10.)?;
                    let (after, _) = alias::image_with_extent(&events, &phase, 10.)?;
                    for (label, angles, inertial) in [
                        ("original_enu", &before, false),
                        ("original_gcrs", &before, true),
                        ("calibrated_gcrs", &after, true),
                    ] {
                        let g = h.create_group(label)?;
                        let fit = if inertial {
                            fitting::fit_gcrs(
                                event,
                                angles,
                                &coefficients,
                                &atmosphere,
                                args.max_starts,
                                &frames,
                            )
                        } else {
                            fitting::fit(event, angles, &coefficients, &atmosphere, args.max_starts)
                        };
                        match fit {
                            Ok(fit) => {
                                fitting::write(&g, &fit)?;
                                match frames.radiant(&fit.result[..7], event.epoch) {
                                    Ok(r) => io::data(&g, "radiant", &r, &[6])?,
                                    Err(error) => {
                                        io::text_attr(&g, "radiant_error", &format!("{error:#}"))?
                                    }
                                }
                            }
                            Err(error) => io::text_attr(&g, "error", &format!("{error:#}"))?,
                        }
                    }
                    io::data(&h, "pulse_time_s", &event.time, &[event.time.len()])?;
                    io::data(
                        &h,
                        "pulse_fit_mask",
                        &event.fit_keep,
                        &[event.fit_keep.len()],
                    )?;
                    io::data(&h, "snr_linear", &event.snr, &[event.snr.len()])?;
                    io::data(&h, "phase_correction_rad", &phase, &[16])?;
                }
                h.flush()?;
                drop(h);
                std::fs::rename(temp, &dest)?;
                println!(
                    "{}",
                    serde_json::json!({"rank":world.rank(),"event":name,"geminid":member})
                );
                Ok(())
            })();
            if let Err(error) = result {
                errors += 1;
                std::fs::write(
                    args.output.join(format!("{name}.error.txt")),
                    format!("{error:#}"),
                )?;
            }
        }
        let mut total = 0;
        world.all_reduce_into(&errors, &mut total, mpi::collective::SystemOperation::sum());
        ensure!(total == 0, "{total} source events failed");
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
