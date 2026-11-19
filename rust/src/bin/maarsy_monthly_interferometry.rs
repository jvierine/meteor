//! Production imaging with strict UTC-month calibration selection and native MPI.
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    use anyhow::{ensure, Context};
    use clap::Parser;
    use maarsy_native::study::{
        alias,
        io::{self, monthly_calibration::MonthlyCalibration},
    };
    use mpi::traits::*;
    use std::path::PathBuf;

    #[derive(Parser)]
    struct Args {
        #[arg(long, default_value = "/mnt/data/juha/maarsy")]
        root: PathBuf,
        /// Defaults to root; resolves YYYY/MM/phase_calibration.h5.
        #[arg(long)]
        calibration_root: Option<PathBuf>,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, num_args=1..)]
        months: Vec<String>,
        #[arg(long)]
        single_event: Option<PathBuf>,
        #[arg(long, default_value_t = 10.)]
        extent_deg: f64,
    }
    let args = Args::parse();
    ensure!(
        args.extent_deg > 0. && args.extent_deg <= 10.,
        "extent must be in (0,10] degrees"
    );
    let universe = mpi::initialize().context("MPI initialization")?;
    let world = universe.world();
    let mut encoded = Vec::new();
    if world.rank() == 0 {
        let selected = (|| -> anyhow::Result<Vec<PathBuf>> {
            if let Some(path) = &args.single_event {
                return Ok(vec![path.clone()]);
            }
            ensure!(
                !args.months.is_empty(),
                "supply --months YYYYMM ... or --single-event"
            );
            let mut paths = Vec::new();
            for month in &args.months {
                ensure!(
                    month.len() == 6 && month.bytes().all(|b| b.is_ascii_digit()),
                    "invalid month {month}"
                );
                chrono::NaiveDate::parse_from_str(&format!("{month}01"), "%Y%m%d")?;
                let folder = args.root.join(&month[..4]).join(&month[4..]);
                let h = hdf5::File::open(folder.join("kep_collect.h5"))?;
                for name in io::strings(&h.dataset("fn")?)? {
                    let name = std::path::Path::new(&name)
                        .file_name()
                        .context("missing event name")?
                        .to_string_lossy();
                    ensure!(name.starts_with(month), "catalogue/event month mismatch");
                    paths.push(folder.join(name.as_ref()));
                }
            }
            paths.sort();
            paths.dedup();
            Ok(paths)
        })();
        match selected {
            Ok(paths) => encoded = serde_json::to_vec(&paths)?,
            Err(error) => {
                eprintln!("inventory: {error:#}");
                world.abort(1);
            }
        }
    }
    let mut len = encoded.len() as u64;
    world.process_at_rank(0).broadcast_into(&mut len);
    encoded.resize(len as usize, 0);
    world
        .process_at_rank(0)
        .broadcast_into(encoded.as_mut_slice());
    let paths: Vec<PathBuf> = serde_json::from_slice(&encoded)?;
    let calibration_root = args.calibration_root.as_deref().unwrap_or(&args.root);
    std::fs::create_dir_all(&args.output)?;
    let mut failures = 0_i32;
    for path in paths
        .iter()
        .skip(world.rank() as usize)
        .step_by(world.size() as usize)
    {
        let result = (|| -> anyhow::Result<()> {
            let name = path
                .file_name()
                .context("missing event name")?
                .to_string_lossy();
            ensure!(name.len() >= 8, "invalid event name");
            let job = io::Job {
                mode: "monthly-interferometry".into(),
                day: name[..8].into(),
                folder: path.parent().context("missing folder")?.into(),
                names: vec![name.to_string()],
            };
            let (events, errors) = io::read_events(&job);
            ensure!(errors.is_empty(), "event read errors: {errors:?}");
            if events.is_empty() {
                return Ok(());
            }
            ensure!(events.len() == 1, "expected one event");
            let event = &events[0];
            let calibration = MonthlyCalibration::load(calibration_root, &event.name, event.epoch)?;
            let folder = args.output.join(&name[..4]).join(&name[4..6]);
            std::fs::create_dir_all(&folder)?;
            let dest = folder.join(name.as_ref());
            ensure!(
                !dest.exists(),
                "output already exists {}; use a new run directory",
                dest.display()
            );
            // alias adds the reference table itself: pass only the monthly delta.
            let (directions, anchors) =
                alias::image_with_extent(&events, &calibration.correction_rad, args.extent_deg)?;
            let temp = dest.with_extension(format!("rank{}.partial.h5", world.rank()));
            let h = hdf5::File::create(&temp)?;
            io::text_attr(&h, "schema", "maarsy-monthly-interferometry-v1")?;
            io::text_attr(&h, "source_event", &path.canonicalize()?.to_string_lossy())?;
            io::text_attr(&h,"processing_backend","Rust MPI; monthly phase correction applied during peak-SNR-anchored hex/anemone alias tracking; raw cross-correlations unchanged")?;
            calibration.write_provenance(&h)?;
            let n = event.time.len();
            io::data(&h, "direction_internal_lm_coherence", &directions, &[n, 3])?;
            let enu: Vec<_> = directions
                .chunks_exact(3)
                .flat_map(|p| {
                    [
                        -p[0],
                        -p[1],
                        (1. - p[0] * p[0] - p[1] * p[1]).max(0.).sqrt(),
                    ]
                })
                .collect();
            io::data(&h, "direction_enu", &enu, &[n, 3])?;
            io::data(&h, "time_since_epoch_s", &event.time, &[n])?;
            io::data(&h, "pulse_index", &event.pulse, &[n])?;
            io::data(
                &h,
                "source_row",
                &event.row.iter().map(|i| *i as u64).collect::<Vec<_>>(),
                &[n],
            )?;
            io::data(&h, "range_m", &event.range, &[n])?;
            io::data(&h, "snr_linear", &event.snr, &[n])?;
            io::scalar(&h, "epoch_unix_s", &event.epoch)?;
            io::scalar(&h, "anchor_index", &(anchors[0] as u64))?;
            h.flush()?;
            drop(h);
            std::fs::rename(temp, &dest)?;
            println!(
                "{}",
                serde_json::json!({"event":event.name,"month":calibration.month,"calibration":calibration.path,"calibration_sha256":calibration.sha256,"pulses":n,"rank":world.rank()})
            );
            Ok(())
        })();
        if let Err(error) = result {
            failures += 1;
            eprintln!("{}: {error:#}", path.display());
        }
    }
    let mut total = 0_i32;
    world.all_reduce_into(
        &failures,
        &mut total,
        mpi::collective::SystemOperation::sum(),
    );
    ensure!(
        total == 0,
        "{total} events failed; no missing-month fallback was applied"
    );
    Ok(())
}

#[cfg(not(feature = "pipeline"))]
fn main() {
    eprintln!("Build with --features pipeline");
    std::process::exit(2);
}
