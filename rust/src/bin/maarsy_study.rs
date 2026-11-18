use anyhow::{ensure, Context, Result};
use clap::Parser;
use maarsy_native::study::{atmosphere::Atmosphere, io};
use mpi::traits::*;
use std::path::PathBuf;

#[derive(Parser, Clone)]
struct Args {
    #[arg(long, default_value = "/mnt/data/juha/maarsy")]
    root: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long,num_args=1..)]
    months: Vec<String>,
    #[arg(long)]
    single_event: Option<PathBuf>,
    #[arg(long)]
    height_model: Option<PathBuf>,
    #[arg(long)]
    sidecars_only: bool,
    #[arg(long)]
    inventory_only: bool,
    #[arg(long)]
    overwrite: bool,
    #[arg(long, default_value_t = 5)]
    iterations: usize,
    #[arg(long, default_value_t = 9)]
    max_starts: usize,
    #[arg(long)]
    msis_library: Option<PathBuf>,
    #[arg(long)]
    msis_parameters: Option<PathBuf>,
    #[arg(long)]
    weather: Option<PathBuf>,
    #[arg(long, default_value = "site")]
    atmosphere_coordinates: String,
}
fn run() -> Result<()> {
    hdf5::silence_errors(true);
    let args = Args::parse();
    let universe = mpi::initialize().context("MPI is already initialized")?;
    let world = universe.world();
    let rank = world.rank();
    let size = world.size();
    std::fs::create_dir_all(&args.output)?;
    let mut encoded = Vec::new();
    if rank == 0 {
        let jobs = if let Some(event) = &args.single_event {
            let name = event
                .file_name()
                .context("missing event filename")?
                .to_string_lossy()
                .into_owned();
            ensure!(name.len() >= 8, "invalid event filename");
            vec![io::Job {
                mode: "fixture".into(),
                day: name[..8].into(),
                folder: event.parent().unwrap().into(),
                names: vec![name],
            }]
        } else {
            match io::inventory(&args.root, &args.months) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("inventory: {e:#}");
                    world.abort(1)
                }
            }
        };
        encoded = serde_json::to_vec(&jobs)?;
    }
    let mut length = encoded.len() as u64;
    world.process_at_rank(0).broadcast_into(&mut length);
    if rank != 0 {
        encoded.resize(length as usize, 0);
    }
    world
        .process_at_rank(0)
        .broadcast_into(encoded.as_mut_slice());
    let jobs: Vec<io::Job> = serde_json::from_slice(&encoded)?;
    if rank == 0 {
        println!(
            "{} calibration days on {} native Rust MPI ranks; HDF5 I/O is Rust",
            jobs.len(),
            size
        );
        let manifest = hdf5::File::create(args.output.join("manifest.h5"))?;
        io::text_data(
            &manifest,
            "day",
            &jobs.iter().map(|j| j.day.clone()).collect::<Vec<_>>(),
        )?;
        io::text_data(
            &manifest,
            "mode",
            &jobs.iter().map(|j| j.mode.clone()).collect::<Vec<_>>(),
        )?;
        io::data(
            &manifest,
            "catalogue_events",
            &jobs
                .iter()
                .map(|j| j.names.len() as u64)
                .collect::<Vec<_>>(),
            &[jobs.len()],
        )?;
        io::attr(&manifest, "mpi_size", &size)?;
        io::text_attr(
            &manifest,
            "processing_backend",
            "native Rust MPI and HDF5 I/O",
        )?;
        io::text_attr(&manifest,"selection","calendar-nearest day to 15 with >=100 catalogue entries, otherwise nearest available; December 12--16")?;
        manifest.flush()?;
    }
    world.barrier();
    if args.inventory_only {
        return Ok(());
    }
    let atmosphere = if args.sidecars_only {
        None
    } else {
        Some(Atmosphere::load(
            args.msis_library
                .as_deref()
                .context("--msis-library required")?,
            args.msis_parameters
                .as_deref()
                .context("--msis-parameters required")?,
            args.weather.as_deref().context("--weather required")?,
            args.atmosphere_coordinates == "site",
        )?)
    };
    let coefficients = if let Some(path) = &args.height_model {
        hdf5::File::open(path)?.dataset("xhat")?.read_raw::<f64>()?
    } else {
        Vec::new()
    };
    let mut failures = 0i32;
    for job in jobs.iter().skip(rank as usize).step_by(size as usize) {
        let result = (|| -> Result<()> {
            let (events, errors) = io::read_events(job);
            let file = io::sidecar(
                job,
                &events,
                &errors,
                &args.output,
                rank,
                size,
                args.overwrite,
            )?;
            println!(
                "{}",
                serde_json::json!({"stage":"sidecar","rank":rank,"day":job.day,"mode":job.mode,"events":events.len(),"pulses":events.iter().map(|e|e.time.len()).sum::<usize>(),"read_errors":errors.len(),"file":file})
            );
            if !args.sidecars_only {
                maarsy_native::study::run_day(
                    job,
                    &events,
                    &errors,
                    &args.output,
                    rank,
                    size,
                    args.overwrite,
                    args.iterations,
                    args.max_starts,
                    &coefficients,
                    atmosphere.as_ref().unwrap(),
                )?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            failures += 1;
            let message = format!("{error:#}");
            std::fs::write(
                args.output
                    .join(format!("{}_{}.rust.error.txt", job.mode, job.day)),
                &message,
            )?;
            eprintln!("rank={rank} day={} {message}", job.day);
        }
    }
    let mut total = 0;
    world.all_reduce_into(
        &failures,
        &mut total,
        mpi::collective::SystemOperation::sum(),
    );
    if rank == 0 {
        println!("Native Rust MPI stage complete: failures={total}");
    }
    if total > 0 {
        bail_error(total)?;
    }
    Ok(())
}
fn bail_error(total: i32) -> Result<()> {
    anyhow::bail!("{total} daily jobs failed; errors retained")
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e:#}");
        std::process::exit(1);
    }
}
