//! Standalone MPI raw-UD3 measurement regeneration for accepted catalogue events.
use anyhow::{ensure, Context, Result};
use clap::Parser;
use maarsy_native::study::{io, matched, phasecal};
use mpi::traits::*;
use std::{collections::BTreeSet, path::PathBuf};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "/mnt/data/juha/maarsy")]
    root: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long,num_args=1..)]
    months: Vec<String>,
    #[arg(long)]
    single_event: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    incoh: usize,
    #[arg(long, default_value_t = 0)]
    fft_factor: usize,
    #[arg(long, default_value_t = 4)]
    interpolation: usize,
    #[arg(long)]
    overwrite: bool,
    #[arg(long)]
    common_reference: bool,
    #[arg(long,num_args=1..)]
    days: Vec<String>,
    /// Maximum catalogue entries per date; zero uses all entries.
    #[arg(long, default_value_t = 400)]
    events_per_day: usize,
}
fn run() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !args.common_reference
            || args.single_event.is_some()
            || (!args.days.is_empty()
                && args.days.len() <= 4
                && (args.events_per_day == 0 || (2..=400).contains(&args.events_per_day))),
        "common-reference sample requires one event or up to four dates; events-per-day is 0 (all) or 2--400"
    );
    let universe = mpi::initialize().context("MPI already initialized")?;
    let world = universe.world();
    let rank = world.rank();
    let size = world.size();
    let mut encoded = Vec::new();
    if rank == 0 {
        let jobs: Vec<(PathBuf, String)> = if let Some(path) = &args.single_event {
            vec![(
                path.parent().unwrap().into(),
                path.file_name().unwrap().to_string_lossy().into_owned(),
            )]
        } else if !args.days.is_empty() {
            let mut selected = Vec::new();
            for job in io::day_jobs(&args.root, &args.days, args.events_per_day)? {
                let (events, errors) = io::read_events(&job);
                ensure!(errors.is_empty(), "source read errors: {errors:?}");
                println!("{}: {} accepted meteors from {} catalogue entries", job.day, events.len(), job.names.len());
                selected.extend(events.iter().map(|e| (job.folder.clone(), e.name.clone())));
            }
            selected
        } else {
            io::inventory(&args.root, &args.months)?
                .iter()
                .flat_map(|j| j.names.iter().map(|n| (j.folder.clone(), n.clone())))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect()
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
    let jobs: Vec<(PathBuf, String)> = serde_json::from_slice(&encoded)?;
    if rank == 0 {
        println!(
            "{} source events on {size} native MPI matched-filter workers",
            jobs.len()
        );
    }
    let mut failures = 0i32;
    for (folder, name) in jobs.iter().skip(rank as usize).step_by(size as usize) {
        let destination = args.output.join(&name[..4]).join(&name[4..6]).join(name);
        if destination.exists() {
            ensure!(
                destination.canonicalize()? != folder.join(name).canonicalize()?,
                "refusing to overwrite a source event"
            );
        }
        if destination.exists() && !args.overwrite {
            continue;
        }
        let result = (|| -> Result<()> {
            let job = io::Job {
                mode: "matched-filter".into(),
                day: name[..8].into(),
                folder: folder.clone(),
                names: vec![name.clone()],
            };
            let (events, errors) = io::read_events(&job);
            ensure!(
                events.len() == 1,
                "source event not accepted or unreadable: {errors:?}"
            );
            let event = &events[0];
            let pairs = if args.common_reference {
                phasecal::common_reference_pairs(&event.pairs)?
            } else {
                event.pairs.clone()
            };
            let raw = folder.join(
                name.strip_suffix(".h5")
                    .context("expected .ud3.h5 source")?,
            );
            let voltage = matched::read_ud3(&raw)?;
            let source = hdf5::File::open(&event.path)?;
            let incoh = if args.incoh > 0 {
                args.incoh
            } else {
                voltage.pulses + 1 - source.dataset("zxc")?.shape()[0]
            };
            let code_samples = 16 * (voltage.sampling_rate * 2e-6).round() as usize;
            let fft_factor = if args.fft_factor > 0 {
                args.fft_factor
            } else {
                source.dataset("rrvec")?.size() / code_samples
            };
            ensure!(
                (voltage.epoch - event.epoch).abs() < 0.0001,
                "raw/catalogue epoch mismatch"
            );
            let m = matched::measure(&voltage, &pairs, incoh, fft_factor, args.interpolation)?;
            ensure!(!m.aliased,"native bank prefers aliased code for a previously accepted event; inspect explicitly");
            std::fs::create_dir_all(destination.parent().unwrap())?;
            let tmp = destination.with_extension(format!("rank{rank}.partial.h5"));
            let h = hdf5::File::create(&tmp)?;
            io::text_attr(
                &h,
                "processing_backend",
                "Rust UD3 decoder, FFT bank, pulse/cross-correlations and HDF5; native MPI",
            )?;
            io::text_attr(&h, "source_event", &event.path.to_string_lossy())?;
            io::text_attr(
                &h,
                "source_commit",
                option_env!("MAARSY_SOURCE_COMMIT").unwrap_or("unrecorded-build"),
            )?;
            io::text_attr(&h,"selection","accepted source catalogue membership held fixed; per-pulse legacy MF SNR/phase criteria")?;
            io::text_attr(&h,"range_interpolation","legacy-compatible linear interpolation, including original edge-coordinate convention; original Python retained for comparison")?;
            io::text_attr(
                &h,
                "correlation_noise_statistics",
                "not re-estimated; missing background/std explicitly NaN",
            )?;
            io::scalar(&h, "t0", &voltage.epoch)?;
            io::scalar(&h, "do_orbit", &true)?;
            io::scalar(&h, "incoh_int", &(incoh as u64))?;
            io::attr(&h, "sampling_rate_hz", &voltage.sampling_rate)?;
            io::attr(&h, "frequency_hz", &53.5e6)?;
            io::attr(&h, "range_interpolation_factor", &(m.interpolation as u64))?;
            let n = m.snr.len();
            let nb = pairs.len();
            for (key, v) in [
                ("r", &m.ranges),
                ("snr", &m.snr),
                ("rvec", &m.range_grid),
                ("rrvec", &m.rate_grid),
            ] {
                io::data(&h, key, v, &[v.len()])?;
            }
            io::data(&h, "r_idx", &m.range_indices, &[n])?;
            io::data(&h, "doppler_idx", &m.doppler_indices, &[n])?;
            io::data(&h, "t_idx", &(0..n as i64).collect::<Vec<_>>(), &[n])?;
            io::data(&h, "gidx", &m.keep, &[m.keep.len()])?;
            io::data(
                &h,
                "snr_array",
                &m.snr_array,
                &[voltage.pulses, voltage.ranges],
            )?;
            let cast = |v: &[num_complex::Complex64]| {
                v.iter()
                    .map(|x| num_complex::Complex32::new(x.re as f32, x.im as f32))
                    .collect::<Vec<_>>()
            };
            io::data(&h, "zxc", &cast(&m.zxc), &[n, nb])?;
            io::data(&h, "zpp", &cast(&m.zpp), &[1, voltage.pulses])?;
            io::data(
                &h,
                "zxc_bg",
                &vec![num_complex::Complex32::new(f32::NAN, f32::NAN); n * nb],
                &[n, nb],
            )?;
            io::data(&h, "zxc_std", &vec![f32::NAN; n * nb], &[n, nb])?;
            io::data(
                &h,
                "pairs",
                &pairs
                    .iter()
                    .flatten()
                    .map(|x| *x as i64)
                    .collect::<Vec<_>>(),
                &[nb, 2],
            )?;
            io::data(
                &h,
                "x",
                &event.xy.iter().map(|p| p[0]).collect::<Vec<_>>(),
                &[event.xy.len()],
            )?;
            io::data(
                &h,
                "y",
                &event.xy.iter().map(|p| p[1]).collect::<Vec<_>>(),
                &[event.xy.len()],
            )?;
            // Only starting parameters/mask are inherited; no stale trajectory/orbit product.
            io::data(&h, "msis_xhat", &event.original, &[7])?;
            h.dataset("msis_xhat")?
                .new_attr_builder()
                .with_data("starting reference, not a new fit")
                .create("status")?;
            let original_times: Vec<_> = event
                .time
                .iter()
                .zip(&event.fit_keep)
                .filter(|(_, keep)| **keep)
                .map(|(t, _)| *t)
                .collect();
            io::data(&h, "msis_timevec", &original_times, &[original_times.len()])?;
            h.flush()?;
            drop(h);
            std::fs::rename(tmp, &destination)?;
            println!(
                "{}",
                serde_json::json!({"rank":rank,"file":destination,"pulses":voltage.pulses,"retained":m.keep.len(),"sampling_rate":voltage.sampling_rate})
            );
            Ok(())
        })();
        if let Err(error) = result {
            failures += 1;
            std::fs::create_dir_all(destination.parent().unwrap())?;
            std::fs::write(
                destination.with_extension("rust.error.txt"),
                format!("{error:#}"),
            )?;
            eprintln!("{name}: {error:#}");
        }
    }
    let mut total = 0;
    world.all_reduce_into(
        &failures,
        &mut total,
        mpi::collective::SystemOperation::sum(),
    );
    ensure!(total == 0, "{total} native raw-measurement jobs failed");
    if rank == 0 && !args.days.is_empty() {
        let mut catalogues = std::collections::BTreeMap::<PathBuf, Vec<String>>::new();
        for (_, name) in &jobs {
            let folder = args.output.join(&name[..4]).join(&name[4..6]);
            catalogues
                .entry(folder.clone())
                .or_default()
                .push(folder.join(name).to_string_lossy().into_owned());
        }
        for (folder, names) in catalogues {
            let h = hdf5::File::create(folder.join("kep_collect.h5"))?;
            io::text_data(&h, "fn", &names)?;
            io::text_attr(
                &h,
                "selection",
                "accepted-event selected-day common-reference raw measurements",
            )?;
            h.flush()?;
        }
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e:#}");
        std::process::exit(1);
    }
}
