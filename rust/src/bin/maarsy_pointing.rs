//! Monthly all-pulse pointing study with native MPI/HDF5 and joint alias tracking.
use anyhow::{ensure, Context, Result};
use clap::Parser;
use maarsy_native::study::{alias, calibration, io};
use mpi::traits::*;
use serde_json::json;
use std::{path::PathBuf, time::Instant};
#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "/mnt/data/juha/maarsy")]
    root: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    day: Option<String>,
    #[arg(long, default_value = "cal/maarsy_antenna_00.txt")]
    beam_pattern: PathBuf,
    #[arg(long, default_value_t = 0)]
    max_events: usize,
    #[arg(long)]
    overwrite: bool,
}
fn day(args: &Args, job: &io::Job, rank: i32, size: i32) -> Result<serde_json::Value> {
    let start = Instant::now();
    let dest = args.output.join(&job.day);
    std::fs::create_dir_all(&dest)?;
    if dest.join("complete.json").is_file() && !args.overwrite {
        return Ok(json!({"day":job.day,"status":"already complete"}));
    }
    let mut chosen = job.clone();
    if args.max_events > 0 && chosen.names.len() > args.max_events {
        ensure!(args.max_events >= 2, "need at least two events");
        chosen.names = (0..args.max_events)
            .map(|i| job.names[i * (job.names.len() - 1) / (args.max_events - 1)].clone())
            .collect();
    }
    let (events, errors) = io::read_events(&chosen);
    io::geometry(&events)?;
    io::sidecar(&chosen, &events, &errors, &dest, rank, size, true)?;
    ensure!(
        errors.is_empty(),
        "{} event read errors; inspect sidecar",
        errors.len()
    );
    ensure!(
        events.len() >= 20,
        "too few accepted events: {}",
        events.len()
    );
    let weights: Vec<_> = events.iter().flat_map(|e| e.snr.iter().copied()).collect();
    let np = weights.len();
    let (before, anchors) = alias::image(&events, &[0.; 16])?;
    let center = calibration::template_peak(&before, &weights, &args.beam_pattern)?;
    let mut phase = [0.; 16];
    let xy = &events[0].xy;
    for (channels, reference) in [((1..8).collect::<Vec<_>>(), 3), (vec![9, 10, 15], 9)] {
        for ch in channels {
            phase[ch] = -calibration::K
                * ((xy[ch][0] - xy[reference][0]) * center[0]
                    + (xy[ch][1] - xy[reference][1]) * center[1]);
        }
    }
    let (after, anchors_after) = alias::image(&events, &phase)?;
    ensure!(anchors == anchors_after, "anchor changed");
    let mut changed_branch = Vec::new();
    for i in 0..np {
        changed_branch.push(
            (after[3 * i] - before[3 * i] + center[0])
                .hypot(after[3 * i + 1] - before[3 * i + 1] + center[1])
                > 1_f64.to_radians().sin(),
        );
    }
    let branch_changes = changed_branch.iter().filter(|v| **v).count();
    let after_center = calibration::template_peak(&after, &weights, &args.beam_pattern)?;
    let tmp = dest.join("positions.partial.h5");
    let h = hdf5::File::create(&tmp)?;
    io::text_attr(&h,"method","anemone precision; hexagon branch selection among anemone-compatible directions; peak-SNR pulse anchor; forward/backward temporal continuity")?;
    io::text_attr(&h,"calibration","all accepted-event pulses; common pointing phase gradient from log-SNR beam-template registration; not independent free channel phase estimation")?;
    io::text_attr(
        &h,
        "source_commit",
        option_env!("MAARSY_SOURCE_COMMIT").unwrap_or("unrecorded"),
    )?;
    io::text_attr(&h,"axis_convention","physical ENU direction cosines are minus internal l,m; correction is applied to cross-phases before re-imaging")?;
    io::data(&h, "before", &before, &[np, 3])?;
    io::data(&h, "after", &after, &[np, 3])?;
    io::data(&h, "snr_linear", &weights, &[np])?;
    io::data(&h, "phase_correction_rad", &phase, &[16])?;
    io::data(&h, "reference_phase_deg", &io::PHASE_DEG, &[16])?;
    io::data(
        &h,
        "updated_phase_deg",
        &phase
            .iter()
            .zip(io::PHASE_DEG)
            .map(|(d, p)| p + d.to_degrees())
            .collect::<Vec<_>>(),
        &[16],
    )?;
    io::data(
        &h,
        "branch_change_after_recalibration",
        &changed_branch,
        &[np],
    )?;
    let correction = center.map(|v| v.asin().to_degrees());
    io::data(&h, "pointing_correction_east_north_deg", &correction, &[2])?;
    io::data(&h, "template_center_before_internal_lm", &center, &[2])?;
    io::data(&h, "template_center_after_internal_lm", &after_center, &[2])?;
    io::text_data(
        &h,
        "event_name",
        &events.iter().map(|e| e.name.clone()).collect::<Vec<_>>(),
    )?;
    io::data(
        &h,
        "anchor_valid_pulse_index",
        &anchors.iter().map(|i| *i as u64).collect::<Vec<_>>(),
        &[events.len()],
    )?;
    io::data(
        &h,
        "anchor_source_row_index",
        &events
            .iter()
            .zip(&anchors)
            .map(|(e, a)| e.row[*a] as u64)
            .collect::<Vec<_>>(),
        &[events.len()],
    )?;
    let mut offsets = vec![0_u64];
    for e in &events {
        offsets.push(offsets.last().unwrap() + e.time.len() as u64);
    }
    io::data(&h, "event_pulse_offset", &offsets, &[offsets.len()])?;
    let bins = 61;
    let limit = 6.1;
    let edges: Vec<_> = (0..=bins)
        .map(|i| -limit + 2. * limit * i as f64 / bins as f64)
        .collect();
    let histogram = |p: &[f64]| {
        let mut hist = vec![0.; bins * bins];
        let sum = weights.iter().sum::<f64>();
        for (i, &w) in weights.iter().enumerate() {
            let x = (((-p[3 * i]).asin().to_degrees() + limit) / (2. * limit) * bins as f64).floor()
                as isize;
            let y = (((-p[3 * i + 1]).asin().to_degrees() + limit) / (2. * limit) * bins as f64)
                .floor() as isize;
            if x >= 0 && y >= 0 && x < bins as isize && y < bins as isize {
                hist[y as usize * bins + x as usize] += w / sum;
            }
        }
        hist
    };
    let hb = histogram(&before);
    let ha = histogram(&after);
    io::data(&h, "hist_before", &hb, &[bins, bins])?;
    io::data(&h, "hist_after", &ha, &[bins, bins])?;
    io::data(&h, "angle_edges_deg", &edges, &[edges.len()])?;
    io::attr(&h, "mpi_size", &size)?;
    io::attr(&h, "accepted_events", &(events.len() as u64))?;
    h.flush()?;
    drop(h);
    std::fs::rename(tmp, dest.join("positions.h5"))?;
    let spec = json!({"kind":"pointing","day":job.day,"events":events.len(),"pulses":np,"edges":edges,"hist_before":hb,"hist_after":ha,"phase_deg":phase.map(f64::to_degrees),"pointing_correction_deg":correction,"residual_center_deg":after_center.map(|v|(-v).asin().to_degrees())});
    std::fs::write(
        dest.join("plot_spec.json"),
        serde_json::to_vec_pretty(&spec)?,
    )?;
    let result = json!({"day":job.day,"events":events.len(),"pulses":np,"branch_changes_after_recalibration":branch_changes,"pointing_correction_deg":correction,"residual_center_deg":after_center.map(|v|(-v).asin().to_degrees()),"seconds":start.elapsed().as_secs_f64(),"rank":rank,"status":"complete"});
    std::fs::write(
        dest.join("complete.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    Ok(result)
}
fn main() -> Result<()> {
    hdf5::silence_errors(true);
    let args = Args::parse();
    let universe = mpi::initialize().context("MPI init")?;
    let world = universe.world();
    std::fs::create_dir_all(&args.output)?;
    let mut bytes = Vec::new();
    if world.rank() == 0 {
        let jobs = if let Some(d) = &args.day {
            ensure!(
                d.len() == 8 && d.bytes().all(|b| b.is_ascii_digit()),
                "invalid day"
            );
            let folder = args.root.join(&d[..4]).join(&d[4..6]);
            let h = hdf5::File::open(folder.join("kep_collect.h5"))?;
            let mut names: Vec<_> = io::strings(&h.dataset("fn")?)?
                .iter()
                .filter_map(|s| {
                    std::path::Path::new(s)
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                })
                .filter(|s| s.starts_with(d))
                .collect();
            names.sort();
            names.dedup();
            vec![io::Job {
                mode: "pointing".into(),
                day: d.clone(),
                folder,
                names,
            }]
        } else {
            io::inventory(&args.root, &[])?
                .into_iter()
                .filter(|j| j.mode == "monthly")
                .collect()
        };
        let h = hdf5::File::create(args.output.join("manifest.h5"))?;
        io::text_data(
            &h,
            "day",
            &jobs.iter().map(|j| j.day.clone()).collect::<Vec<_>>(),
        )?;
        io::attr(&h, "mpi_size", &world.size())?;
        h.flush()?;
        println!(
            "{} one-day jobs, {} native MPI ranks; no trajectory fits",
            jobs.len(),
            world.size()
        );
        bytes = serde_json::to_vec(&jobs)?;
    }
    let mut length = bytes.len() as u64;
    world.process_at_rank(0).broadcast_into(&mut length);
    if world.rank() != 0 {
        bytes.resize(length as usize, 0);
    }
    world
        .process_at_rank(0)
        .broadcast_into(bytes.as_mut_slice());
    let jobs: Vec<io::Job> = serde_json::from_slice(&bytes)?;
    let mut failures = 0_i32;
    for job in jobs
        .iter()
        .skip(world.rank() as usize)
        .step_by(world.size() as usize)
    {
        match day(&args, job, world.rank(), world.size()) {
            Ok(v) => println!("{v}"),
            Err(e) => {
                failures += 1;
                std::fs::write(
                    args.output.join(format!("{}.error.txt", job.day)),
                    format!("{e:#}"),
                )?;
                eprintln!("{}: {e:#}", job.day);
            }
        }
    }
    let mut total = 0_i32;
    world.all_reduce_into(
        &failures,
        &mut total,
        mpi::collective::SystemOperation::sum(),
    );
    ensure!(total == 0, "{total} daily jobs failed");
    Ok(())
}
