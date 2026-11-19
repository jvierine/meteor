pub mod atmosphere;
pub mod alias;
pub mod calibration;
pub mod fitting;
pub mod io;
pub mod phasecal;
pub mod matched;
pub mod radiant;
pub mod gcrs;
pub mod sensitivity;

use anyhow::{ensure, Result};
use hdf5::File;
use io::{Event, Job};
use std::path::Path;

pub fn run_day(
    job: &Job,
    events: &[Event],
    errors: &[String],
    output: &Path,
    rank: i32,
    size: i32,
    overwrite: bool,
    iterations: usize,
    max_starts: usize,
    coefficients: &[f64],
    atmosphere: &atmosphere::Atmosphere,
) -> Result<()> {
    let path = output.join(format!("{}_{}.h5", job.mode, job.day));
    if path.exists() && !overwrite {
        return Ok(());
    }
    ensure!(
        events.len() >= 30,
        "only {} accepted events available",
        events.len()
    );
    io::geometry(events)?;
    let ant = calibration::calibrate(
        events,
        &(3..24).collect::<Vec<_>>(),
        &(1..8).collect::<Vec<_>>(),
        3,
        iterations,
        0.105,
    )?;
    let hex = calibration::calibrate(events, &[0, 1, 2], &[9, 10, 15], 9, iterations, 0.305)?;
    let temporary = path.with_extension(format!("rank{rank}.partial.h5"));
    let h = File::create(&temporary)?;
    io::text_attr(&h, "schema", "maarsy-phase-study-v2-rust")?;
    io::text_attr(&h, "date", &job.day)?;
    io::text_attr(&h, "mode", &job.mode)?;
    io::text_attr(
        &h,
        "processing_backend",
        "standalone Rust MPI, numerical processing and HDF5 I/O; no Python runtime",
    )?;
    io::text_attr(
        &h,
        "source_commit",
        option_env!("MAARSY_SOURCE_COMMIT").unwrap_or("unrecorded-build"),
    )?;
    io::text_attr(
        &h,
        "calibration_gauge",
        "training SNR-weighted all-pulse median direction is zenith",
    )?;
    io::text_attr(
        &h,
        "histogram_weight",
        "linear per-pulse SNR; no subsampling",
    )?;
    io::text_attr(
        &h,
        "atmosphere_coordinates",
        if atmosphere.site { "site" } else { "reference" },
    )?;
    io::text_attr(
        &h,
        "atmosphere_model",
        "rmsis native interface to original NRLMSIS 2.1; daily Ap; explicit weather inputs",
    )?;
    io::attr(&h, "mpi_size", &size)?;
    io::attr(&h, "mpi_rank", &rank)?;
    io::text_data(
        &h,
        "event_name",
        &events.iter().map(|e| e.name.clone()).collect::<Vec<_>>(),
    )?;
    io::text_data(&h, "read_errors", errors)?;
    io::data(
        &h,
        "t0",
        &events.iter().map(|e| e.epoch).collect::<Vec<_>>(),
        &[events.len()],
    )?;
    io::data(
        &h,
        "train",
        &events.iter().map(|e| e.train).collect::<Vec<_>>(),
        &[events.len()],
    )?;
    io::data(
        &h,
        "original_state",
        &events
            .iter()
            .flat_map(|e| e.original[..6].iter().copied())
            .collect::<Vec<_>>(),
        &[events.len(), 6],
    )?;
    let np = events.iter().map(|e| e.time.len()).sum::<usize>();
    for (key, get) in [
        ("t", (|e: &Event| &e.time) as fn(&Event) -> &Vec<f64>),
        ("r", |e| &e.range),
        ("snr", |e| &e.snr),
    ] {
        io::data(
            &h,
            key,
            &events
                .iter()
                .flat_map(|e| get(e).iter().copied())
                .collect::<Vec<_>>(),
            &[np],
        )?;
    }
    io::data(
        &h,
        "original_gidx",
        &events
            .iter()
            .flat_map(|e| e.old_keep.iter().copied())
            .collect::<Vec<_>>(),
        &[np],
    )?;
    let eid: Vec<i64> = events
        .iter()
        .enumerate()
        .flat_map(|(i, e)| std::iter::repeat_n(i as i64, e.time.len()))
        .collect();
    io::data(&h, "event_index", &eid, &[np])?;
    let mut offset = 0;
    let mut peaks = Vec::new();
    for e in events {
        let i = (0..e.snr.len())
            .max_by(|a, b| e.snr[*a].total_cmp(&e.snr[*b]))
            .unwrap();
        peaks.push((offset + i) as i64);
        offset += e.time.len();
    }
    io::data(&h, "peak_index", &peaks, &[events.len()])?;
    io::data(&h, "height_coefficients", coefficients, &[10])?;
    io::data(
        &h,
        "pairs",
        &events[0]
            .pairs
            .iter()
            .flatten()
            .map(|v| *v as i64)
            .collect::<Vec<_>>(),
        &[events[0].pairs.len(), 2],
    )?;
    io::data(
        &h,
        "antenna_xy_m",
        &events[0].xy.iter().flatten().copied().collect::<Vec<_>>(),
        &[events[0].xy.len(), 2],
    )?;
    io::data(&h, "baseline_phase_deg", &io::PHASE_DEG, &[16])?;
    for (key, cal) in [("anemone", &ant), ("hexagon", &hex)] {
        let g = h.create_group(key)?;
        io::data(&g, "before", &cal.before, &[np, 3])?;
        io::data(&g, "after", &cal.after, &[np, 3])?;
        io::data(&g, "phase", &cal.phase, &[16])?;
        io::data(
            &g,
            "history",
            &cal.history,
            &[iterations, cal.history_width],
        )?;
    }
    for (label, directions) in [("before", &ant.before), ("after", &ant.after)] {
        let fits = h.create_group(&format!("native_drag_{label}"))?;
        let mut offset = 0;
        for (i, event) in events.iter().enumerate() {
            let n = event.time.len();
            let group = fits.create_group(&i.to_string())?;
            match fitting::fit(
                event,
                &directions[3 * offset..3 * (offset + n)],
                coefficients,
                atmosphere,
                max_starts,
            ) {
                Ok(fit) => fitting::write(&group, &fit)?,
                Err(e) => io::text_attr(&group, "error", &format!("{e:#}"))?,
            }
            offset += n;
        }
    }
    h.flush()?;
    drop(h);
    std::fs::rename(temporary, &path)?;
    println!(
        "{}",
        serde_json::json!({"stage":"calibration","rank":rank,"day":job.day,"mode":job.mode,"accepted":events.len(),"pulses":np,"file":path})
    );
    Ok(())
}
