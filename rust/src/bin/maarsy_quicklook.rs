//! Small, explicit calibration-only feedback test; no catalogue-wide processing.
use anyhow::{ensure, Context, Result};
use clap::Parser;
use maarsy_native::study::{calibration, io};
use mpi::traits::*;
use serde_json::json;
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    folder: PathBuf,
    #[arg(long)]
    day: String,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 40)]
    max_events: usize,
    #[arg(long, default_value_t = 2)]
    iterations: usize,
    #[arg(long)]
    all_events: bool,
    #[arg(long)]
    center_only: bool,
    #[arg(long)]
    beam_pattern: Option<PathBuf>,
}
fn main() -> Result<()> {
    hdf5::silence_errors(true);
    let args = Args::parse();
    ensure!(
        args.day.len() == 8 && args.day.bytes().all(|b| b.is_ascii_digit()),
        "invalid day"
    );
    ensure!(
        (30..=1000).contains(&args.max_events),
        "single-day test restricted to 30--1000 events"
    );
    let universe = mpi::initialize().context("MPI initialized")?;
    let world = universe.world();
    ensure!(world.size() <= 2, "quick test uses at most two ranks");
    let started = Instant::now();
    std::fs::create_dir_all(&args.output)?;
    let catalogue = hdf5::File::open(args.folder.join("kep_collect.h5"))?;
    let mut names: Vec<_> = io::strings(&catalogue.dataset("fn")?)?
        .iter()
        .filter_map(|s| {
            std::path::Path::new(s)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
        })
        .filter(|s| s.starts_with(&args.day))
        .collect();
    names.sort();
    names.dedup();
    ensure!(
        names.len() >= args.max_events,
        "too few catalogue entries on requested day"
    );
    let available = names.len();
    let candidates = if args.all_events {
        names.len()
    } else {
        (args.max_events * 4).min(names.len())
    };
    let selected = (0..candidates)
        .map(|i| names[i * (names.len() - 1) / (candidates - 1)].clone())
        .collect();
    let job = io::Job {
        mode: "quicklook".into(),
        day: args.day.clone(),
        folder: args.folder,
        names: selected,
    };
    let (pool, errors) = io::read_events(&job);
    ensure!(errors.is_empty(), "event read errors: {errors:?}");
    let mut events = Vec::new();
    if args.all_events {
        events = pool;
    } else {
        for training in [true, false] {
            let quota = if training {
                args.max_events * 4 / 5
            } else {
                args.max_events - args.max_events * 4 / 5
            };
            let subset: Vec<_> = pool.iter().filter(|e| e.train == training).collect();
            ensure!(
                subset.len() >= quota,
                "only {} eligible {} events in {} candidates",
                subset.len(),
                if training { "training" } else { "validation" },
                candidates
            );
            for i in 0..quota {
                events.push(subset[i * (subset.len() - 1) / (quota - 1)].clone());
            }
        }
    }
    events.sort_by(|a, b| a.name.cmp(&b.name));
    io::geometry(&events)?;
    if world.rank() == 0 {
        io::sidecar(&job, &events, &errors, &args.output, 0, world.size(), true)?;
    }
    let n = events.iter().map(|e| e.time.len()).sum::<usize>();
    let weights: Vec<_> = events.iter().flat_map(|e| e.snr.iter().copied()).collect();
    let heldout: Vec<_> = events
        .iter()
        .flat_map(|e| std::iter::repeat_n(!e.train, e.time.len()))
        .collect();
    for group in (world.rank() as usize..2).step_by(world.size() as usize) {
        let (name, selected, channels, reference, radius) = if group == 0 {
            (
                "anemone",
                (3..24).collect::<Vec<_>>(),
                (1..8).collect::<Vec<_>>(),
                3,
                0.105,
            )
        } else {
            ("hexagon", vec![0, 1, 2], vec![9, 10, 15], 9, 0.305)
        };
        let cal_start = Instant::now();
        let cal = if args.center_only {
            calibration::center_beam(
                &events,
                &selected,
                &channels,
                reference,
                radius,
                args.beam_pattern.as_deref(),
            )?
        } else {
            calibration::calibrate(
                &events,
                &selected,
                &channels,
                reference,
                args.iterations,
                radius,
            )?
        };
        let temporary = args.output.join(format!("{name}.partial.h5"));
        let file = hdf5::File::create(&temporary)?;
        io::text_attr(
            &file,
            "scope",
            "small calibration-only feedback test; not a monthly drift or radiant result",
        )?;
        io::text_attr(
            &file,
            "selection",
            if args.all_events {
                "all catalogue events for one day with current do_orbit=true; fixed filename hash train/test; all valid pulses"
            } else {
                "time-stratified accepted events; fixed filename hash train/test, 80/20 event quotas; all valid pulses"
            },
        )?;
        io::text_attr(
            &file,
            "pointing_assumption",
            if args.beam_pattern.is_some() {
                "training spatial beam pattern is aligned with the supplied zenith beam template; pointing phase gradient only; held-out events are not used for alignment"
            } else if args.center_only {
                "training central SNR-density peak is assumed zenith; phase-gradient only, no free channel selfcal; kernel sigma 0.75 degrees, central radius 3 degrees; recentering is not independent validation"
            } else {
                "training SNR-weighted median is forced to zenith; recentering alone is not validation"
            },
        )?;
        io::text_data(
            &file,
            "event_name",
            &events.iter().map(|e| e.name.clone()).collect::<Vec<_>>(),
        )?;
        io::data(&file, "before", &cal.before, &[n, 3])?;
        io::data(&file, "after", &cal.after, &[n, 3])?;
        io::data(&file, "snr_linear", &weights, &[n])?;
        io::data(&file, "heldout_pulse", &heldout, &[n])?;
        io::data(&file, "phase_correction_rad", &cal.phase, &[16])?;
        let bins = 31usize;
        let limit = 6.1;
        let edges: Vec<_> = (0..=bins)
            .map(|i| -limit + 2. * limit * i as f64 / bins as f64)
            .collect();
        let hist = |positions: &[f64], only_heldout: bool| {
            let mut h = vec![0.; bins * bins];
            let mut sum = 0.;
            for i in 0..n {
                if only_heldout && !heldout[i] {
                    continue;
                }
                sum += weights[i];
                let x = (-positions[3 * i]).asin().to_degrees();
                let y = (-positions[3 * i + 1]).asin().to_degrees();
                let ix = ((x + limit) / (2. * limit) * bins as f64).floor() as isize;
                let iy = ((y + limit) / (2. * limit) * bins as f64).floor() as isize;
                if ix >= 0 && iy >= 0 && ix < bins as isize && iy < bins as isize {
                    h[iy as usize * bins + ix as usize] += weights[i];
                }
            }
            for v in &mut h {
                *v /= sum;
            }
            h
        };
        let coherence = |positions: &[f64]| {
            let mut w = 0.;
            let mut value = 0.;
            for i in 0..n {
                if heldout[i] {
                    w += weights[i];
                    value += weights[i] * positions[3 * i + 2];
                }
            }
            value / w
        };
        let before = hist(&cal.before, false);
        let after = hist(&cal.after, false);
        let hold_before = hist(&cal.before, true);
        let hold_after = hist(&cal.after, true);
        io::data(&file, "hist_before", &before, &[bins, bins])?;
        io::data(&file, "hist_after", &after, &[bins, bins])?;
        io::data(&file, "heldout_hist_before", &hold_before, &[bins, bins])?;
        io::data(&file, "heldout_hist_after", &hold_after, &[bins, bins])?;
        io::data(&file, "angle_edges_deg", &edges, &[bins + 1])?;
        let validation = [coherence(&cal.before), coherence(&cal.after)];
        let mut peaks = Vec::new();
        for held in [false, true] {
            let w: Vec<_> = weights
                .iter()
                .zip(&heldout)
                .map(|(&w, &h)| if h == held { w } else { 0. })
                .collect();
            for positions in [&cal.before, &cal.after] {
                let peak = if let Some(path) = &args.beam_pattern {
                    calibration::template_peak(positions, &w, path)?
                } else {
                    calibration::beam_peak(positions, &w)?
                };
                peaks.extend(peak.map(|v| (-v).asin().to_degrees()));
            }
        }
        io::data(
            &file,
            "central_peak_train_test_before_after_east_north_deg",
            &peaks,
            &[2, 2, 2],
        )?;
        if args.beam_pattern.is_some() {
            io::text_attr(&file,"pointing_estimator","template correlation: log(1+SNR-bin/median-positive-bin) vs log(1+beam_gain/0.003); radius 5 degrees; 61 bins; original raw cross-phases are corrected and re-imaged")?;
        }
        io::data(
            &file,
            "heldout_snr_weighted_coherence_before_after",
            &validation,
            &[2],
        )?;
        file.flush()?;
        drop(file);
        std::fs::rename(temporary, args.output.join(format!("{name}.h5")))?;
        let phase: Vec<_> = cal.phase.iter().map(|v| v.to_degrees()).collect();
        let spec = json!({"months":[{"day":args.day,"row_label":"All pulses","edges":edges,"hist_before":before,"hist_after":after,"phase_deg":phase},
            {"day":args.day,"row_label":"Held-out pulses","edges":edges,"hist_before":hold_before,"hist_after":hold_after,"phase_deg":phase}],"geminids":{}});
        std::fs::write(
            args.output.join(format!("{name}_plot.json")),
            serde_json::to_vec_pretty(&spec)?,
        )?;
        println!(
            "{}",
            json!({"stage":"quicklook","group":name,"method":if args.center_only{"pointing phase gradient"}else{"selfcal"},"catalogue_events_in_day":available,"accepted_events":events.len(),"training_events":events.iter().filter(|e|e.train).count(),"heldout_events":events.iter().filter(|e|!e.train).count(),"pulses":n,"heldout_pulses":heldout.iter().filter(|v|**v).count(),"central_peaks_train_before_after_test_before_after_deg":peaks,"heldout_coherence_before_after":validation,"calibration_seconds":cal_start.elapsed().as_secs_f64(),"elapsed_seconds":started.elapsed().as_secs_f64(),"mpi_ranks":world.size()})
        );
    }
    Ok(())
}
