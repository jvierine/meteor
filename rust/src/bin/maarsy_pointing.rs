//! Monthly all-pulse pointing study with native MPI/HDF5 and joint alias tracking.
use anyhow::{ensure, Context, Result};
use clap::Parser;
use maarsy_native::study::{alias, calibration, io, phasecal};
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
    #[arg(long,num_args=1..)]
    days: Vec<String>,
    #[arg(long, default_value = "cal/maarsy_antenna_00.txt")]
    beam_pattern: PathBuf,
    #[arg(long, default_value_t = 0)]
    max_events: usize,
    #[arg(long)]
    overwrite: bool,
    #[arg(long, default_value_t = 6.1)]
    extent_deg: f64,
    #[arg(long)]
    fit_channel_phases: bool,
    #[arg(long, default_value_t = 3)]
    iterations: usize,
    #[arg(long)]
    sidecar: Option<PathBuf>,
    #[arg(long)]
    monthly: bool,
    #[arg(long)]
    job_manifest: Option<PathBuf>,
    #[arg(long)]
    wait_for_input: bool,
    #[arg(long)]
    publish_calibration_root: Option<PathBuf>,
}
fn day(args: &Args, job: &io::Job, rank: i32, size: i32) -> Result<serde_json::Value> {
    let start = Instant::now();
    let dest = args.output.join(&job.day);
    std::fs::create_dir_all(&dest)?;
    if dest.join("complete.json").is_file() && !args.overwrite {
        if args.fit_channel_phases {
            let h = hdf5::File::open(dest.join("positions.h5"))?;
            ensure!(h.link_exists("phase_reference_channel")&&h.dataset("phase_reference_channel")?.read_scalar::<i32>()?==3,"existing result uses the old separate-reference calibration; use a new output directory");
        }
        return Ok(json!({"day":job.day,"status":"already complete"}));
    }
    let mut chosen = job.clone();
    if args.max_events > 0 && chosen.names.len() > args.max_events {
        ensure!(args.max_events >= 2, "need at least two events");
        chosen.names = (0..args.max_events)
            .map(|i| job.names[i * (job.names.len() - 1) / (args.max_events - 1)].clone())
            .collect();
    }
    let (events, errors) = if let Some(path) = &args.sidecar {
        let pool = io::calibration_sidecar(path)?;
        (
            pool.into_iter()
                .filter(|e| chosen.names.contains(&e.name))
                .collect(),
            Vec::new(),
        )
    } else {
        io::read_events(&chosen)
    };
    io::geometry(&events)?;
    if args.sidecar.is_none() {
        io::sidecar(&chosen, &events, &errors, &dest, rank, size, true)?;
    }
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
    if args.fit_channel_phases {
        phasecal::common_reference_channels(&events[0].pairs)?;
    }
    let weights: Vec<_> = events.iter().flat_map(|e| e.snr.iter().copied()).collect();
    let np = weights.len();
    let (before, anchors) = alias::image_with_extent(&events, &[0.; 16], args.extent_deg)?;
    let center = calibration::template_peak(&before, &vec![1.;np], &args.beam_pattern)?;
    let mut phase = [0.; 16];
    let mut phase_history = Vec::new();
    let mut costs = None;
    let mut calibration_mask=vec![true;np];let mut selection_center=center;let mut robust_weights=None;let mut initial_core=None;
    let xy = &events[0].xy;
    if !args.fit_channel_phases {
        for (channels, reference) in [((1..8).collect::<Vec<_>>(), 3), (vec![9, 10, 15], 9)] {
            for ch in channels {
                phase[ch] = -calibration::K
                    * ((xy[ch][0] - xy[reference][0]) * center[0]
                        + (xy[ch][1] - xy[reference][1]) * center[1]);
            }
        }
    }
    let (after, anchors_after) = if args.fit_channel_phases {
        let solution = phasecal::calibrate(
            &events,
            &before,
            args.extent_deg,
            &args.beam_pattern,
            args.iterations,
        )?;
        phase = solution.phase;
        phase_history = solution.history;
        costs = Some(solution.costs);
        calibration_mask=solution.mask;selection_center=solution.initial_center;robust_weights=Some(solution.robust_weights);
        initial_core = Some(solution.initial_mask);
        (solution.after, anchors.clone())
    } else {
        alias::image_with_extent(&events, &phase, args.extent_deg)?
    };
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
    let core_weights:Vec<_>=weights.iter().zip(&calibration_mask).map(|(w,m)|if *m{*w}else{0.}).collect();
    let core_snr=core_weights.iter().sum::<f64>();let core_count=calibration_mask.iter().filter(|m|**m).count();
    let after_center = calibration::template_peak(&after, &calibration_mask.iter().map(|m|f64::from(*m)).collect::<Vec<_>>(), &args.beam_pattern)?;
    let sum_weight = weights.iter().sum::<f64>();
    let mean_coherence = |p: &[f64]| {
        weights
            .iter()
            .enumerate()
            .map(|(i, w)| w * p[3 * i + 2])
            .sum::<f64>()
            / sum_weight
    };
    let image_coherence = [mean_coherence(&before), mean_coherence(&after)];
    let joint_before=phasecal::coherence(&events,&before,&[0.;16]);let joint_after=phasecal::coherence(&events,&after,&phase);
    let core_mean=|p:&[f64]|core_weights.iter().enumerate().map(|(i,w)|w*p[i]).sum::<f64>()/core_snr;
    let core_unweighted=|p:&[f64]|calibration_mask.iter().enumerate().filter(|(_,m)|**m).map(|(i,_)|p[i]).sum::<f64>()/core_count as f64;
    let core_coherence=[core_mean(&joint_before),core_mean(&joint_after)];let core_plain=[core_unweighted(&joint_before),core_unweighted(&joint_after)];
    let steering_ok=after_center[0].asin().to_degrees().hypot(after_center[1].asin().to_degrees())<=0.15;
    let acceptable=phasecal::acceptable(after_center,core_plain,costs);
    let pattern=calibration::BeamPattern::load(&args.beam_pattern)?;
    let outline_before=pattern.core_outline(selection_center,-6.);let outline_after=pattern.core_outline([0.,0.],-6.);
    let tmp = dest.join("positions.partial.h5");
    let h = hdf5::File::create(&tmp)?;
    let catalogue_path = chosen.folder.join("kep_collect.h5");
    if catalogue_path.is_file() {
        let catalogue = hdf5::File::open(catalogue_path)?;
        io::calibration_exclusions(&catalogue, &h)?;
    }
    let sample_dates: Vec<String> = events.iter().map(|e| e.name[..8].to_owned()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    if !sample_dates.is_empty() {
        io::text_data(&h, "sample_dates", &sample_dates)?;
        let counts: Vec<_> = sample_dates.iter().map(|date| events.iter().filter(|e| e.name.starts_with(date)).count() as u64).collect();
        io::data(&h, "accepted_events_per_date", &counts, &[counts.len()])?;
    }
    io::text_attr(&h,"method","anemone precision; hexagon branch selection among anemone-compatible directions; peak-SNR pulse anchor; forward/backward temporal continuity")?;
    io::text_attr(
        &h,
        "calibration",
        if args.fit_channel_phases {
            "nine receiver phase offsets, sole reference C; initial connected -6 dB main-lobe mask, permanently exclude pulses moving beyond 4 degree guard; same final mask for before/after comparison; equal total phase-fit weight per meteor, SNR relative within meteor; MAD-scaled Huber residual weights; pulse-count-based robust zenith constraint; edge points excluded"
        } else {
            "pointing-gradient only"
        },
    )?;
    if args.fit_channel_phases {
        io::scalar(&h, "phase_reference_channel", &3_i32)?;
        io::data(&h,"calibration_main_lobe_mask",&calibration_mask,&[np])?;
        if let Some(mask) = initial_core { io::data(&h, "initial_main_lobe_mask", &mask, &[np])?; }
        io::scalar(&h,"main_lobe_gain_cutoff_db",&-6_f64)?;
        io::scalar(&h,"calibration_accepted",&acceptable)?;
        io::scalar(&h,"steering_ok",&steering_ok)?;
        io::text_attr(&h,"acceptance_rule","main-lobe center within 0.15 degrees of zenith AND no decrease of same-mask arithmetic mean coherence >1e-6 AND no increase of same-mask equal-meteor phase residual cost")?;
        io::data(&h,"calibration_equal_meteor_pulse_weight",&phasecal::measurement_weights(&events,&calibration_mask),&[np])?;
        if let Some(w)=robust_weights{io::data(&h,"calibration_baseline_robust_weight",&w.iter().map(|w|*w as f32).collect::<Vec<_>>(),&[np,events[0].pairs.len()])?;}
    }
    io::data(&h,"mean_main_lobe_coherence_snr_weighted_before_after",&core_coherence,&[2])?;
    io::data(&h,"mean_main_lobe_coherence_unweighted_before_after",&core_plain,&[2])?;
    io::text_attr(&h,"main_lobe_coherence_definition","per-pulse modulus of mean unit cross-visibility across all stored baselines, including C-to-hex; same fixed main-lobe sample for before/after; both arithmetic and linear-SNR-weighted means stored")?;
    io::data(&h,"joint_coherence_before",&joint_before,&[np])?;io::data(&h,"joint_coherence_after",&joint_after,&[np])?;
    io::scalar(&h,"calibration_pulses",&(core_count as u64))?;
    if let Some(c) = costs {
        io::data(&h, "complex_phase_cost_before_after", &c, &[2])?;
        io::data(
            &h,
            "mean_phase_cosine_before_after",
            &c.map(|v| 1. - 0.5 * v),
            &[2],
        )?;
        io::data(
            &h,
            "phase_iteration_history",
            &phase_history,
            &[args.iterations, 17],
        )?;
    }
    io::data(
        &h,
        "mean_anemone_imaging_coherence_before_after",
        &image_coherence,
        &[2],
    )?;
    io::text_data(
        &h,
        "observation_days",
        &sample_dates,
    )?;
    io::text_attr(
        &h,
        "source_commit",
        option_env!("MAARSY_SOURCE_COMMIT").unwrap_or("unrecorded"),
    )?;
    io::text_attr(&h,"axis_convention","physical ENU direction cosines are minus internal l,m; correction is applied to cross-phases before re-imaging")?;
    io::data(&h, "before", &before, &[np, 3])?;
    io::data(&h, "after", &after, &[np, 3])?;
    io::data(&h, "snr_linear", &weights, &[np])?;
    io::scalar(&h, "search_extent_per_axis_deg", &args.extent_deg)?;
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
    let bins = 2 * (args.extent_deg / 0.1).floor() as usize + 1;
    let limit = args.extent_deg;
    let edges: Vec<_> = (0..=bins)
        .map(|i| -limit + 2. * limit * i as f64 / bins as f64)
        .collect();
    let histogram = |p: &[f64]| {
        let mut hist = vec![0_u64; bins * bins];
        for i in 0..weights.len() {
            let x_angle = (-p[3 * i]).asin().to_degrees();
            let y_angle = (-p[3 * i + 1]).asin().to_degrees();
            if !x_angle.is_finite()
                || !y_angle.is_finite()
                || x_angle.abs() > limit + 1e-9
                || y_angle.abs() > limit + 1e-9
            {
                continue;
            }
            // As in a standard histogram, the last bin includes the upper edge.
            let x = (((x_angle + limit) / (2. * limit) * bins as f64).floor() as isize)
                .clamp(0, bins as isize - 1);
            let y = (((y_angle + limit) / (2. * limit) * bins as f64).floor() as isize)
                .clamp(0, bins as isize - 1);
            if x >= 0 && y >= 0 && x < bins as isize && y < bins as isize {
                hist[y as usize * bins + x as usize] += 1;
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
    let period_label = if sample_dates.len() > 2 {
        let d = &sample_dates[0];
        format!("{}-{}: {}", &d[..4], &d[4..6], sample_dates.iter().map(|day| day[6..].to_string()).collect::<Vec<_>>().join(", "))
    } else if sample_dates.len() == 2 {
        let d = &sample_dates[0];
        format!(
            "{}-{}-{}/{}",
            &d[..4],
            &d[4..6],
            &d[6..],
            &sample_dates[1][6..]
        )
    } else {
        let d = &job.day;
        format!("{}-{}-{}", &d[..4], &d[4..6], &d[6..])
    };
    let spec = json!({"kind":"pointing","calibration_accepted":acceptable,"calibration_pulses":core_count,"main_lobe_coherence":core_coherence,"main_lobe_coherence_unweighted":core_plain,"main_lobe_outline_before":outline_before,"main_lobe_outline_after":outline_after,"period_label":period_label,"independent_channel_phases":args.fit_channel_phases,"histogram_quantity":"pulse_count","day":job.day,"events":events.len(),"pulses":np,"extent_deg":limit,"edges":edges,"hist_before":hb,"hist_after":ha,"phase_deg":phase.map(f64::to_degrees),"pointing_correction_deg":correction,"residual_center_deg":after_center.map(|v|(-v).asin().to_degrees())});
    std::fs::write(
        dest.join("plot_spec.json"),
        serde_json::to_vec_pretty(&spec)?,
    )?;
    let result = json!({"day":job.day,"events":events.len(),"pulses":np,"calibration_pulses":core_count,"mean_main_lobe_coherence_before_after":core_coherence,"unweighted_main_lobe_coherence_before_after":core_plain,"steering_ok":steering_ok,"calibration_accepted":acceptable,"phase_cost_before_after":costs,"mean_phase_cosine_before_after":costs.map(|c|c.map(|v|1.-v/2.)),"mean_imaging_coherence_before_after":image_coherence,"branch_changes_after_recalibration":branch_changes,"pointing_correction_deg":correction,"residual_center_deg":after_center.map(|v|(-v).asin().to_degrees()),"seconds":start.elapsed().as_secs_f64(),"rank":rank,"status":"complete"});
    std::fs::write(
        dest.join("complete.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    Ok(result)
}
fn main() -> Result<()> {
    hdf5::silence_errors(true);
    let args = Args::parse();
    ensure!(
        args.day.is_some() || !args.days.is_empty() || args.sidecar.is_some() || args.monthly || args.job_manifest.is_some(),
        "choose --day or --sidecar; a monthly run requires explicit --monthly"
    );
    ensure!(
        !(args.fit_channel_phases && args.monthly),
        "independent phase calibration is limited to single-day review tests for now"
    );
    let universe = mpi::initialize().context("MPI init")?;
    let world = universe.world();
    std::fs::create_dir_all(&args.output)?;
    let mut bytes = Vec::new();
    if world.rank() == 0 {
        let jobs = if let Some(path) = &args.job_manifest {
            let h = hdf5::File::open(path)?;
            let dates = io::strings(&h.dataset("days")?)?;
            let offsets = h.dataset("day_offset")?.read_raw::<u64>()?;
            offsets.windows(2).map(|offset| {
                let selected = &dates[offset[0] as usize..offset[1] as usize];
                io::Job { mode: "phasecal-selected-days".into(), day: selected.join("_"), folder: args.root.join(&selected[0][..4]).join(&selected[0][4..6]), names: vec![] }
            }).collect()
        } else if let Some(path) = &args.sidecar {
            let events = io::calibration_sidecar(path)?;
            ensure!(!events.is_empty(), "empty sidecar");
            let day = events[0].name[..8].to_string();
            ensure!(
                events.iter().all(|e| e.name.starts_with(&day)),
                "sidecar must contain one day"
            );
            vec![io::Job {
                mode: "phasecal".into(),
                day,
                folder: path.parent().unwrap().into(),
                names: events.iter().map(|e| e.name.clone()).collect(),
            }]
        } else if !args.days.is_empty() {
            let days = io::day_jobs(&args.root, &args.days, 0)?;
            ensure!(
                days.iter().all(|j| j.folder == days[0].folder),
                "combined calibration requires dates in the same month"
            );
            vec![io::Job {
                mode: "phasecal-selected-days".into(),
                day: args.days.join("_"),
                folder: days[0].folder.clone(),
                names: days.into_iter().flat_map(|j| j.names).collect(),
            }]
        } else if let Some(d) = &args.day {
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
        let result = (|| -> Result<serde_json::Value> {
            let mut selected = job.clone();
            if args.job_manifest.is_some() {
                let ready = args.root.join(format!("{}.ready", &job.day[..6]));
                let began = Instant::now();
                while args.wait_for_input && !ready.is_file() {
                    ensure!(!args.root.join(format!("{}.failed", &job.day[..6])).is_file(), "raw processing failed for this month");
                    ensure!(began.elapsed().as_secs() < 14 * 86400, "input delivery timed out");
                    std::thread::sleep(std::time::Duration::from_secs(10));
                }
                let dates: Vec<_> = job.day.split('_').map(str::to_owned).collect();
                selected.names = io::day_jobs(&args.root, &dates, 0)?.into_iter().flat_map(|j| j.names).collect();
            }
            let value = day(&args, &selected, world.rank(), world.size())?;
            if let Some(root) = &args.publish_calibration_root {
                let month_file = root.join(&job.day[..4]).join(&job.day[4..6]).join("phase_calibration.h5");
                if !month_file.is_file() {
                    let executable = std::env::current_exe()?.with_file_name("maarsy_publish_calibration");
                    let status = std::process::Command::new(executable).arg("--input").arg(args.output.join(&job.day).join("positions.h5")).arg("--root").arg(root).status()?;
                    ensure!(status.success(), "monthly calibration was not published");
                }
            }
            Ok(value)
        })();
        match result {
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
    if args.wait_for_input {
        while !jobs.iter().all(|j| args.output.join(&j.day).join("complete.json").is_file() || args.output.join(format!("{}.error.txt", j.day)).is_file()) {
            std::thread::sleep(std::time::Duration::from_secs(10));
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
