//! Paired monthly-calibrated native GCRS fits for the multi-year shower study.
#[cfg(feature = "pipeline")]
mod app {
    use anyhow::{ensure, Context, Result};
    use clap::Parser;
    use maarsy_native::study::{
        alias,
        atmosphere::Atmosphere,
        fitting,
        io::{self, monthly_calibration::MonthlyCalibration},
        radiant::Frames,
    };
    use mpi::traits::*;
    use serde::{Deserialize, Serialize};
    use std::path::PathBuf;
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        root: PathBuf,
        #[arg(long,num_args=1..)]
        inventory: Vec<PathBuf>,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        export_file_list: Option<PathBuf>,
        #[arg(long)]
        audit: bool,
        #[arg(long, default_value_t = 0)]
        maximum_per_inventory: usize,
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
        #[arg(long, default_value_t = 2)]
        max_starts: usize,
    }
    #[derive(Serialize, Deserialize)]
    struct Job {
        key: String,
        name: String,
        epoch: f64,
        sigma: [f64; 2],
    }
    fn jobs(a: &Args) -> Result<Vec<Job>> {
        let mut jobs = Vec::new();
        for path in &a.inventory {
            let h = hdf5::File::open(path)?;
            let names = io::strings(&h.dataset("event_name")?)?;
            let r = h.dataset("legacy_state_screen")?.read_raw::<f64>()?;
            ensure!(r.len() == 12 * names.len(), "inventory dimensions");
            let mut ids: Vec<_> = (0..names.len())
                .filter(|i| {
                    r[12 * i + 10].is_finite() && r[12 * i + 10] > 0. && r[12 * i + 10] < 0.5
                })
                .collect();
            if a.maximum_per_inventory > 0 && ids.len() > a.maximum_per_inventory {
                ensure!(a.maximum_per_inventory >= 2, "pilot needs >=2 events");
                ids = (0..a.maximum_per_inventory)
                    .map(|i| ids[i * (ids.len() - 1) / (a.maximum_per_inventory - 1)])
                    .collect();
            }
            for i in ids {
                jobs.push(Job {
                    key: path.file_stem().unwrap().to_string_lossy().into_owned(),
                    name: names[i].clone(),
                    epoch: r[12 * i],
                    sigma: [r[12 * i + 8], r[12 * i + 9]],
                });
            }
        }
        Ok(jobs)
    }
    pub fn run() -> Result<()> {
        let a = Args::parse();
        std::fs::create_dir_all(&a.output)?;
        if a.audit {
            let mut missing = 0;
            let mut nonconverged = 0;
            let mut invalid = 0;
            let jobs = jobs(&a)?;
            for j in &jobs {
                let path = a.output.join(&j.key).join(&j.name);
                if !path.is_file() {
                    missing += 1;
                    continue;
                }
                let h = hdf5::File::open(path)?;
                for case in ["original_gcrs", "calibrated_gcrs"] {
                    let g = h.group(case)?;
                    if !g.dataset("converged")?.read_scalar::<bool>()? {
                        nonconverged += 1;
                    }
                    if !g
                        .dataset("radiant")?
                        .read_raw::<f64>()?
                        .iter()
                        .all(|v| v.is_finite())
                    {
                        invalid += 1;
                    }
                }
            }
            println!("{} expected events: {missing} missing, {nonconverged} nonconverged fits, {invalid} nonfinite radiants",jobs.len());
            ensure!(
                missing == 0 && nonconverged == 0 && invalid == 0,
                "paired-fit audit failed"
            );
            return Ok(());
        }
        if let Some(dest) = &a.export_file_list {
            let jobs = jobs(&a)?;
            let mut files = Vec::new();
            for j in &jobs {
                files.push(format!("{}/{}/{}", &j.name[..4], &j.name[4..6], j.name));
                files.push(format!(
                    "{}/{}/phase_calibration.h5",
                    &j.name[..4],
                    &j.name[4..6]
                ));
            }
            files.sort();
            files.dedup();
            std::fs::write(dest, files.join("\n") + "\n")?;
            println!(
                "{} candidate events, {} source/calibration files",
                jobs.len(),
                files.len()
            );
            return Ok(());
        }
        let u = mpi::initialize().context("MPI init")?;
        let w = u.world();
        let mut bytes = if w.rank() == 0 {
            serde_json::to_vec(&jobs(&a)?)?
        } else {
            vec![]
        };
        let mut len = bytes.len() as u64;
        w.process_at_rank(0).broadcast_into(&mut len);
        bytes.resize(len as usize, 0);
        w.process_at_rank(0).broadcast_into(bytes.as_mut_slice());
        let jobs: Vec<Job> = serde_json::from_slice(&bytes)?;
        let frames = Frames::load(a.eop.as_deref().context("--eop required")?)?;
        let atmosphere = Atmosphere::load(
            a.msis_library
                .as_deref()
                .context("--msis-library required")?,
            a.msis_parameters
                .as_deref()
                .context("--msis-parameters required")?,
            a.weather.as_deref().context("--weather required")?,
            true,
        )?;
        let coeff = hdf5::File::open(
            a.height_model
                .as_deref()
                .context("--height-model required")?,
        )?
        .dataset("xhat")?
        .read_raw::<f64>()?;
        if w.rank() == 0 {
            println!(
                "{} fixed candidates on {} native Rust MPI ranks",
                jobs.len(),
                w.size()
            );
        }
        let mut errors = 0u64;
        for j in jobs
            .iter()
            .skip(w.rank() as usize)
            .step_by(w.size() as usize)
        {
            let folder = a.output.join(&j.key);
            std::fs::create_dir_all(&folder)?;
            let dest = folder.join(&j.name);
            if dest.is_file() {
                continue;
            }
            let result = (|| -> Result<()> {
                let job = io::Job {
                    mode: "shower-elevation-paired-gcrs".into(),
                    day: j.name[..8].into(),
                    folder: a.root.join(&j.name[..4]).join(&j.name[4..6]),
                    names: vec![j.name.clone()],
                };
                let (events, read_errors) = io::read_events(&job);
                ensure!(
                    events.len() == 1 && read_errors.is_empty(),
                    "unreadable accepted source: {read_errors:?}"
                );
                let e = &events[0];
                ensure!(
                    (e.epoch - j.epoch).abs() < 0.01,
                    "source epoch differs from inventory"
                );
                let cal = MonthlyCalibration::load(&a.root, &j.name[..8], e.epoch)?;
                let (before, anchor) = alias::image_with_extent(&events, &[0.; 16], 10.)?;
                let (after, _) = alias::image_with_extent(&events, &cal.correction_rad, 10.)?;
                let tmp = dest.with_extension(format!("rank{}.partial.h5", w.rank()));
                let h = hdf5::File::create(&tmp)?;
                io::scalar(&h, "epoch_utc_unix", &e.epoch)?;
                io::data(&h, "legacy_sigma_longitude_latitude_deg", &j.sigma, &[2])?;
                io::data(&h, "pulse_time_s", &e.time, &[e.time.len()])?;
                io::data(&h, "pulse_fit_mask", &e.fit_keep, &[e.fit_keep.len()])?;
                io::data(&h, "range_m", &e.range, &[e.range.len()])?;
                io::data(&h, "doppler_phase_rad", &e.doppler, &[e.doppler.len()])?;
                io::data(&h, "snr_linear", &e.snr, &[e.snr.len()])?;
                io::scalar(&h, "range_gate_m", &e.range_gate)?;
                io::scalar(&h, "minimum_range_m", &e.minimum_range)?;
                io::scalar(&h, "peak_snr_anchor_index", &(anchor[0] as u64))?;
                io::data(&h, "height_coefficients", &coeff, &[coeff.len()])?;
                cal.write_provenance(&h)?;
                for (case, directions) in [("original_gcrs", &before), ("calibrated_gcrs", &after)]
                {
                    let fit = fitting::fit_gcrs(
                        e,
                        directions,
                        &coeff,
                        &atmosphere,
                        a.max_starts,
                        &frames,
                    )?;
                    let group = h.create_group(case)?;
                    fitting::write(&group, &fit)?;
                    let radiant = frames.radiant(&fit.result[..7], e.epoch)?;
                    io::data(&group, "radiant", &radiant, &[6])?;
                    let speed = fit.result[3..6].iter().map(|v| v * v).sum::<f64>().sqrt();
                    io::scalar(&group, "ground_speed_km_s", &(speed / 1000.))?;
                    io::scalar(
                        &group,
                        "apparent_radiant_elevation_deg",
                        &(-fit.result[5] / speed).clamp(-1., 1.).asin().to_degrees(),
                    )?;
                    let los: Vec<_> = directions
                        .chunks_exact(3)
                        .flat_map(|p| [-p[0], -p[1], (1. - p[0] * p[0] - p[1] * p[1]).sqrt()])
                        .collect();
                    io::data(&group, "unit_los_enu", &los, &[e.time.len(), 3])?;
                }
                io::text_attr(&h,"sample_definition","Broad nominal 15-degree shower resource screen, then legacy max(longitude sigma,latitude sigma)<0.5 degree. Same source events and original pulse masks before/after calibration. Final moving-reference shower membership must be evaluated after these fits, on original GCRS radiants, before steering inference.")?;
                io::text_attr(&h, "source_event", &e.path.to_string_lossy())?;
                io::text_attr(
                    &h,
                    "source_commit",
                    option_env!("MAARSY_SOURCE_COMMIT").unwrap_or("unrecorded"),
                )?;
                h.flush()?;
                drop(h);
                std::fs::rename(tmp, dest)?;
                Ok(())
            })();
            if let Err(e) = result {
                errors += 1;
                std::fs::write(
                    folder.join(format!("{}.error.txt", j.name)),
                    format!("{e:#}"),
                )?;
            }
        }
        let mut total = 0u64;
        w.all_reduce_into(&errors, &mut total, mpi::collective::SystemOperation::sum());
        if w.rank() == 0 {
            println!(
                "Paired refits finished: {} attempted, {total} failures",
                jobs.len()
            );
        }
        ensure!(total == 0, "{total} event failures; inspect sidecars");
        Ok(())
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    app::run()
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    panic!("enable pipeline")
}
