//! Per-year Geminid plots from existing catalogue fits, with one fixed correction.
#[cfg(feature = "pipeline")]
#[path = "support/geminid_window.rs"]
mod geminid_window;
#[cfg(feature = "pipeline")]
#[path = "support/receiver_offset.rs"]
mod receiver_offset;
#[cfg(feature = "pipeline")]
mod app {
    use super::{
        geminid_window::MovingShower,
        receiver_offset::{axes, corrected},
    };
    use anyhow::{ensure, Context, Result};
    use clap::Parser;
    use maarsy_native::study::{io, radiant::Frames};
    use mpi::traits::*;
    use serde_json::json;
    use std::{collections::HashSet, path::PathBuf};
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        reference: PathBuf,
        #[arg(long)]
        eop: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 2016)]
        first_year: u32,
        #[arg(long, default_value_t = 2024)]
        last_year: u32,
        #[arg(long, default_value_t = 0.5)]
        east_deg: f64,
        #[arg(long,default_value_t=-0.3,allow_hyphen_values=true)]
        north_deg: f64,
    }
    fn year(
        a: &Args,
        year: u32,
        frames: &Frames,
        reference: &MovingShower,
    ) -> Result<serde_json::Value> {
        let out = a.output.join(year.to_string());
        std::fs::create_dir_all(&out)?;
        let path = a.root.join(format!("{year}/12/std_kep_collect.h5"));
        if !path.is_file() {
            return Ok(json!({"year":year,"events":0,"status":"missing_catalogue"}));
        }
        let h = hdf5::File::open(&path)?;
        let fnames = io::strings(&h.dataset("fn")?)?;
        let epochs = h.dataset("t0")?.read_raw::<f64>()?;
        let x = h.dataset("msis_xhat")?.read_raw::<f64>()?;
        ensure!(
            x.len() == 7 * fnames.len() && epochs.len() == fnames.len(),
            "catalogue shape mismatch"
        );
        let mut names = Vec::new();
        let mut times = Vec::new();
        let mut elevation = Vec::new();
        let mut before = Vec::new();
        let mut after = Vec::new();
        let mut states = Vec::new();
        let mut invalid = 0;
        let mut seen = HashSet::new();
        let first = reference.table[0];
        let last = reference.table[reference.table.len() - 5];
        for i in 0..fnames.len() {
            let name = std::path::Path::new(&fnames[i])
                .file_name()
                .context("missing basename")?
                .to_string_lossy()
                .into_owned();
            if !name.starts_with(&format!("{year}12")) || !seen.insert(name.clone()) {
                continue;
            }
            let state = &x[7 * i..7 * i + 7];
            let r = match frames.radiant(state, epochs[i]) {
                Ok(r) => r,
                Err(_) => {
                    invalid += 1;
                    continue;
                }
            };
            if r[5] < first || r[5] > last || !reference.member(&r, 5., 30000., 40000.)? {
                continue;
            }
            let adjusted = corrected(state, a.east_deg, a.north_deg)?;
            let new = frames.radiant(&adjusted, epochs[i])?;
            let speed = state[3..6].iter().map(|v| v * v).sum::<f64>().sqrt();
            names.push(name);
            times.push(epochs[i]);
            elevation.push((-state[5] / speed).clamp(-1., 1.).asin().to_degrees());
            before.extend(r);
            after.extend(new);
            states.extend(adjusted);
        }
        let n = names.len();
        if n == 0 {
            return Ok(
                json!({"year":year,"events":0,"status":"no_selected_geminids","invalid_states":invalid}),
            );
        }
        let f = hdf5::File::create(out.join("receiver_corrected_radiants.h5"))?;
        io::text_data(&f, "event_name", &names)?;
        io::data(&f, "epoch_utc_unix", &times, &[n])?;
        io::data(&f, "apparent_radiant_elevation_deg", &elevation, &[n])?;
        io::data(&f, "baseline_radiant", &before, &[n, 6])?;
        io::data(&f, "corrected_radiant", &after, &[n, 6])?;
        io::data(&f, "corrected_enu_state", &states, &[n, 7])?;
        io::data(
            &f,
            "fixed_east_north_offset_deg",
            &[a.east_deg, a.north_deg],
            &[2],
        )?;
        io::text_attr(&f, "source_catalogue", &path.to_string_lossy())?;
        io::text_attr(&f,"method","Archived accepted trajectory states, not newly recalibrated/re-imaged GCRS entry fits. Recompute celestial radiants with IERS orientation and Earth incoming asymptote. Fixed pre-correction GMN moving-radiant selection: 5-degree cone and 30..40 km/s. All matching events retained regardless of uncertainty. Apply fixed receiver direction-cosine correction and its exact derivative to each saved ENU state, then recompute radiant. No optimization, re-imaging or trajectory refitting. Transmit beam unchanged.")?;
        let spec = json!({"kind":"fixed_receiver_correction","year":year,"events":n,"baseline_label":"Archived calibration","sample_definition":"All archived Geminid members; no uncertainty cut","predictor":elevation,"cases":[{"case":"zero","offset_deg":[0.,0.],"axes":axes(&elevation,&before)},{"case":"beta_minimum","offset_deg":[a.east_deg,a.north_deg],"axes":axes(&elevation,&after)}]});
        std::fs::write(
            out.join("plot_spec.json"),
            serde_json::to_vec_pretty(&spec)?,
        )?;
        Ok(
            json!({"year":year,"events":n,"status":"ready","invalid_states":invalid,"offset_deg":[a.east_deg,a.north_deg]}),
        )
    }
    pub fn run() -> Result<()> {
        let a = Args::parse();
        ensure!(a.first_year <= a.last_year, "invalid year range");
        let universe = mpi::initialize().context("MPI init")?;
        let world = universe.world();
        std::fs::create_dir_all(&a.output)?;
        let frames = Frames::load(&a.eop)?;
        let reference = MovingShower::load(&a.reference)?;
        for y in (a.first_year..=a.last_year)
            .skip(world.rank() as usize)
            .step_by(world.size() as usize)
        {
            let report = match year(&a, y, &frames, &reference) {
                Ok(r) => r,
                Err(e) => json!({"year":y,"status":"error","error":format!("{e:#}")}),
            };
            println!("{report}");
            std::fs::write(
                a.output.join(format!("{y}.json")),
                serde_json::to_vec_pretty(&report)?,
            )?;
        }
        world.barrier();
        if world.rank() == 0 {
            let reports: Vec<serde_json::Value> = (a.first_year..=a.last_year)
                .map(|y| {
                    Ok(serde_json::from_slice(&std::fs::read(
                        a.output.join(format!("{y}.json")),
                    )?)?)
                })
                .collect::<Result<_>>()?;
            std::fs::write(
                a.output.join("years.json"),
                serde_json::to_vec_pretty(&reports)?,
            )?;
            let mut specs = Vec::new();
            let mut low = f64::INFINITY;
            let mut high = f64::NEG_INFINITY;
            for r in &reports {
                if r["status"] != "ready" {
                    continue;
                }
                let path = a
                    .output
                    .join(r["year"].as_u64().unwrap().to_string())
                    .join("plot_spec.json");
                let spec: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
                for case in spec["cases"].as_array().unwrap() {
                    for v in case["axes"][1]["raw"].as_array().unwrap() {
                        let v = v.as_f64().unwrap();
                        low = low.min(v);
                        high = high.max(v);
                    }
                }
                specs.push((path, spec));
            }
            let pad = (high - low) * 0.08;
            for (path, mut spec) in specs {
                spec["latitude_ylim_deg"] = json!([low - pad, high + pad]);
                std::fs::write(path, serde_json::to_vec_pretty(&spec)?)?;
            }
            ensure!(
                !reports.iter().any(|r| r["status"] == "error"),
                "one or more years failed"
            );
        }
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
