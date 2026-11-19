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
        receiver_offset::{axes, corrected, median},
    };
    use anyhow::{ensure, Context, Result};
    use clap::Parser;
    use maarsy_native::study::{
        gcrs::Geometry, io, radiant::Frames, sensitivity::radiant_from_gcrs,
    };
    use mpi::traits::*;
    use nalgebra::Matrix3;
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
        /// Search existing states only; no measurement processing or trajectory fitting.
        #[arg(long)]
        optimize: bool,
        #[arg(long, default_value_t = 1.)]
        search_radius_deg: f64,
        #[arg(long)]
        only_year: Option<u32>,
        #[arg(long)]
        pool: bool,
    }
    struct Sample {
        names: Vec<String>,
        times: Vec<f64>,
        elevation: Vec<f64>,
        before: Vec<f64>,
        original_states: Vec<f64>,
        quality: Vec<f64>,
        invalid: usize,
    }
    fn objective(beta: &[f64], groups: &[Vec<usize>]) -> f64 {
        let medians: Vec<_> = groups
            .iter()
            .map(|g| median(&g.iter().map(|i| beta[*i]).collect::<Vec<_>>()))
            .collect();
        let mean = medians.iter().sum::<f64>() / medians.len() as f64;
        (medians.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / medians.len() as f64).sqrt()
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
        let slon = h.dataset("slon_std")?.read_raw::<f64>()?;
        let slat = h.dataset("slat_std")?.read_raw::<f64>()?;
        ensure!(
            x.len() == 7 * fnames.len()
                && epochs.len() == fnames.len()
                && slon.len() == fnames.len()
                && slat.len() == fnames.len(),
            "catalogue shape mismatch"
        );
        let mut names = Vec::new();
        let mut times = Vec::new();
        let mut elevation = Vec::new();
        let mut before = Vec::new();
        let mut original_states = Vec::new();
        let mut quality = Vec::new();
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
            let speed = state[3..6].iter().map(|v| v * v).sum::<f64>().sqrt();
            names.push(name);
            times.push(epochs[i]);
            elevation.push((-state[5] / speed).clamp(-1., 1.).asin().to_degrees());
            before.extend(r);
            original_states.extend_from_slice(state);
            quality.push(
                if slon[i].is_finite() && slat[i].is_finite() && slon[i] > 0. && slat[i] > 0. {
                    slon[i].max(slat[i])
                } else {
                    f64::NAN
                },
            );
        }
        finish(
            a,
            year,
            &path,
            &out,
            Sample {
                names,
                times,
                elevation,
                before,
                original_states,
                quality,
                invalid,
            },
            frames,
        )
    }
    fn finish(
        a: &Args,
        year: u32,
        path: &PathBuf,
        out: &PathBuf,
        sample: Sample,
        frames: &Frames,
    ) -> Result<serde_json::Value> {
        let Sample {
            names,
            times,
            elevation,
            before,
            original_states,
            quality,
            invalid,
        } = sample;
        let mut after = Vec::new();
        let mut states = Vec::new();
        let n = names.len();
        if n == 0 {
            return Ok(
                json!({"year":year,"events":0,"status":"no_selected_geminids","invalid_states":invalid}),
            );
        }
        let mut east = a.east_deg;
        let mut north = a.north_deg;
        let mut grid = Vec::new();
        let mut used = vec![false; n];
        let mut zero_rms = f64::NAN;
        let mut best_rms = f64::NAN;
        if a.optimize {
            let ids: Vec<_> = (0..n).filter(|i| quality[*i] < 0.5).collect();
            let groups: Vec<Vec<usize>> = (0..9)
                .map(|b| {
                    (0..ids.len())
                        .filter(|j| {
                            elevation[ids[*j]] >= b as f64 * 10.
                                && elevation[ids[*j]] < (b + 1) as f64 * 10.
                        })
                        .collect::<Vec<_>>()
                })
                .filter(|g| g.len() >= 5)
                .collect();
            ensure!(
                ids.len() >= 20 && groups.len() >= 3,
                "too few well-constrained Geminids/elevation bins to determine yearly offset"
            );
            for g in &groups {
                for j in g {
                    used[ids[*j]] = true;
                }
            }
            let geometries: Vec<_> = ids
                .iter()
                .map(|i| Geometry::new(frames, times[*i], 0.1))
                .collect::<Result<_>>()?;
            let ecl = sofars::coords::ecm06(2451545., 0.);
            let ecl = Matrix3::from_fn(|i, j| ecl[i][j]);
            for (i, g) in ids.iter().zip(&geometries) {
                let r = radiant_from_gcrs(
                    &g.state(&original_states[7 * i..7 * i + 7]),
                    &ecl,
                    before[6 * i + 5],
                )?;
                ensure!(
                    (r[4] - before[6 * i + 4]).abs() < 1e-6,
                    "independent radiant-conversion check failed"
                );
            }
            let mut best = f64::INFINITY;
            let steps = (a.search_radius_deg / 0.05).round() as i32;
            for iy in -steps..=steps {
                for ix in -steps..=steps {
                    let e = ix as f64 * 0.05;
                    let nn = iy as f64 * 0.05;
                    if e.to_radians().sin().hypot(nn.to_radians().sin())
                        > a.search_radius_deg.to_radians().sin() + 1e-12
                    {
                        continue;
                    }
                    let beta: Vec<_> = ids
                        .iter()
                        .zip(&geometries)
                        .map(|(i, g)| {
                            let state = corrected(&original_states[7 * i..7 * i + 7], e, nn)?;
                            Ok(radiant_from_gcrs(&g.state(&state), &ecl, before[6 * i + 5])?[4])
                        })
                        .collect::<Result<_>>()?;
                    let score = objective(&beta, &groups);
                    grid.extend([e, nn, score]);
                    if ix == 0 && iy == 0 {
                        zero_rms = score;
                    }
                    if score < best {
                        best = score;
                        east = e;
                        north = nn;
                    }
                }
            }
            best_rms = best;
        }
        for i in 0..n {
            let adjusted = corrected(&original_states[7 * i..7 * i + 7], east, north)?;
            after.extend(frames.radiant(&adjusted, times[i])?);
            states.extend(adjusted);
        }
        let f = hdf5::File::create(out.join("receiver_corrected_radiants.h5"))?;
        io::text_data(&f, "event_name", &names)?;
        io::data(&f, "epoch_utc_unix", &times, &[n])?;
        io::data(&f, "apparent_radiant_elevation_deg", &elevation, &[n])?;
        io::data(&f, "baseline_radiant", &before, &[n, 6])?;
        io::data(&f, "corrected_radiant", &after, &[n, 6])?;
        io::data(&f, "corrected_enu_state", &states, &[n, 7])?;
        io::data(&f, "fixed_east_north_offset_deg", &[east, north], &[2])?;
        io::text_attr(&f, "source_catalogue", &path.to_string_lossy())?;
        io::data(&f, "reference_max_sigma_deg", &quality, &[n])?;
        io::data(&f, "used_to_estimate_offset", &used, &[n])?;
        if a.optimize {
            io::scalar(&f, "search_radius_deg", &a.search_radius_deg)?;
            io::data(
                &f,
                "east_north_latitude_bin_rms_grid",
                &grid,
                &[grid.len() / 3, 3],
            )?;
        }
        io::text_attr(&f,"method","Existing accepted archived trajectory states; no raw-data processing, re-imaging or trajectory refitting. GMN moving-radiant membership and 30..40 km/s selection fixed before correction. Optional yearly offset search uses only max(reference sigma_longitude,sigma_latitude)<0.5 degrees; equal-weight 10-degree elevation-bin latitude medians, >=5 meteors per bin. Exact corrected-state geocentric radiants at every trial, 0.05-degree grid within the specified cone. Adopted correction and its exact derivative applied to ALL selected Geminids regardless of uncertainty. Transmit beam unchanged.")?;
        let spec = json!({"kind":"fixed_receiver_correction","year":if year==0{None}else{Some(year)},"dataset_label":if year==0{"All years"}else{""},"events":n,"baseline_label":"Archived calibration","sample_definition":"All archived Geminid members; no uncertainty cut in displayed sample","calibration_events":used.iter().filter(|v|**v).count(),"offset_optimized":a.optimize,"predictor":elevation,"cases":[{"case":"zero","offset_deg":[0.,0.],"axes":axes(&elevation,&before)},{"case":"beta_minimum","offset_deg":[east,north],"axes":axes(&elevation,&after)}]});
        std::fs::write(
            out.join("plot_spec.json"),
            serde_json::to_vec_pretty(&spec)?,
        )?;
        Ok(
            json!({"year":year,"events":n,"status":"ready","invalid_states":invalid,"offset_deg":[east,north],"calibration_events":used.iter().filter(|v|**v).count(),"calibration_latitude_rms_before_after_deg":[zero_rms,best_rms],"search_radius_deg":a.search_radius_deg,"search_boundary":east.hypot(north)>a.search_radius_deg-0.025}),
        )
    }
    fn pooled(a: &Args, frames: &Frames) -> Result<()> {
        let reports: Vec<serde_json::Value> =
            serde_json::from_slice(&std::fs::read(a.output.join("years.json"))?)?;
        let mut sample = Sample {
            names: Vec::new(),
            times: Vec::new(),
            elevation: Vec::new(),
            before: Vec::new(),
            original_states: Vec::new(),
            quality: Vec::new(),
            invalid: 0,
        };
        let mut seen = HashSet::new();
        let mut max_error = 0_f64;
        let mut years = Vec::new();
        for report in reports {
            if report["status"] != "ready" {
                continue;
            }
            let year = report["year"].as_u64().context("year missing")?;
            if a.only_year.is_some_and(|y| year != y as u64) {
                continue;
            }
            years.push(year);
            let f = hdf5::File::open(
                a.output
                    .join(year.to_string())
                    .join("receiver_corrected_radiants.h5"),
            )?;
            let names = io::strings(&f.dataset("event_name")?)?;
            let times = f.dataset("epoch_utc_unix")?.read_raw::<f64>()?;
            let elevation = f
                .dataset("apparent_radiant_elevation_deg")?
                .read_raw::<f64>()?;
            let before = f.dataset("baseline_radiant")?.read_raw::<f64>()?;
            let states = f.dataset("corrected_enu_state")?.read_raw::<f64>()?;
            let quality = f.dataset("reference_max_sigma_deg")?.read_raw::<f64>()?;
            let offset = f
                .dataset("fixed_east_north_offset_deg")?
                .read_raw::<f64>()?;
            ensure!(
                times.len() == names.len()
                    && elevation.len() == names.len()
                    && before.len() == 6 * names.len()
                    && states.len() == 7 * names.len()
                    && quality.len() == names.len()
                    && offset.len() == 2,
                "year product shape mismatch"
            );
            for i in 0..names.len() {
                ensure!(seen.insert(names[i].clone()), "duplicate pooled meteor");
                // Undo each yearly transform before estimating one shared correction.
                let original = corrected(&states[7 * i..7 * i + 7], -offset[0], -offset[1])?;
                let r = frames.radiant(&original, times[i])?;
                max_error = max_error.max((r[4] - before[6 * i + 4]).abs());
                sample.original_states.extend(original);
            }
            sample.names.extend(names);
            sample.times.extend(times);
            sample.elevation.extend(elevation);
            sample.before.extend(before);
            sample.quality.extend(quality);
        }
        ensure!(
            max_error < 1e-6,
            "inverse receiver correction failed validation: {max_error}"
        );
        let out = a.output.join(
            a.only_year
                .map(|y| format!("year_{y}_common_offset"))
                .unwrap_or_else(|| "pooled".into()),
        );
        std::fs::create_dir_all(&out)?;
        let mut report = finish(a, a.only_year.unwrap_or(0), &a.output, &out, sample, frames)?;
        report["years"] = json!(years);
        report["inverse_transform_maximum_beta_error_deg"] = json!(max_error);
        std::fs::write(
            out.join("summary.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
        println!("{report}");
        Ok(())
    }
    pub fn run() -> Result<()> {
        let a = Args::parse();
        ensure!(a.first_year <= a.last_year, "invalid year range");
        ensure!(
            a.search_radius_deg >= 0.05 && a.search_radius_deg <= 5.,
            "invalid search radius"
        );
        let universe = mpi::initialize().context("MPI init")?;
        let world = universe.world();
        std::fs::create_dir_all(&a.output)?;
        let frames = Frames::load(&a.eop)?;
        if a.pool {
            if world.rank() == 0 {
                pooled(&a, &frames)?;
            }
            world.barrier();
            return Ok(());
        }
        let reference = MovingShower::load(&a.reference)?;
        for y in (a.first_year..=a.last_year)
            .skip(world.rank() as usize)
            .step_by(world.size() as usize)
        {
            if a.only_year.is_some_and(|year| year != y) {
                continue;
            }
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
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn latitude_objective_ignores_absolute_zero_point() {
            let groups = vec![vec![0, 1], vec![2, 3], vec![4, 5]];
            assert_eq!(objective(&[11.; 6], &groups), 0.);
            assert!(
                (objective(&[10., 10., 11., 11., 12., 12.], &groups) - (2_f64 / 3.).sqrt()).abs()
                    < 1e-12
            );
            assert!(
                (objective(&[10., 10., 11., 11., 12., 12.], &groups)
                    - objective(&[20., 20., 21., 21., 22., 22.], &groups))
                .abs()
                    < 1e-12
            );
        }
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
