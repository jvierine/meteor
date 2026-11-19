//! Two-dimensional beam-center/phase-gradient sensitivity, with native refits.
#[cfg(feature = "pipeline")]
mod scan {
    use anyhow::{ensure, Context, Result};
    use clap::Parser;
    use maarsy_native::study::{
        gcrs::Geometry,
        io,
        radiant::Frames,
        sensitivity::{
            fit_observations, jacobian, parameters, physical, radiant_from_gcrs, Measurements,
        },
    };
    use mpi::traits::*;
    use nalgebra::{DMatrix, Matrix3};
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use serde_json::{json, Value};
    use std::path::PathBuf;
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        summary: PathBuf,
        #[arg(long)]
        fits: PathBuf,
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        height_reference: PathBuf,
        #[arg(long)]
        eop: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 0.05)]
        step_deg: f64,
        #[arg(long, default_value_t = 3000)]
        maxeval: u32,
        /// Fixed event mask/elevation from the legacy-uncertainty selection.
        #[arg(long)]
        elevation_data: Option<PathBuf>,
        /// Reuse a compatible per-event response grid, with zero-offset checks.
        #[arg(long)]
        response_cache: Option<PathBuf>,
        /// Evenly spaced pipeline smoke sample; zero retains every selected event.
        #[arg(long, default_value_t = 0)]
        max_events: usize,
        #[arg(long, default_value_t = 200)]
        bootstrap: usize,
    }
    fn quantile(v: &[f64], q: f64) -> f64 {
        let mut a = v.to_vec();
        a.sort_by(f64::total_cmp);
        let p = q * (a.len() - 1) as f64;
        a[p.floor() as usize] + p.fract() * (a[p.ceil() as usize] - a[p.floor() as usize])
    }
    fn grid(step: f64) -> Vec<[f64; 2]> {
        let n = (1. / step).round() as i32;
        (-n..=n)
            .flat_map(|iy| {
                (-n..=n).filter_map(move |ix| {
                    let e = ix as f64 * step;
                    let n = iy as f64 * step;
                    (e.to_radians().sin().hypot(n.to_radians().sin())
                        <= 1_f64.to_radians().sin() + 1e-12)
                        .then_some([e, n])
                })
            })
            .collect()
    }
    fn shift(u: &[f64], e: f64, n: f64) -> Result<[f64; 3]> {
        let x = u[0] + e.to_radians().sin();
        let y = u[1] + n.to_radians().sin();
        ensure!(x * x + y * y < 1., "invalid shifted direction");
        Ok([x, y, (1. - x * x - y * y).sqrt()])
    }
    fn hourly(hour: &[f64], v: &[f64]) -> Vec<[f64; 3]> {
        let center = quantile(v, 0.5);
        (0..24)
            .filter_map(|h| {
                let a: Vec<_> = hour
                    .iter()
                    .zip(v)
                    .filter_map(|(t, v)| {
                        (*t >= h as f64 && *t < (h + 1) as f64).then_some(*v - center)
                    })
                    .collect();
                (a.len() >= 5).then(|| [h as f64 + 0.5, quantile(&a, 0.5), a.len() as f64])
            })
            .collect()
    }
    fn metrics(hour: &[f64], radiants: &[[f64; 2]], elevation: bool) -> ([f64; 4], Value) {
        let mut stats = [0.; 4];
        let mut axes = Vec::new();
        for axis in 0..2 {
            let raw: Vec<_> = radiants.iter().map(|r| r[axis]).collect();
            let bins = if elevation {
                (-9..9)
                    .filter_map(|b| {
                        let lo = b as f64 * 10.;
                        let ids: Vec<_> = (0..hour.len())
                            .filter(|i| hour[*i] >= lo && hour[*i] < lo + 10.)
                            .collect();
                        (ids.len() >= 5).then(|| {
                            [
                                quantile(&ids.iter().map(|i| hour[*i]).collect::<Vec<_>>(), 0.5),
                                quantile(&ids.iter().map(|i| raw[*i]).collect::<Vec<_>>(), 0.5),
                                ids.len() as f64,
                            ]
                        })
                    })
                    .collect()
            } else {
                hourly(hour, &raw)
            };
            let mean = bins.iter().map(|b| b[1]).sum::<f64>() / bins.len() as f64;
            stats[axis] = (bins.iter().map(|b| (b[1] - mean).powi(2)).sum::<f64>()
                / bins.len() as f64)
                .sqrt();
            stats[axis + 2] = bins.iter().map(|b| b[1]).fold(f64::NEG_INFINITY, f64::max)
                - bins.iter().map(|b| b[1]).fold(f64::INFINITY, f64::min);
            axes.push(if elevation {
                json!({"raw":raw,"bins":bins})
            } else {
                json!({"raw":raw,"hourly":bins})
            });
        }
        (stats, json!(axes))
    }
    fn response(
        inverse: &DMatrix<f64>,
        los: &[f64],
        range: &[f64],
        weights: &[f64],
        offset: [f64; 2],
    ) -> Result<[f64; 7]> {
        let mut dq = [0.; 7];
        let de = offset[0].to_radians().sin();
        let dn = offset[1].to_radians().sin();
        for i in 0..range.len() {
            let up = shift(&los[3 * i..3 * i + 3], offset[0], offset[1])?[2];
            let delta = [
                range[i] * de,
                range[i] * dn,
                range[i] * (up - los[3 * i + 2]),
            ];
            for k in 0..7 {
                for j in 0..3 {
                    dq[k] += inverse[(k, 4 * i + j)] * weights[4 * i + j] * delta[j];
                }
            }
        }
        Ok(dq)
    }
    fn ecliptic() -> Matrix3<f64> {
        let a = sofars::coords::ecm06(2451545., 0.);
        Matrix3::from_fn(|i, j| a[i][j])
    }
    struct Event {
        epoch: f64,
        x: Vec<f64>,
        time: Vec<f64>,
        range: Vec<f64>,
        phase: Vec<f64>,
        snr: Vec<f64>,
        los: Vec<f64>,
        heights: Vec<f64>,
        density: Vec<f64>,
        config: [f64; 5],
    }
    fn event(a: &Args, name: &str, bundle: &hdf5::File) -> Result<Event> {
        let h = hdf5::File::open(a.fits.join(name))?;
        let g = h.group("calibrated_gcrs")?;
        let b = bundle.group(name)?;
        let mask = b.dataset("original_fit_mask")?.read_raw::<bool>()?;
        let time = b.dataset("relative_time_s")?.read_raw::<f64>()?;
        let range = b.dataset("range_m")?.read_raw::<f64>()?;
        let phase = b.dataset("doppler_phase_rad")?.read_raw::<f64>()?;
        let snr = b.dataset("snr_linear")?.read_raw::<f64>()?;
        let los = b.dataset("calibrated/unit_los_enu")?.read_raw::<f64>()?;
        let ids: Vec<_> = (0..mask.len()).filter(|i| mask[*i]).collect();
        ensure!(
            ids.len() >= 5 && time.len() == mask.len() && los.len() == 3 * mask.len(),
            "event shapes"
        );
        let take = |v: &[f64]| ids.iter().map(|i| v[*i]).collect::<Vec<_>>();
        let gate = b.dataset("range_gate_m")?.read_scalar::<f64>()?;
        Ok(Event {
            epoch: h.dataset("epoch_utc_unix")?.read_scalar::<f64>()?,
            x: g.dataset("xhat")?.read_raw::<f64>()?,
            time: take(&time),
            range: take(&range),
            phase: take(&phase),
            snr: take(&snr),
            los: ids
                .iter()
                .flat_map(|i| los[3 * i..3 * i + 3].to_vec())
                .collect(),
            heights: g.dataset("atmosphere_heights_m")?.read_raw::<f64>()?,
            density: g.dataset("atmosphere_density_kg_m3")?.read_raw::<f64>()?,
            config: [
                0.001,
                299792458. / 53.5e6,
                gate,
                b.dataset("minimum_range_m")?.read_scalar::<f64>()?,
                if gate > 290. { 1. } else { 0. },
            ],
        })
    }
    pub fn run() -> Result<()> {
        let a = Args::parse();
        ensure!(
            a.step_deg > 0.
                && a.step_deg <= 0.5
                && ((1. / a.step_deg).round() * a.step_deg - 1.).abs() < 1e-8,
            "grid step must divide one degree"
        );
        let universe = mpi::initialize().context("MPI init")?;
        let world = universe.world();
        std::fs::create_dir_all(a.output.join("scan_events"))?;
        std::fs::create_dir_all(a.output.join("verified_events"))?;
        let summary = hdf5::File::open(&a.summary)?;
        let all_names = io::strings(&summary.dataset("event_name")?)?;
        let all_epochs = summary.dataset("epoch_utc_unix")?.read_raw::<f64>()?;
        let mut selected: Vec<_> = (0..all_names.len()).collect();
        let elevation = if let Some(path) = &a.elevation_data {
            let h = hdf5::File::open(path)?;
            ensure!(
                io::strings(&h.dataset("event_name")?)? == all_names,
                "elevation/summary IDs differ"
            );
            let mask = h.dataset("uncertainty_range_mask")?.read_raw::<bool>()?;
            let range = h
                .dataset("uncertainty_range_min_inclusive_max_exclusive_deg")?
                .read_raw::<f64>()?;
            ensure!(
                range == [0., 0.5],
                "beam steering requires only the <0.5 degree uncertainty sample"
            );
            ensure!(mask.len() == all_names.len(), "selection shape mismatch");
            selected.retain(|i| mask[*i]);
            if a.max_events > 0 && selected.len() > a.max_events {
                ensure!(
                    a.max_events >= 20,
                    "smoke sample must have at least 20 events"
                );
                selected = (0..a.max_events)
                    .map(|i| selected[i * (selected.len() - 1) / (a.max_events - 1)])
                    .collect();
            }
            let values = h
                .dataset("apparent_radiant_elevation_deg")?
                .read_raw::<f64>()?;
            ensure!(values.len() == all_names.len(), "elevation shape mismatch");
            Some(selected.iter().map(|i| values[*i]).collect::<Vec<_>>())
        } else {
            None
        };
        let names: Vec<_> = selected.iter().map(|i| all_names[*i].clone()).collect();
        let epochs: Vec<_> = selected.iter().map(|i| all_epochs[*i]).collect();
        ensure!(names.len() >= 20, "too few selected meteors");
        ensure!(
            names.iter().any(|n| n.starts_with("20221212")),
            "December 12 must be included"
        );
        let hour: Vec<_> = elevation.clone().unwrap_or_else(|| {
            epochs
                .iter()
                .map(|t| (t / 3600. + 16.04139069818655 / 15.).rem_euclid(24.))
                .collect()
        });
        let bundle = hdf5::File::open(&a.bundle)?;
        let coeff = hdf5::File::open(&a.height_reference)?
            .dataset("height_coefficients")?
            .read_raw::<f64>()?;
        ensure!(coeff.len() == 10, "height coefficients");
        let frames = Frames::load(&a.eop)?;
        let grid = grid(a.step_deg);
        let zero_grid = grid.iter().position(|v| *v == [0., 0.]).unwrap();
        if let Some(cache) = &a.response_cache {
            let h = hdf5::File::open(cache.join("scan.h5"))?;
            let cached = h.dataset("offset_east_north_deg")?.read_raw::<f64>()?;
            ensure!(
                cached == grid.iter().flatten().copied().collect::<Vec<_>>(),
                "response cache has a different grid"
            );
        }
        let ec = ecliptic();
        for (index, name) in names
            .iter()
            .enumerate()
            .skip(world.rank() as usize)
            .step_by(world.size() as usize)
        {
            let dest = a.output.join("scan_events").join(name);
            if dest.exists() {
                continue;
            }
            if let Some(cache) = &a.response_cache {
                let source = cache.join("scan_events").join(name);
                if source.is_file() {
                    let h = hdf5::File::open(&source)?;
                    let r = h
                        .dataset("radiant_longitude_latitude_deg")?
                        .read_raw::<f64>()?;
                    let f = hdf5::File::open(a.fits.join(name))?;
                    let original = f.dataset("calibrated_gcrs/radiant")?.read_raw::<f64>()?;
                    ensure!(
                        r.len() == 2 * grid.len()
                            && (r[2 * zero_grid] - original[3]).abs() < 1e-6
                            && (r[2 * zero_grid + 1] - original[4]).abs() < 1e-6,
                        "cached zero-offset radiant differs from current fit"
                    );
                    ensure!(
                        (h.dataset("epoch_utc_unix")?.read_scalar::<f64>()? - epochs[index]).abs()
                            < 1e-6,
                        "cached epoch mismatch"
                    );
                    std::fs::copy(source, &dest)?;
                    continue;
                }
            }
            let e = event(&a, name, &bundle)?;
            let geom = Geometry::new(&frames, e.epoch, e.time.iter().copied().fold(0., f64::max))?;
            let forward = |state: &[f64]| -> Result<Vec<f64>> {
                let mut y = vec![0.; 4 * e.time.len()];
                ensure!(
                    geom.forward(state, &e.time, &coeff, &e.heights, &e.density, &e.config, &mut y),
                    "native forward"
                );
                Ok(y)
            };
            let weight: Vec<_> = e
                .snr
                .iter()
                .flat_map(|s| {
                    let w = s.min(100.).sqrt();
                    [w, w, 4. * w, 1000. * w]
                })
                .collect();
            let q = parameters(&e.x);
            let svd = jacobian(&q, &forward, &weight)?.svd(true, true);
            let tol = svd.singular_values[0] * 1e-10;
            let inverse = svd.pseudo_inverse(tol).map_err(|s| anyhow::anyhow!(s))?;
            let reference = frames.radiant(&e.x, e.epoch)?;
            let check = radiant_from_gcrs(&geom.state(&e.x), &ec, reference[5])?;
            ensure!(
                (check[3] - reference[3]).abs() < 1e-6 && (check[4] - reference[4]).abs() < 1e-6,
                "cached geocentric conversion mismatch"
            );
            let mut radiants = Vec::with_capacity(2 * grid.len());
            for offset in &grid {
                let dq = response(&inverse, &e.los, &e.range, &weight, *offset)?;
                let state = physical(&q.iter().zip(dq).map(|(q, d)| q + d).collect::<Vec<_>>());
                let r = radiant_from_gcrs(&geom.state(&state), &ec, reference[5])?;
                radiants.extend([r[3], r[4]]);
            }
            let tmp = dest.with_extension("partial.h5");
            let h = hdf5::File::create(&tmp)?;
            io::data(
                &h,
                "radiant_longitude_latitude_deg",
                &radiants,
                &[grid.len(), 2],
            )?;
            io::scalar(&h, "epoch_utc_unix", &e.epoch)?;
            drop(h);
            std::fs::rename(tmp, dest)?;
            if index % 100 == 0 {
                println!("scan rank {} {}/{}", world.rank(), index + 1, names.len());
            }
        }
        world.barrier();
        if world.rank() == 0 {
            let all: Vec<_> = names
                .iter()
                .map(|n| {
                    hdf5::File::open(a.output.join("scan_events").join(n))?
                        .dataset("radiant_longitude_latitude_deg")?
                        .read_raw::<f64>()
                })
                .collect::<std::result::Result<_, _>>()?;
            let mut scores = Vec::new();
            let mut beta = (0, f64::INFINITY);
            let mut joint = (0, f64::INFINITY);
            let zero = grid.iter().position(|v| v[0] == 0. && v[1] == 0.).unwrap();
            for k in 0..grid.len() {
                let r: Vec<_> = all.iter().map(|r| [r[2 * k], r[2 * k + 1]]).collect();
                let (s, _) = metrics(&hour, &r, elevation.is_some());
                if s[1] < beta.1 {
                    beta = (k, s[1]);
                }
                let j = s[0].hypot(s[1]);
                if j < joint.1 {
                    joint = (k, j);
                }
                scores.extend(s);
            }
            let h = hdf5::File::create(a.output.join("scan.h5"))?;
            io::data(
                &h,
                "offset_east_north_deg",
                &grid.iter().flatten().copied().collect::<Vec<_>>(),
                &[grid.len(), 2],
            )?;
            io::data(
                &h,
                "rms_longitude_beta_span_longitude_beta_deg",
                &scores,
                &[grid.len(), 4],
            )?;
            io::data(
                &h,
                "selected_grid_indices",
                &[zero as u64, beta.0 as u64, joint.0 as u64],
                &[3],
            )?;
            io::text_data(&h, "event_name", &names)?;
            io::data(&h, "predictor", &hour, &[hour.len()])?;
            if let Some(path) = &a.elevation_data {
                io::text_attr(&h, "uncertainty_selection_source", &path.to_string_lossy())?;
            }
            io::data(&h, "height_coefficients", &coeff, &[10])?;
            if elevation.is_some() && a.bootstrap > 0 {
                let groups: Vec<Vec<usize>> = (-9..9)
                    .map(|b| {
                        (0..hour.len())
                            .filter(|i| {
                                hour[*i] >= b as f64 * 10. && hour[*i] < (b + 1) as f64 * 10.
                            })
                            .collect::<Vec<_>>()
                    })
                    .filter(|g| g.len() >= 5)
                    .collect();
                ensure!(groups.len() >= 3, "need at least three elevation bins");
                let mut rng = StdRng::seed_from_u64(20261119);
                let mut draws = Vec::new();
                for _ in 0..a.bootstrap {
                    let samples: Vec<Vec<usize>> = groups
                        .iter()
                        .map(|g| (0..g.len()).map(|_| g[rng.gen_range(0..g.len())]).collect())
                        .collect();
                    let mut best = (0, f64::INFINITY);
                    for k in 0..grid.len() {
                        let medians: Vec<_> = samples
                            .iter()
                            .map(|g| {
                                quantile(
                                    &g.iter().map(|i| all[*i][2 * k + 1]).collect::<Vec<_>>(),
                                    0.5,
                                )
                            })
                            .collect();
                        let mean = medians.iter().sum::<f64>() / medians.len() as f64;
                        let score = medians.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
                        if score < best.1 {
                            best = (k, score);
                        }
                    }
                    draws.extend(grid[best.0]);
                }
                io::data(
                    &h,
                    "bootstrap_best_offset_east_north_deg",
                    &draws,
                    &[a.bootstrap, 2],
                )?;
                io::text_attr(&h, "bootstrap_definition", "Event resampling within fixed elevation bins; conditional on cached linearized trajectory response and fixed uncertainty selection. Not independent absolute pointing calibration.")?;
            }
            io::text_attr(&h,"offset_convention","Add sin(east offset) and sin(north offset) to physical receive direction cosines; recompute positive up. No range, Doppler, pulse, or event selection change. Total tilt restricted to <=1 degree.")?;
            io::text_attr(
                &h,
                "objective",
                if elevation.is_some() {
                    "Equal-bin RMS of absolute ecliptic latitude medians about their mean in fixed 10-degree apparent-radiant-elevation bins with >=5 events. Only max(sigma_longitude,sigma_latitude)<0.5 deg; fixed event selection, predictor and pulse masks. This minimizes elevation dependence, not per-event scatter. Grid responses are local trajectory sensitivities; zero and beta optimum receive full nonlinear refits."
                } else {
                    "Equal-hour RMS of direct hourly medians about their mean, hours with >=5 events; no harmonic or solar-trend model. Beta minimum and joint sqrt(RMS_longitude^2+RMS_beta^2) minimum. Grid uses native local trajectory sensitivities; selected points receive full native nonlinear data refits."
                },
            )?;
            println!(
                "{} grid points: beta minimum {:?} rms {}; joint minimum {:?} rms {}",
                grid.len(),
                grid[beta.0],
                beta.1,
                grid[joint.0],
                joint.1
            );
        }
        world.barrier();
        let scan = hdf5::File::open(a.output.join("scan.h5"))?;
        let indices = scan.dataset("selected_grid_indices")?.read_raw::<u64>()?;
        let labels: Vec<_> = if elevation.is_some() {
            vec!["zero", "beta_minimum"]
        } else {
            vec!["zero", "beta_minimum", "joint_minimum"]
        };
        for (index, name) in names
            .iter()
            .enumerate()
            .skip(world.rank() as usize)
            .step_by(world.size() as usize)
        {
            let dest = a.output.join("verified_events").join(name);
            if dest.exists() {
                continue;
            }
            let e = event(&a, name, &bundle)?;
            let geom = Geometry::new(&frames, e.epoch, e.time.iter().copied().fold(0., f64::max))?;
            let forward = |state: &[f64]| -> Result<Vec<f64>> {
                let mut y = vec![0.; 4 * e.time.len()];
                ensure!(
                    geom.forward(state, &e.time, &coeff, &e.heights, &e.density, &e.config, &mut y),
                    "native forward"
                );
                Ok(y)
            };
            let weight: Vec<_> = e
                .snr
                .iter()
                .flat_map(|s| {
                    let w = s.min(100.).sqrt();
                    [w, w, 4. * w, 1000. * w]
                })
                .collect();
            let q = parameters(&e.x);
            let svd = jacobian(&q, &forward, &weight)?.svd(true, true);
            let tol = svd.singular_values[0] * 1e-10;
            let inverse = svd.pseudo_inverse(tol).map_err(|s| anyhow::anyhow!(s))?;
            let tmp = dest.with_extension("partial.h5");
            let out = hdf5::File::create(&tmp)?;
            io::data(&out, "original_state", &e.x, &[7])?;
            io::data(
                &out,
                "original_radiant",
                &frames.radiant(&e.x, e.epoch)?,
                &[6],
            )?;
            io::data(&out, "used_relative_time_s", &e.time, &[e.time.len()])?;
            for (label, k) in labels.iter().zip(&indices) {
                let offset = grid[*k as usize];
                let dq = response(&inverse, &e.los, &e.range, &weight, offset)?;
                let guess = physical(&q.iter().zip(dq).map(|(q, d)| q + d).collect::<Vec<_>>());
                let mut starts = e.x.clone();
                if offset != [0., 0.] {
                    starts.extend(guess);
                }
                let mut xyz = Vec::new();
                for (i, u) in e.los.chunks_exact(3).enumerate() {
                    xyz.extend(
                        shift(u, offset[0], offset[1])?
                            .iter()
                            .map(|u| u * e.range[i]),
                    );
                }
                let fit = fit_observations(
                    Measurements {
                        time: &e.time,
                        xyz: &xyz,
                        phase: &e.phase,
                        snr: &e.snr,
                    },
                    &geom,
                    &coeff,
                    &e.heights,
                    &e.density,
                    &e.config,
                    &starts,
                    a.maxeval,
                )?;
                let g = out.create_group(label)?;
                io::data(&g, "state", &fit.result[..7], &[7])?;
                io::data(
                    &g,
                    "radiant",
                    &frames.radiant(&fit.result[..7], e.epoch)?,
                    &[6],
                )?;
                io::scalar(&g, "cost", &fit.result[7])?;
                io::scalar(&g, "optimizer_status", &(fit.result[8] as i32))?;
                io::data(&g, "covariance", &fit.covariance, &[7, 7])?;
                io::data(&g, "residual_std", &fit.std, &[4])?;
                io::data(&g, "predicted", &fit.predicted, &[e.time.len(), 4])?;
            }
            out.flush()?;
            drop(out);
            std::fs::rename(tmp, dest)?;
            if index % 100 == 0 {
                println!("verify rank {} {}/{}", world.rank(), index + 1, names.len());
            }
        }
        world.barrier();
        if world.rank() != 0 {
            return Ok(());
        }
        let mut cases = Vec::new();
        let out = hdf5::File::create(a.output.join("verification.h5"))?;
        io::text_data(&out, "event_name", &names)?;
        io::data(&out, "epoch_utc_unix", &epochs, &[epochs.len()])?;
        let original = summary
            .dataset("calibrated_gcrs/radiant")?
            .read_raw::<f64>()?;
        let r: Vec<_> = selected
            .iter()
            .map(|i| [original[6 * i + 3], original[6 * i + 4]])
            .collect();
        let (stats, axes) = metrics(&hour, &r, elevation.is_some());
        cases.push(json!({"case":"original","offset_deg":[0.,0.],"statistics":stats,"axes":axes}));
        for (label, k) in labels.iter().zip(&indices) {
            let mut all = Vec::new();
            let mut statuses = Vec::new();
            for name in &names {
                let h = hdf5::File::open(a.output.join("verified_events").join(name))?;
                let g = h.group(label)?;
                all.extend(g.dataset("radiant")?.read_raw::<f64>()?);
                statuses.push(g.dataset("optimizer_status")?.read_scalar::<i32>()?);
            }
            let r: Vec<_> = all.chunks_exact(6).map(|r| [r[3], r[4]]).collect();
            let (stats, axes) = metrics(&hour, &r, elevation.is_some());
            let g = out.create_group(label)?;
            io::data(&g, "radiant", &all, &[names.len(), 6])?;
            io::data(&g, "optimizer_status", &statuses, &[names.len()])?;
            io::data(&g, "offset_east_north_deg", &grid[*k as usize], &[2])?;
            println!(
                "{label} {:?}: RMS lambda/beta {:.5}/{:.5}; span {:.5}/{:.5}; nonconverged {}",
                grid[*k as usize],
                stats[0],
                stats[1],
                stats[2],
                stats[3],
                statuses.iter().filter(|s| !matches!(s, 1..=4)).count()
            );
            cases.push(json!({"case":label,"offset_deg":grid[*k as usize],"statistics":stats,"axes":axes,"optimizer_iteration_limit_count":statuses.iter().filter(|s|!matches!(s,1..=4)).count()}));
        }
        let scores = scan
            .dataset("rms_longitude_beta_span_longitude_beta_deg")?
            .read_raw::<f64>()?;
        io::data(&out, "predictor", &hour, &[hour.len()])?;
        if elevation.is_some() {
            io::text_attr(&out,"predictor_definition","apparent radiant elevation from original GCRS trajectory, fixed before applying pointing offsets")?;
        }
        let spec = json!({"kind":if elevation.is_some(){"pointing_elevation_scan"}else{"pointing_scan"},"events":names.len(),"predictor":hour,"december12_events":names.iter().filter(|n|n.starts_with("20221212")).count(),"step_deg":a.step_deg,"offset_grid_deg":grid,"scores":scores.chunks_exact(4).collect::<Vec<_>>(),"cases":cases});
        io::text_attr(&out, "summary_json", &serde_json::to_string(&spec)?)?;
        io::text_attr(&out,"method","Fixed accepted events, all dates December 5-16 including 12. Direction-cosine shifts represent the beam-center calibration ambiguity. Full native GCRS nonlinear fits use the original position, phase, capped SNR, and gate-dependent SNR objective, neutral profiles, and height coefficients. No artificial constant meteor speed. This is a sensitivity scan, not an independent pointing calibration.")?;
        drop(out);
        std::fs::write(
            a.output.join("plot_spec.json"),
            serde_json::to_vec_pretty(&spec)?,
        )?;
        Ok(())
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn grid_includes_zero_and_respects_one_degree_cone() {
            let g = grid(0.05);
            assert!(g.contains(&[0., 0.]));
            assert!(g.contains(&[1., 0.]));
            assert!(!g.contains(&[1., 1.]));
            assert!(g
                .iter()
                .all(|p| p[0].to_radians().sin().hypot(p[1].to_radians().sin())
                    <= 1_f64.to_radians().sin() + 1e-12));
        }
        #[test]
        fn offset_is_constant_receive_wavevector_shift() {
            let a = shift(&[0., 0., 1.], 1., 0.).unwrap();
            assert!((a[0] - 1_f64.to_radians().sin()).abs() < 1e-15);
            assert!((a.iter().map(|v| v * v).sum::<f64>() - 1.).abs() < 1e-15);
        }
        #[test]
        fn elevation_objective_preserves_absolute_angles() {
            let elevation: Vec<_> = (0..30).map(|i| 15. + 10. * (i / 10) as f64).collect();
            let r: Vec<_> = (0..30).map(|_| [-150., 11.]).collect();
            let (score, axes) = metrics(&elevation, &r, true);
            assert_eq!(score, [0.; 4]);
            assert_eq!(axes[1]["bins"][0][1], 11.);
            let r: Vec<_> = elevation.iter().map(|v| [-150., 11. + v / 10.]).collect();
            assert!(metrics(&elevation, &r, true).0[1] > 0.8);
        }
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    scan::run()
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    panic!("enable pipeline")
}
