//! Finite-target cold-plasma ray tracing and native all-pulse trajectory sensitivity.
//! Scientific provenance is written to HDF5 only. No catalogue data are modified.
#[cfg(feature = "pipeline")]
mod experiment {
    use anyhow::{ensure, Context, Result};
    use clap::{Parser, Subcommand};
    use maarsy_native::study::{gcrs::Geometry, io, radiant::Frames};
    use mpi::traits::*;
    use nalgebra::{DMatrix, DVector, Matrix3, Vector3};
    use serde_json::json;
    use std::{
        path::{Path, PathBuf},
        process::Command,
    };
    const FREQ: f64 = 53.5e6;
    const FP2: f64 = 80.616384;
    const MODELS: [&str; 6] = [
        "iri",
        "aurora_110_1e11",
        "aurora_110_1e12",
        "aurora_95_1e12",
        "aurora_95_angles_only",
        "aurora_95_group_phase_only",
    ];
    #[derive(Parser)]
    struct Args {
        #[command(subcommand)]
        command: Action,
    }
    #[derive(Subcommand)]
    enum Action {
        Profiles {
            #[arg(long)]
            iri_executable: PathBuf,
            #[arg(long)]
            iri_data: PathBuf,
            #[arg(long)]
            output: PathBuf,
        },
        Analyze {
            #[arg(long)]
            profiles: PathBuf,
            #[arg(long)]
            summary: PathBuf,
            #[arg(long)]
            fits: PathBuf,
            #[arg(long)]
            bundle: PathBuf,
            #[arg(long)]
            eop: PathBuf,
            #[arg(long)]
            output: PathBuf,
        },
    }
    fn quantile(v: &[f64], q: f64) -> f64 {
        let mut a = v.to_vec();
        a.sort_by(f64::total_cmp);
        let p = q * (a.len() - 1) as f64;
        a[p.floor() as usize] + p.fract() * (a[p.ceil() as usize] - a[p.floor() as usize])
    }
    fn profiles(exe: &Path, data: &Path, output: &Path) -> Result<()> {
        ensure!(!output.exists(), "choose a new profile output");
        if let Some(p) = output.parent() {
            std::fs::create_dir_all(p)?;
        }
        let mut epochs = Vec::new();
        let mut density = Vec::new();
        let mut supported = Vec::new();
        let altitude: Vec<_> = (0..=400).map(|i| i as f64 * 500.).collect();
        for day in 5..=16 {
            for hour in 0..24 {
                // Restore the standard IRI switch choices of the native driver.
                let args = [
                    "2022".into(),
                    "12".into(),
                    day.to_string(),
                    hour.to_string(),
                    "30".into(),
                    "0".into(),
                    "69.29836217360676".into(),
                    "16.04139069818655".into(),
                    "65".into(),
                    "200".into(),
                    "0.5".into(),
                    data.to_string_lossy().into_owned(),
                    "0".into(),
                    "1".into(),
                    "1".into(),
                    "1".into(),
                    "1".into(),
                ];
                let raw = Command::new(exe).args(args).output()?;
                ensure!(
                    raw.status.success(),
                    "IRI failed: {}",
                    String::from_utf8_lossy(&raw.stderr)
                );
                let rows: Vec<Vec<f64>> = String::from_utf8(raw.stdout)?
                    .lines()
                    .filter_map(|l| {
                        let a = l
                            .split_whitespace()
                            .map(str::parse::<f64>)
                            .collect::<std::result::Result<Vec<_>, _>>()
                            .ok()?;
                        (a.len() == 12).then_some(a)
                    })
                    .collect();
                ensure!(rows.len() == 271, "IRI profile shape {}", rows.len());
                for (i, h) in altitude.iter().enumerate() {
                    if i < 130 {
                        density.push(0.);
                        supported.push(false);
                        continue;
                    }
                    let r = &rows[i - 130];
                    ensure!((r[0] * 1000. - h).abs() < 0.1, "IRI height grid");
                    ensure!(
                        r[1].is_finite() && (*h < 80000. || r[1] >= 0.),
                        "unsupported IRI density at {h}"
                    );
                    density.push(r[1].max(0.));
                    supported.push(r[1] >= 0.);
                }
                epochs.push(
                    chrono::NaiveDate::from_ymd_opt(2022, 12, day)
                        .unwrap()
                        .and_hms_opt(hour, 30, 0)
                        .unwrap()
                        .and_utc()
                        .timestamp() as f64,
                );
            }
        }
        let temp = output.with_extension("partial.h5");
        let h = hdf5::File::create(&temp)?;
        io::data(&h, "altitude_m", &altitude, &[altitude.len()])?;
        io::data(&h, "epoch_utc_unix", &epochs, &[epochs.len()])?;
        io::data(
            &h,
            "electron_density_m3",
            &density,
            &[epochs.len(), altitude.len()],
        )?;
        io::data(
            &h,
            "model_supported",
            &supported,
            &[epochs.len(), altitude.len()],
        )?;
        io::text_attr(&h,"model","IRI-2016 native Fortran; ABT-2009; standard driver switches restored; December 5-16 2022 hourly profiles at half-hour UTC, MAARSY location")?;
        io::text_attr(&h,"lower_boundary","IRI unsupported nighttime densities below 80 km and all densities below 65 km are set to zero; validity mask retained. Auroral scenarios add their own lower-altitude ionization.")?;
        io::text_attr(&h, "executable", &exe.to_string_lossy())?;
        io::text_attr(&h, "data_directory", &data.to_string_lossy())?;
        drop(h);
        std::fs::rename(temp, output)?;
        println!("{} IRI profiles saved", epochs.len());
        Ok(())
    }
    struct Profile {
        dz: f64,
        density: Vec<f64>,
        peak: f64,
        center: f64,
    }
    impl Profile {
        fn ne(&self, h: f64) -> f64 {
            let x = (h / self.dz).clamp(0., self.density.len() as f64 - 1.000001);
            let j = x.floor() as usize;
            let background = self.density[j] + x.fract() * (self.density[j + 1] - self.density[j]);
            background + self.peak * (-0.5 * ((h - self.center) / 8000.).powi(2)).exp()
        }
    }
    fn station() -> (Vector3<f64>, Matrix3<f64>) {
        let lat = 69.29836217360676_f64.to_radians();
        let lon = 16.04139069818655_f64.to_radians();
        let e2 = 6.6943799901413165e-3;
        let n = 6378137. / (1. - e2 * lat.sin().powi(2)).sqrt();
        (
            Vector3::new(
                (n + 1.) * lat.cos() * lon.cos(),
                (n + 1.) * lat.cos() * lon.sin(),
                (n * (1. - e2) + 1.) * lat.sin(),
            ),
            Matrix3::from_row_slice(&[
                -lon.sin(),
                -lat.sin() * lon.cos(),
                lat.cos() * lon.cos(),
                lon.cos(),
                -lat.sin() * lon.sin(),
                lat.cos() * lon.sin(),
                0.,
                lat.cos(),
                lat.sin(),
            ]),
        )
    }
    struct Ray {
        point: Vector3<f64>,
        phase_excess: f64,
        group_excess: f64,
        angle_deg: f64,
    }
    fn ray(local: Vector3<f64>, profile: &Profile, step: f64) -> Result<Ray> {
        let (origin, enu) = station();
        let target = origin + enu * local;
        let r0 = origin.norm();
        let r1 = target.norm();
        ensure!(r1 > r0 && r1 - r0 < 200000., "ray altitude outside profile");
        let up = origin / r0;
        let radial = target / r1;
        let transverse = radial - up * up.dot(&radial);
        let phi = up.cross(&radial).norm().atan2(up.dot(&radial));
        let horizontal = if transverse.norm() > 1e-14 {
            transverse.normalize()
        } else {
            enu.column(0).into_owned()
        };
        let range = local.norm();
        let b0 = r0 * r1 * phi.sin() / range;
        let cells = ((r1 - r0) / step).ceil() as usize;
        let dr = (r1 - r0) / cells as f64;
        let layers: Vec<_> = (0..cells)
            .map(|i| {
                let r = r0 + (i as f64 + 0.5) * dr;
                (r, 1. - FP2 * profile.ne(r - r0) / (FREQ * FREQ))
            })
            .collect();
        ensure!(layers.iter().all(|(_, n2)| *n2 > 0.), "plasma cutoff");
        // Spherical Snell invariant b=n*r*sin(theta); direct upward ray only.
        let mut b = b0;
        for _ in 0..8 {
            let mut angle = 0.;
            let mut derivative = 0.;
            for &(r, n2) in &layers {
                let d = n2 * r * r - b * b;
                ensure!(d > 0., "turning ray");
                angle += dr * b / (r * d.sqrt());
                derivative += dr * n2 * r / d.powf(1.5);
            }
            let change = (angle - phi) / derivative;
            b -= change;
            if change.abs() < 1e-7 {
                break;
            }
        }
        let mut phase = 0.;
        let mut group = 0.;
        for &(r, n2) in &layers {
            let d = (n2 * r * r - b * b).sqrt();
            phase += dr * n2 * r / d;
            group += dr * r / d;
        }
        let theta = (b / r0).asin();
        let direction = up * theta.cos() + horizontal * theta.sin();
        let point = enu.transpose() * (group * direction);
        let vacuum_direction = local / range;
        let angle_deg = point
            .normalize()
            .cross(&vacuum_direction)
            .norm()
            .atan2(point.normalize().dot(&vacuum_direction))
            .to_degrees();
        Ok(Ray {
            point,
            phase_excess: phase - range,
            group_excess: group - range,
            angle_deg,
        })
    }
    fn wrap(a: f64) -> f64 {
        a.sin().atan2(a.cos())
    }
    fn physical(q: &[f64]) -> [f64; 7] {
        [
            q[0] * 1000.,
            q[1] * 1000.,
            q[2] * 1000.,
            q[3] * 1000.,
            q[4] * 1000.,
            q[5] * 1000.,
            10_f64.powf(q[6]),
        ]
    }
    fn parameters(x: &[f64]) -> Vec<f64> {
        let mut q = x[..6].iter().map(|v| v / 1000.).collect::<Vec<_>>();
        q.push(x[6].log10());
        q
    }
    fn jacobian(
        q: &[f64],
        forward: &impl Fn(&[f64]) -> Result<Vec<f64>>,
        weight: &[f64],
    ) -> Result<DMatrix<f64>> {
        let mut j = DMatrix::zeros(weight.len(), 7);
        for k in 0..7 {
            let mut a = q.to_vec();
            let mut b = q.to_vec();
            a[k] += 0.001;
            b[k] -= 0.001;
            let a = forward(&physical(&a))?;
            let b = forward(&physical(&b))?;
            for r in 0..weight.len() {
                j[(r, k)] = weight[r]
                    * if r % 4 == 3 {
                        wrap(a[r] - b[r]) / 0.002
                    } else {
                        (a[r] - b[r]) / 0.002
                    };
            }
        }
        Ok(j)
    }
    fn refine(
        mut q: Vec<f64>,
        target: &[f64],
        forward: &impl Fn(&[f64]) -> Result<Vec<f64>>,
        weight: &[f64],
    ) -> Result<(Vec<f64>, usize, bool)> {
        let bound = |q: &mut Vec<f64>| {
            for (k, (lo, hi)) in [
                (-30., 30.),
                (-30., 30.),
                (50., 150.),
                (-700., 700.),
                (-700., 700.),
                (-1000., 1000.),
                (-4., 0.),
            ]
            .iter()
            .enumerate()
            {
                q[k] = q[k].clamp(*lo, *hi);
            }
        };
        bound(&mut q);
        let residual = |q: &[f64]| -> Result<DVector<f64>> {
            let y = forward(&physical(q))?;
            Ok(DVector::from_iterator(
                weight.len(),
                (0..weight.len()).map(|i| {
                    weight[i]
                        * if i % 4 == 3 {
                            wrap(target[i] - y[i])
                        } else {
                            target[i] - y[i]
                        }
                }),
            ))
        };
        for iteration in 0..12 {
            let r = residual(&q)?;
            let cost = r.norm_squared();
            let svd = jacobian(&q, forward, weight)?.svd(true, true);
            let tol = svd.singular_values[0] * 1e-10;
            let step = svd.solve(&r, tol).map_err(|e| anyhow::anyhow!(e))?;
            if step.rows(0, 6).norm() < 1e-7 && step[6].abs() < 1e-5 {
                return Ok((q, iteration, true));
            }
            let mut improved = false;
            for alpha in [1., 0.5, 0.25, 0.125, 0.0625, 0.03125] {
                let mut candidate: Vec<_> = q
                    .iter()
                    .zip(step.iter())
                    .map(|(a, d)| a + alpha * d)
                    .collect();
                bound(&mut candidate);
                let next = residual(&candidate)?.norm_squared();
                if next < cost {
                    q = candidate;
                    improved = true;
                    if cost - next < 1e-8 * cost.max(1.) {
                        return Ok((q, iteration + 1, true));
                    }
                    break;
                }
            }
            if !improved {
                return Ok((q, iteration + 1, true));
            }
        }
        Ok((q, 12, false))
    }
    fn hourly(hour: &[f64], v: &[f64]) -> Vec<[f64; 3]> {
        (0..24)
            .filter_map(|h| {
                let a: Vec<_> = hour
                    .iter()
                    .zip(v)
                    .filter_map(|(t, v)| (*t >= h as f64 && *t < (h + 1) as f64).then_some(*v))
                    .collect();
                (a.len() >= 5).then(|| [h as f64 + 0.5, quantile(&a, 0.5), a.len() as f64])
            })
            .collect()
    }
    fn analyze(
        profiles: &Path,
        summary: &Path,
        fits: &Path,
        bundle: &Path,
        eop: &Path,
        output: &Path,
    ) -> Result<()> {
        let universe = mpi::initialize().context("MPI init")?;
        let world = universe.world();
        std::fs::create_dir_all(output.join("events"))?;
        let input = hdf5::File::open(summary)?;
        let names = io::strings(&input.dataset("event_name")?)?;
        let ph = hdf5::File::open(profiles)?;
        let times = ph.dataset("epoch_utc_unix")?.read_raw::<f64>()?;
        let ne = ph.dataset("electron_density_m3")?.read_raw::<f64>()?;
        let nz = ph.dataset("altitude_m")?.size();
        let frames = Frames::load(eop)?;
        let observations = hdf5::File::open(bundle)?;
        // Local geodetic height approximation shared by vacuum and refracted simulations.
        let coeff = [95.001, 0., 0., 1., 1. / 12742., 1. / 12742., 0., 0., 0., 0.];
        for (index, name) in names
            .iter()
            .enumerate()
            .skip(world.rank() as usize)
            .step_by(world.size() as usize)
        {
            let dest = output.join("events").join(name);
            if dest.exists() {
                continue;
            }
            let source = hdf5::File::open(fits.join(name))?;
            let epoch = source.dataset("epoch_utc_unix")?.read_scalar::<f64>()?;
            let s = source.group("calibrated_gcrs")?;
            let x = s.dataset("xhat")?.read_raw::<f64>()?;
            let heights = s.dataset("atmosphere_heights_m")?.read_raw::<f64>()?;
            let rho = s.dataset("atmosphere_density_kg_m3")?.read_raw::<f64>()?;
            let g = observations.group(name)?;
            let all_t = g.dataset("relative_time_s")?.read_raw::<f64>()?;
            let mask = g.dataset("original_fit_mask")?.read_raw::<bool>()?;
            let all_snr = g.dataset("snr_linear")?.read_raw::<f64>()?;
            ensure!(
                all_t.len() == mask.len() && all_snr.len() == mask.len(),
                "pulse shapes"
            );
            let take: Vec<_> = (0..mask.len()).filter(|i| mask[*i]).collect();
            let t: Vec<_> = take.iter().map(|i| all_t[*i]).collect();
            let snr: Vec<_> = take.iter().map(|i| all_snr[*i]).collect();
            let n = t.len();
            let config = [
                0.001,
                299792458. / FREQ,
                g.dataset("range_gate_m")?.read_scalar::<f64>()?,
                g.dataset("minimum_range_m")?.read_scalar::<f64>()?,
                0.,
            ];
            let geometry =
                Geometry::new(&frames, epoch, t.iter().copied().fold(0., f64::max) + 0.002)?;
            let forward = |state: &[f64]| -> Result<Vec<f64>> {
                let mut out = vec![0.; 4 * n];
                ensure!(
                    geometry.forward(state, &t, &coeff, &heights, &rho, &config, &mut out),
                    "native forward failed"
                );
                Ok(out)
            };
            let base = forward(&x)?;
            let q = parameters(&x);
            let weight: Vec<_> = snr
                .iter()
                .flat_map(|s| {
                    let w = s.min(100.).sqrt();
                    [w, w, 4. * w, 1000. * w]
                })
                .collect();
            let jac = jacobian(&q, &forward, &weight)?;
            let svd = jac.clone().svd(true, true);
            let tolerance = svd.singular_values[0] * 1e-10;
            let pindex = times
                .partition_point(|v| *v <= epoch)
                .saturating_sub(1)
                .min(times.len() - 2);
            let pindex = if (times[pindex + 1] - epoch).abs() < (times[pindex] - epoch).abs() {
                pindex + 1
            } else {
                pindex
            };
            let background = ne[pindex * nz..(pindex + 1) * nz].to_vec();
            let temporary = dest.with_extension(format!("{}.partial.h5", world.rank()));
            let out = hdf5::File::create(&temporary)?;
            io::scalar(&out, "epoch_utc_unix", &epoch)?;
            io::data(&out, "relative_time_s", &all_t, &[all_t.len()])?;
            io::data(&out, "original_fit_mask", &mask, &[mask.len()])?;
            io::data(&out, "reference_state_enu_m_mps_drag", &x, &[7])?;
            let true_rad = frames.radiant(&x, epoch)?;
            io::data(&out, "reference_radiant", &true_rad, &[6])?;
            let near_t: Vec<_> = t.iter().map(|t| t + 0.001).collect();
            let mut next = vec![0.; 4 * n];
            ensure!(
                geometry.forward(&x, &near_t, &coeff, &heights, &rho, &config, &mut next),
                "next forward"
            );
            for (model, (peak, center)) in MODELS.iter().zip([
                (0., 110000.),
                (1e11, 110000.),
                (1e12, 110000.),
                (1e12, 95000.),
                (1e12, 95000.),
                (1e12, 95000.),
            ]) {
                let profile = Profile {
                    dz: 500.,
                    density: background.clone(),
                    peak,
                    center,
                };
                let mut perturb = vec![0.; 4 * n];
                let mut angles = Vec::new();
                let mut delays = Vec::new();
                for i in 0..n {
                    let p = Vector3::from_column_slice(&base[4 * i..4 * i + 3]);
                    let pn = Vector3::from_column_slice(&next[4 * i..4 * i + 3]);
                    let ray0 = ray(p, &profile, 250.)?;
                    let ray1 = ray(pn, &profile, 250.)?;
                    let apparent = if *model == "aurora_95_angles_only" {
                        ray0.point.normalize() * p.norm()
                    } else if *model == "aurora_95_group_phase_only" {
                        p.normalize() * ray0.point.norm()
                    } else {
                        ray0.point
                    };
                    for j in 0..3 {
                        perturb[4 * i + j] = apparent[j] - p[j];
                    }
                    // The phase optical path, not group delay, controls coherent Doppler.
                    perturb[4 * i + 3] = 4. * std::f64::consts::PI / config[1]
                        * (ray1.phase_excess - ray0.phase_excess);
                    if *model == "aurora_95_angles_only" {
                        perturb[4 * i + 3] = 0.;
                    }
                    angles.push(ray0.angle_deg);
                    delays.push(ray0.group_excess);
                }
                let rhs =
                    DVector::from_iterator(4 * n, perturb.iter().zip(&weight).map(|(p, w)| p * w));
                let dq = svd.solve(&rhs, tolerance).map_err(|e| anyhow::anyhow!(e))?;
                let first_order = physical(
                    &q.iter()
                        .zip(dq.iter())
                        .map(|(a, d)| a + d)
                        .collect::<Vec<_>>(),
                );
                let target: Vec<_> = base.iter().zip(&perturb).map(|(a, d)| a + d).collect();
                let (fit_q, iterations, converged) =
                    refine(parameters(&first_order), &target, &forward, &weight)?;
                let biased = physical(&fit_q);
                let corrected = physical(
                    &q.iter()
                        .zip(&fit_q)
                        .map(|(a, b)| 2. * a - b)
                        .collect::<Vec<_>>(),
                );
                let nonlinear = forward(&first_order)?;
                let linear = &jac * &dq;
                let mismatch = DVector::from_iterator(
                    4 * n,
                    (0..4 * n).map(|j| {
                        let change = if j % 4 == 3 {
                            wrap(nonlinear[j] - base[j])
                        } else {
                            nonlinear[j] - base[j]
                        };
                        weight[j] * change - linear[j]
                    }),
                );
                let mg = out.create_group(model)?;
                io::scalar(&mg, "refinement_iterations", &(iterations as u64))?;
                io::scalar(&mg, "refinement_converged", &converged)?;
                io::data(&mg, "simulated_vacuum_fit_state", &biased, &[7])?;
                io::data(&mg, "approximate_corrected_state", &corrected, &[7])?;
                io::data(
                    &mg,
                    "simulated_biased_radiant",
                    &frames.radiant(&biased, epoch)?,
                    &[6],
                )?;
                io::data(
                    &mg,
                    "approximate_corrected_radiant",
                    &frames.radiant(&corrected, epoch)?,
                    &[6],
                )?;
                io::scalar(
                    &mg,
                    "nonlinear_fraction",
                    &(mismatch.norm() / rhs.norm().max(1e-20)),
                )?;
                io::scalar(
                    &mg,
                    "unfitted_fraction",
                    &((&jac * &dq - &rhs).norm() / rhs.norm().max(1e-20)),
                )?;
                io::data(&mg, "echo_angle_shift_deg", &angles, &[n])?;
                io::data(&mg, "one_way_group_delay_m", &delays, &[n])?;
            }
            out.flush()?;
            drop(out);
            std::fs::rename(temporary, dest)?;
            if index % 50 == 0 {
                println!("rank {}: event {}/{}", world.rank(), index + 1, names.len());
            }
        }
        world.barrier();
        if world.rank() != 0 {
            return Ok(());
        }
        let path = output.join("refraction.h5");
        ensure!(!path.exists(), "summary exists");
        let out = hdf5::File::create(output.join("refraction.partial.h5"))?;
        let mut epoch = Vec::new();
        let mut base = Vec::new();
        let mut rows = Vec::new();
        for name in &names {
            let h = hdf5::File::open(output.join("events").join(name))?;
            epoch.push(h.dataset("epoch_utc_unix")?.read_scalar::<f64>()?);
            base.push(h.dataset("reference_radiant")?.read_raw::<f64>()?);
            rows.push(h);
        }
        let hour: Vec<_> = epoch
            .iter()
            .map(|t| (t / 3600. + 16.04139069818655 / 15.).rem_euclid(24.))
            .collect();
        io::text_data(&out, "event_name", &names)?;
        io::data(&out, "epoch_utc_unix", &epoch, &[names.len()])?;
        io::data(
            &out,
            "reference_radiant",
            &base.iter().flatten().copied().collect::<Vec<_>>(),
            &[names.len(), 6],
        )?;
        let mut models = Vec::new();
        for model in MODELS {
            let mut radiants = Vec::new();
            let mut failed = 0;
            let mut bias = Vec::new();
            let mut nonlinear = Vec::new();
            let mut angle = Vec::new();
            let mut delay = Vec::new();
            for (h, r) in rows.iter().zip(&base) {
                let g = h.group(model)?;
                let corrected = g
                    .dataset("approximate_corrected_radiant")?
                    .read_raw::<f64>()?;
                let biased = g.dataset("simulated_biased_radiant")?.read_raw::<f64>()?;
                if !g.dataset("refinement_converged")?.read_scalar::<bool>()? {
                    failed += 1;
                }
                bias.push(biased[4] - r[4]);
                radiants.push(corrected);
                nonlinear.push(g.dataset("nonlinear_fraction")?.read_scalar::<f64>()?);
                angle.extend(g.dataset("echo_angle_shift_deg")?.read_raw::<f64>()?);
                delay.extend(g.dataset("one_way_group_delay_m")?.read_raw::<f64>()?);
            }
            let g = out.create_group(model)?;
            io::data(
                &g,
                "approximate_corrected_radiant",
                &radiants.iter().flatten().copied().collect::<Vec<_>>(),
                &[names.len(), 6],
            )?;
            io::data(&g, "beta_bias_deg", &bias, &[names.len()])?;
            io::data(&g, "nonlinear_fraction", &nonlinear, &[names.len()])?;
            let mut axes = Vec::new();
            for axis in [3, 4] {
                let raw: Vec<_> = radiants.iter().map(|r| r[axis]).collect();
                let center = quantile(&raw, 0.5);
                axes.push(json!({"raw":raw,"hourly":hourly(&hour,&raw.iter().map(|v|v-center).collect::<Vec<_>>())}));
            }
            let bq = [
                quantile(&bias, 0.025),
                quantile(&bias, 0.5),
                quantile(&bias, 0.975),
            ];
            let aq = [quantile(&angle, 0.5), quantile(&angle, 0.975)];
            let dq = [quantile(&delay, 0.5), quantile(&delay, 0.975)];
            println!("{model}: beta bias 2.5/50/97.5% {bq:?} deg; echo angle median/97.5% {aq:?}; delay m {dq:?}; refinement iteration-limit {failed}");
            models.push(json!({"model":model,"axes":axes,"beta_bias_quantiles_deg":bq,"echo_angle_quantiles_deg":aq,"group_delay_quantiles_m":dq,"first_order_nonlinear_fraction_q975":quantile(&nonlinear,0.975),"refinement_iteration_limit_count":failed,"hourly_beta_bias":hourly(&hour,&bias)}));
        }
        io::text_attr(&out,"method","All paired events including December 12; exact original pulse masks and capped linear SNR weights. Native GCRS drag/gravity forward model, finite-target spherical scalar cold-plasma rays, group delay for range and phase optical path for Doppler. Jacobian starting estimate followed by bounded nonlinear seven-parameter weighted least-squares refinement of synthetic vacuum fits. Approximate inverse correction subtracts the simulated parameter bias; not a reanalysis of measured auroral conditions or a new catalogue.")?;
        io::text_attr(&out,"limits","Horizontally stratified stationary plasma; unmagnetized collisionless n^2=1-fp^2/f^2, fp^2=80.616384 Ne. Below-target ionosphere only. Frozen profile during each meteor; nearest hourly IRI profile. No horizontal gradients, small-scale scintillation, or Cas A calibration-ray corrections. Doppler perturbation evaluated at the native one-way-delayed positions; 0.3 ms timing approximation. Nonlinear checks stored per event.")?;
        io::text_attr(&out,"auroral_scenarios","IRI plus Gaussian layers sigma=8 km: peak 1e11 or 1e12 m^-3 at 110 km, or peak 1e12 at 95 km. Prescribed stress scenarios, not inferred observations.")?;
        io::text_attr(&out,"component_diagnostics","aurora_95_angles_only changes only the arrival angle, retaining vacuum range and Doppler. aurora_95_group_phase_only changes only group range and phase Doppler, retaining the vacuum angle. These artificial component diagnostics separate effects and are not standalone physical ionospheres.")?;
        let reference_axes:Vec<_>=[3,4].iter().map(|axis|{let raw:Vec<_>=base.iter().map(|r|r[*axis]).collect();let c=quantile(&raw,0.5);json!({"raw":raw,"hourly":hourly(&hour,&raw.iter().map(|v|v-c).collect::<Vec<_>>())})}).collect();
        let spec = json!({"kind":"refraction_test","events":names.len(),"reference_axes":reference_axes,"models":models});
        io::text_attr(&out, "summary_json", &serde_json::to_string(&spec)?)?;
        drop(out);
        std::fs::rename(output.join("refraction.partial.h5"), path)?;
        std::fs::write(
            output.join("plot_spec.json"),
            serde_json::to_vec_pretty(&spec)?,
        )?;
        Ok(())
    }
    pub fn run() -> Result<()> {
        match Args::parse().command {
            Action::Profiles {
                iri_executable,
                iri_data,
                output,
            } => profiles(&iri_executable, &iri_data, &output),
            Action::Analyze {
                profiles,
                summary,
                fits,
                bundle,
                eop,
                output,
            } => analyze(&profiles, &summary, &fits, &bundle, &eop, &output),
        }
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn vacuum_ray_recovers_finite_target() {
            let p = Vector3::new(8000., -3000., 100000.);
            let profile = Profile {
                dz: 500.,
                density: vec![0.; 281],
                peak: 0.,
                center: 110000.,
            };
            let r = ray(p, &profile, 250.).unwrap();
            assert!((r.point - p).norm() < 0.0001, "{:?}", r.point - p);
            assert!(r.phase_excess.abs() < 0.0001);
            assert!(r.group_excess.abs() < 0.0001);
        }
        #[test]
        fn plasma_group_delay_and_phase_have_opposite_sign() {
            let p = Vector3::new(0., 0., 100000.);
            let profile = Profile {
                dz: 500.,
                density: vec![0.; 281],
                peak: 1e12,
                center: 95000.,
            };
            let r = ray(p, &profile, 250.).unwrap();
            assert!(r.group_excess > 0.);
            assert!(r.phase_excess < 0.);
            assert!(r.angle_deg < 0.001);
        }
        #[test]
        fn plasma_above_target_cannot_bend_its_ray() {
            let p = Vector3::new(8000., -3000., 90000.);
            let mut profile = Profile {
                dz: 500.,
                density: vec![0.; 281],
                peak: 0.,
                center: 110000.,
            };
            for v in &mut profile.density[220..] {
                *v = 1e12;
            }
            let r = ray(p, &profile, 250.).unwrap();
            assert!((r.point - p).norm() < 0.0001);
        }
        #[test]
        fn quadrature_converges_for_strong_aurora() {
            let p = Vector3::new(8000., -3000., 100000.);
            let profile = Profile {
                dz: 500.,
                density: vec![0.; 281],
                peak: 1e12,
                center: 95000.,
            };
            let a = ray(p, &profile, 250.).unwrap();
            let b = ray(p, &profile, 125.).unwrap();
            assert!((a.point - b.point).norm() < 0.05);
            assert!((a.phase_excess - b.phase_excess).abs() < 0.05);
        }
        #[test]
        fn weak_vertical_column_matches_analytic_plasma_delay() {
            let p = Vector3::new(0., 0., 130000.);
            let profile = Profile {
                dz: 500.,
                density: vec![0.; 401],
                peak: 1e9,
                center: 90000.,
            };
            let r = ray(p, &profile, 125.).unwrap();
            let expected =
                0.5 * FP2 / (FREQ * FREQ) * 1e9 * 8000. * (2. * std::f64::consts::PI).sqrt();
            assert!(
                (r.group_excess - expected).abs() < 0.0001,
                "{} vs {expected}",
                r.group_excess
            );
            assert!((r.phase_excess + expected).abs() < 0.0001);
        }
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    experiment::run()
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    panic!("enable pipeline")
}
