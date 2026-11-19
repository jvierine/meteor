//! Restartable Rust MPI conversion of archived ECEF states and full covariance.
#[cfg(feature = "pipeline")]
#[path = "support/wmpl_ecef.rs"]
mod wmpl_ecef;
#[cfg(feature = "pipeline")]
mod app {
    use super::wmpl_ecef::{self, Worker, D};
    use anyhow::{ensure, Context, Result};
    use clap::Parser;
    use maarsy_native::study::io;
    use mpi::traits::*;
    use serde::{Deserialize, Serialize};
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::{
        collections::BTreeMap,
        path::{Path, PathBuf},
        time::{Instant, UNIX_EPOCH},
    };
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        python: PathBuf,
        #[arg(long)]
        worker: PathBuf,
        #[arg(long)]
        wmpl_root: PathBuf,
        #[arg(long)]
        ephemeris: PathBuf,
        #[arg(long, default_value_t = 512)]
        draws: usize,
        #[arg(long, default_value_t = 20261119)]
        seed: u64,
        #[arg(long, default_value_t = 128)]
        chunk_size: usize,
        #[arg(long, default_value_t = 0)]
        maximum: usize,
        #[arg(long, value_delimiter = ',', default_value = "11,12")]
        months: Vec<u32>,
        #[arg(long)]
        assemble_only: bool,
        #[arg(long)]
        adapter_check: bool,
    }
    #[derive(Serialize, Deserialize, Clone)]
    struct Batch {
        month: String,
        part: usize,
        rows: Vec<u64>,
        names: Vec<String>,
    }
    struct Data {
        rows: Vec<u64>,
        names: Vec<String>,
        epoch: Vec<f64>,
        first: Vec<f64>,
        state: Vec<f64>,
        state_cov: Vec<f64>,
        source_flags: Vec<u16>,
        flags: Vec<u32>,
        nominal: Vec<f64>,
        sigma: Vec<f64>,
        cov: Vec<f64>,
        counts: Vec<u32>,
        qs: Vec<f64>,
        radius: Vec<f64>,
        valid: Vec<u32>,
        hyper: Vec<f64>,
        errors: Vec<String>,
    }
    impl Data {
        fn new() -> Self {
            Self {
                rows: vec![],
                names: vec![],
                epoch: vec![],
                first: vec![],
                state: vec![],
                state_cov: vec![],
                source_flags: vec![],
                flags: vec![],
                nominal: vec![],
                sigma: vec![],
                cov: vec![],
                counts: vec![],
                qs: vec![],
                radius: vec![],
                valid: vec![],
                hyper: vec![],
                errors: vec![],
            }
        }
        fn append(&mut self, mut x: Self) {
            self.rows.append(&mut x.rows);
            self.names.append(&mut x.names);
            self.epoch.append(&mut x.epoch);
            self.first.append(&mut x.first);
            self.state.append(&mut x.state);
            self.state_cov.append(&mut x.state_cov);
            self.source_flags.append(&mut x.source_flags);
            self.flags.append(&mut x.flags);
            self.nominal.append(&mut x.nominal);
            self.sigma.append(&mut x.sigma);
            self.cov.append(&mut x.cov);
            self.counts.append(&mut x.counts);
            self.qs.append(&mut x.qs);
            self.radius.append(&mut x.radius);
            self.valid.append(&mut x.valid);
            self.hyper.append(&mut x.hyper);
            self.errors.append(&mut x.errors);
        }
        fn read(path: &Path) -> Result<Self> {
            let h = hdf5::File::open(path)?;
            let f = |k: &str| -> Result<Vec<f64>> { Ok(h.dataset(k)?.read_raw::<f64>()?) };
            Ok(Self {
                rows: h.dataset("source_row")?.read_raw()?,
                names: io::strings(&h.dataset("wmpl_event_id")?)?,
                epoch: f("wmpl_detection_time_unix")?,
                first: f("wmpl_first_fitted_pulse_time_unix")?,
                state: f("state_ecef")?,
                state_cov: f("state_covariance_ecef")?,
                source_flags: h.dataset("source_quality_flags")?.read_raw()?,
                flags: h.dataset("wmpl_quality_flags")?.read_raw()?,
                nominal: f("wmpl_parameters")?,
                sigma: f("wmpl_parameter_sigma")?,
                cov: f("wmpl_parameter_covariance")?,
                counts: h.dataset("wmpl_covariance_draw_count")?.read_raw()?,
                qs: f("wmpl_parameter_quantiles_025_50_975")?,
                radius: f("wmpl_radiant_radius_68_95_deg")?,
                valid: h.dataset("wmpl_valid_orbit_draws")?.read_raw()?,
                hyper: f("wmpl_hyperbolic_draw_fraction")?,
                errors: io::strings(&h.dataset("wmpl_processing_error")?)?,
            })
        }
    }
    fn fingerprint(a: &Args) -> Result<String> {
        let m = std::fs::metadata(&a.input)?;
        let mut h = Sha256::new();
        h.update(format!(
            "{}|{}|{:?}|{}|{}|{}|{:?}|{}",
            a.input.display(),
            m.len(),
            m.modified()?.duration_since(UNIX_EPOCH)?,
            a.draws,
            a.seed,
            a.chunk_size,
            a.months,
            option_env!("MAARSY_SOURCE_COMMIT").unwrap_or("unrecorded")
        ));
        h.update(std::fs::read(&a.worker)?);
        Ok(format!("{:x}", h.finalize()))
    }
    fn chunk(a: &Args, b: &Batch) -> PathBuf {
        a.output
            .join("chunks")
            .join(&b.month)
            .join(format!("chunk_{:06}.h5", b.part))
    }
    fn write(a: &Args, path: &Path, d: &Data, stamp: &str, status: &str) -> Result<()> {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        let temp = path.with_extension("partial.h5");
        let h = hdf5::File::create(&temp)?;
        let n = d.rows.len();
        io::data(&h, "source_row", &d.rows, &[n])?;
        io::text_data(&h, "wmpl_event_id", &d.names)?;
        io::text_data(&h, "wmpl_processing_error", &d.errors)?;
        io::data(&h, "state_ecef", &d.state, &[n, 6])?;
        io::data(&h, "state_covariance_ecef", &d.state_cov, &[n, 6, 6])?;
        io::data(&h, "source_quality_flags", &d.source_flags, &[n])?;
        io::data(&h, "wmpl_quality_flags", &d.flags, &[n])?;
        io::data(&h, "wmpl_detection_time_unix", &d.epoch, &[n])?;
        io::data(&h, "wmpl_first_fitted_pulse_time_unix", &d.first, &[n])?;
        io::data(
            &h,
            "wmpl_detection_time_unix_sigma",
            &vec![f64::NAN; n],
            &[n],
        )?;
        h.link_hard("wmpl_detection_time_unix", "wmpl_state_epoch_unix")?;
        h.link_hard("wmpl_detection_time_unix", "wmpl_orbit_epoch_unix")?;
        io::data(&h, "wmpl_parameters", &d.nominal, &[n, D])?;
        io::data(&h, "wmpl_parameter_sigma", &d.sigma, &[n, D])?;
        io::data(&h, "wmpl_parameter_covariance", &d.cov, &[n, D, D])?;
        io::data(&h, "wmpl_covariance_draw_count", &d.counts, &[n, D, D])?;
        io::data(&h, "wmpl_parameter_quantiles_025_50_975", &d.qs, &[n, D, 3])?;
        io::data(&h, "wmpl_radiant_radius_68_95_deg", &d.radius, &[n, 2])?;
        io::data(&h, "wmpl_valid_orbit_draws", &d.valid, &[n])?;
        io::data(&h, "wmpl_hyperbolic_draw_fraction", &d.hyper, &[n])?;
        let cols = |v: &[f64], start: usize, len: usize| -> Vec<f64> {
            (0..n)
                .flat_map(|i| v[D * i + start..D * i + start + len].iter().copied())
                .collect()
        };
        io::data(&h, "wmpl_kep", &cols(&d.nominal, 0, 6), &[n, 6])?;
        io::data(&h, "wmpl_kep_sigma", &cols(&d.sigma, 0, 6), &[n, 6])?;
        let kc: Vec<_> = (0..n)
            .flat_map(|i| (0..6).flat_map(move |j| (0..6).map(move |k| (i, j, k))))
            .map(|(i, j, k)| d.cov[D * D * i + D * j + k])
            .collect();
        io::data(&h, "wmpl_kep_cov", &kc, &[n, 6, 6])?;
        let kq: Vec<_> = (0..n)
            .flat_map(|i| d.qs[D * 3 * i..D * 3 * i + 18].iter().copied())
            .collect();
        io::data(&h, "wmpl_kep_quantiles_025_50_975", &kq, &[n, 6, 3])?;
        let mappings = [
            (6, "wmpl_vg", "m/s"),
            (
                7,
                "wmpl_sun_centered_ecliptic_long",
                "degree; radiant minus Sun longitude at fit/detection reference epoch; [-180,180)",
            ),
            (
                8,
                "wmpl_sun_centered_ecliptic_lat",
                "degree; geocentric ecliptic latitude J2000",
            ),
            (9, "wmpl_ra", "degree; geocentric J2000"),
            (10, "wmpl_dec", "degree; geocentric J2000"),
            (
                11,
                "wmpl_solar_longitude_deg",
                "degree; Sun longitude at detection reference epoch",
            ),
            (12, "wmpl_q", "AU"),
            (13, "wmpl_inv_a", "AU^-1"),
            (
                14,
                "wmpl_v_ground",
                "m/s; Earth-fixed speed at fit reference epoch",
            ),
            (
                15,
                "wmpl_apparent_radiant_elevation_deg",
                "degree; ground-relative at MAARSY geodetic horizon",
            ),
        ];
        for (j, key, unit) in mappings {
            io::data(&h, key, &cols(&d.nominal, j, 1), &[n])?;
            let sigma = format!("{key}_sigma");
            io::data(&h, &sigma, &cols(&d.sigma, j, 1), &[n])?;
            let qs: Vec<_> = (0..n)
                .flat_map(|i| {
                    d.qs[D * 3 * i + 3 * j..D * 3 * i + 3 * j + 3]
                        .iter()
                        .copied()
                })
                .collect();
            io::data(&h, &format!("{key}_quantiles_025_50_975"), &qs, &[n, 3])?;
            h.dataset(key)?
                .new_attr_builder()
                .with_data(unit)
                .create("units_definition")?;
        }
        for (canonical, alias) in [
            ("wmpl_vg", "wmple_vg"),
            ("wmpl_vg_sigma", "wmple_vg_sigma"),
            (
                "wmpl_sun_centered_ecliptic_long",
                "wmpl_sun_centered_eclipritc_long",
            ),
            (
                "wmpl_sun_centered_ecliptic_long_sigma",
                "wmpl_sun_centered_eclipritc_long_sigma",
            ),
        ] {
            h.link_hard(canonical, alias)?;
        }
        io::text_attr(&h, "status", status)?;
        io::text_attr(&h, "settings_sha256", stamp)?;
        io::text_attr(&h, "source_ecef_catalogue", &a.input.to_string_lossy())?;
        io::scalar(&h, "monte_carlo_draws_requested", &(a.draws as u64))?;
        io::scalar(&h, "seed", &a.seed)?;
        io::text_attr(&h,"parameter_order","a_AU,e,i_deg,argperi_deg,node_deg,M_deg,Vg_mps,lambda_minus_sun_deg,beta_deg,RA_deg,Dec_deg,solar_longitude_deg,q_AU,inv_a_AU^-1,V_ground_mps,apparent_elevation_deg")?;
        io::text_attr(&h,"kepler_definition","wmpl_kep columns: a [AU], e, i [deg], argument of perihelion [deg], ascending node [deg], elliptic mean anomaly [deg], heliocentric J2000 at wmpl_orbit_epoch_unix. Elliptic mean anomaly is NaN for hyperbolic orbits.")?;
        io::text_attr(&h,"epoch_definition","wmpl_detection_time_unix is the archived event/fit reference epoch (source fit_epoch_unix_s), matching state_ecef and its covariance. First actual selected fitted-pulse receive epoch is separate. All timestamps float64 Unix UTC seconds. WMPL solar reference and elements use the state epoch, not the older REBOUND 0.01-AU epoch. Timestamp uncertainty is unrecorded: sigma=NaN, never falsely zero.")?;
        io::text_attr(&h,"wmpl_epoch_validation","Upstream Orbit.jd_ref checked against the supplied UTC Julian date for every successful orbit calculation; wmpl_orbit_epoch_unix equals the archived state reference epoch. No subsecond reparameterization or backward propagation.")?;
        io::text_attr(&h,"uncertainty_method","Correlated 6D Gaussian Monte Carlo from FULL archived ECEF state covariance, including position-velocity terms. No calibration change, angle offset, re-imaging, atmospheric extrapolation or trajectory refit. Earth-fixed velocity passed to unmodified WMPL; Earth rotation applied by WMPL exactly once. Angles locally unwrapped about nominal before moments/quantiles. Sigma is sample standard deviation, NOT standard error. Quantiles conditional on finite draws; valid counts and orbital-regime fraction retained. Ground-speed draws retained even for invalid geocentric asymptotes. Calibration/clock/model systematics not added.")?;
        io::text_attr(&h,"quality_flag_definition","1=nonfinite state/epoch;2=invalid covariance;4=nominal orbit unavailable;8=<90% valid orbit draws;16=too few draws;32=roundoff-only covariance eigenvalue clipping;64=angular sigma exceeds 60 deg;128=bound/hyperbolic draw mixture. Original source flags retained separately. No rows silently removed.")?;
        io::text_attr(
            &h,
            "source_commit",
            option_env!("MAARSY_SOURCE_COMMIT").unwrap_or("unrecorded"),
        )?;
        io::text_attr(
            &h,
            "wmpl_commit",
            "2d51ef30a6efc34c1af873efc900252732dc2fd5",
        )?;
        h.flush()?;
        drop(h);
        std::fs::rename(temp, path)?;
        Ok(())
    }
    fn manifest(a: &Args, h: &hdf5::File) -> Result<Vec<Batch>> {
        let names = io::strings(&h.dataset("event_id")?)?;
        let mut chosen: Vec<_> = names
            .iter()
            .enumerate()
            .filter(|(_, n)| {
                n.len() >= 8 && a.months.contains(&n[4..6].parse::<u32>().unwrap_or(0))
            })
            .map(|(i, n)| (i as u64, n.clone()))
            .collect();
        if a.maximum > 0 && chosen.len() > a.maximum {
            ensure!(a.maximum >= 2, "pilot maximum >=2");
            chosen = (0..a.maximum)
                .map(|i| chosen[i * (chosen.len() - 1) / (a.maximum - 1)].clone())
                .collect();
        }
        let mut months = BTreeMap::<String, Vec<(u64, String)>>::new();
        for (row, name) in chosen {
            months
                .entry(name[..6].into())
                .or_default()
                .push((row, name));
        }
        let mut batches = Vec::new();
        for (month, rows) in months {
            for (part, block) in rows.chunks(a.chunk_size).enumerate() {
                batches.push(Batch {
                    month: month.clone(),
                    part,
                    rows: block.iter().map(|r| r.0).collect(),
                    names: block.iter().map(|r| r.1.clone()).collect(),
                });
            }
        }
        ensure!(!batches.is_empty(), "no requested catalogue rows");
        Ok(batches)
    }
    fn event(
        a: &Args,
        h: &hdf5::File,
        row: usize,
        name: &str,
        w: &mut Worker,
        d: &mut Data,
    ) -> Result<()> {
        let state = h
            .dataset("state_ecef")?
            .read_slice_1d::<f64, _>((row, ..))?
            .to_vec();
        let cov = h
            .dataset("state_covariance_ecef")?
            .read_slice_2d::<f64, _>((row, .., ..))?
            .iter()
            .copied()
            .collect::<Vec<_>>();
        let epoch = h
            .dataset("fit_epoch_unix_s")?
            .read_slice_1d::<f64, _>(row..row + 1)?[0];
        let first = h
            .dataset("first_fitted_sample_receive_epoch_unix_s")?
            .read_slice_1d::<f64, _>(row..row + 1)?[0];
        let source_flags = h
            .dataset("quality_flags")?
            .read_slice_1d::<u16, _>(row..row + 1)?[0];
        let mut flags = 0u32;
        let mut error = String::new();
        let mut states = vec![state.clone()];
        let mut l = None;
        if !epoch.is_finite() || state.len() != 6 || !state.iter().all(|v| v.is_finite()) {
            flags |= 1;
        }
        match wmpl_ecef::factor(&cov) {
            Ok((factor, clipped)) => {
                if clipped {
                    flags |= 32;
                }
                l = Some(factor);
            }
            Err(e) => {
                flags |= 2;
                error = format!("{e:#}");
            }
        }
        if flags & 3 == 0 {
            states.extend(wmpl_ecef::samples(
                &state,
                l.as_ref().unwrap(),
                a.draws,
                name,
                a.seed,
            ));
        }
        let rows = if flags & 1 == 0 {
            w.query(epoch, &states, "ecef")?
        } else {
            vec![vec![f64::NAN; D]]
        };
        let nominal = &rows[0];
        if !nominal[6].is_finite() {
            flags |= 4;
        }
        let stats = wmpl_ecef::moments(&rows[1..], nominal);
        if stats.valid < (a.draws as f64 * 0.9) as u32 {
            flags |= 8;
        }
        if stats.valid < 32 {
            flags |= 16;
        }
        if [3, 4, 5, 7, 9].iter().any(|i| stats.sigma[*i] > 60.) {
            flags |= 64;
        }
        if stats.hyper_fraction > 0. && stats.hyper_fraction < 1. {
            flags |= 128;
        }
        if a.adapter_check && flags & 1 == 0 {
            let rot = h.dataset("enu_to_ecef_rotation")?.read_raw::<f64>()?;
            let origin = h.dataset("station_ecef_m")?.read_raw::<f64>()?;
            let mut enu = vec![0.; 7];
            for i in 0..3 {
                for j in 0..3 {
                    enu[i] += rot[3 * j + i] * (state[j] - origin[j]);
                    enu[i + 3] += rot[3 * j + i] * state[j + 3];
                }
            }
            enu[6] = 0.1;
            let check = w.query(epoch, &[enu], "enu")?;
            for i in 0..15 {
                if nominal[i].is_finite() && check[0][i].is_finite() {
                    ensure!(
                        (nominal[i] - check[0][i]).abs() < 1e-7 * nominal[i].abs().max(1.),
                        "ECEF/ENU WMPL adapter mismatch at parameter {i}"
                    );
                }
            }
        }
        d.rows.push(row as u64);
        d.names.push(name.into());
        d.epoch.push(epoch);
        d.first.push(first);
        d.state.extend(state);
        d.state_cov.extend(cov);
        d.source_flags.push(source_flags);
        d.flags.push(flags);
        d.nominal.extend_from_slice(nominal);
        d.sigma.extend(stats.sigma);
        d.cov.extend(stats.cov);
        d.counts.extend(stats.counts);
        d.qs.extend(stats.quantiles);
        d.radius.extend(stats.radius);
        d.valid.push(stats.valid);
        d.hyper.push(stats.hyper_fraction);
        d.errors.push(error);
        Ok(())
    }
    pub fn run(world: &mpi::topology::SimpleCommunicator) -> Result<()> {
        let a = Args::parse();
        ensure!(
            a.draws >= 32 && a.chunk_size > 0,
            "draws >=32 and positive chunk size required"
        );
        let started = Instant::now();
        std::fs::create_dir_all(&a.output)?;
        let h = hdf5::File::open(&a.input)?;
        let stamp = fingerprint(&a)?;
        let mut bytes = if world.rank() == 0 {
            serde_json::to_vec(&manifest(&a, &h)?)?
        } else {
            vec![]
        };
        let mut length = bytes.len() as u64;
        world.process_at_rank(0).broadcast_into(&mut length);
        bytes.resize(length as usize, 0);
        world
            .process_at_rank(0)
            .broadcast_into(bytes.as_mut_slice());
        let batches: Vec<Batch> = serde_json::from_slice(&bytes)?;
        let expected: usize = batches.iter().map(|b| b.rows.len()).sum();
        if world.rank() == 0 {
            std::fs::write(
                a.output.join("manifest.json"),
                serde_json::to_vec_pretty(
                    &json!({"input":a.input,"events":expected,"chunks":batches.len(),"ranks":world.size(),"draws":a.draws,"months":a.months,"settings_sha256":stamp,"calibration":"unchanged archived","batches":batches}),
                )?,
            )?;
            println!("{expected} November/December rows, {} chunks, {} Rust MPI ranks, {} correlated ECEF draws; calibration unchanged",batches.len(),world.size(),a.draws);
        }
        if !a.assemble_only {
            let mut worker = Worker::start(&a.python, &a.worker, &a.wmpl_root, &a.ephemeris)?;
            for (i, b) in batches
                .iter()
                .enumerate()
                .skip(world.rank() as usize)
                .step_by(world.size() as usize)
            {
                let path = chunk(&a, b);
                if path.is_file() {
                    let f = hdf5::File::open(&path)?;
                    let old = f
                        .attr("settings_sha256")?
                        .read_scalar::<hdf5::types::VarLenUnicode>()?
                        .to_string();
                    ensure!(
                        old == stamp,
                        "incompatible cached chunk; choose a new output directory"
                    );
                    continue;
                }
                let mut data = Data::new();
                for (row, name) in b.rows.iter().zip(&b.names) {
                    event(&a, &h, *row as usize, name, &mut worker, &mut data)?;
                }
                write(&a, &path, &data, &stamp, "complete_chunk")?;
                println!(
                    "rank {} chunk {}/{} {} rows {} flagged {} elapsed {:.1}s",
                    world.rank(),
                    i + 1,
                    batches.len(),
                    b.month,
                    data.rows.len(),
                    data.flags.iter().filter(|f| **f != 0).count(),
                    started.elapsed().as_secs_f64()
                );
            }
        }
        world.barrier();
        if world.rank() != 0 {
            return Ok(());
        }
        let mut months = BTreeMap::<String, Vec<&Batch>>::new();
        for b in &batches {
            months.entry(b.month.clone()).or_default().push(b);
        }
        let mut total = 0;
        let mut flagged = 0;
        let mut reports = Vec::new();
        for (month, parts) in months {
            let mut data = Data::new();
            for b in parts {
                let path = chunk(&a, b);
                ensure!(path.is_file(), "missing chunk {}", path.display());
                let f = hdf5::File::open(&path)?;
                ensure!(
                    f.attr("settings_sha256")?
                        .read_scalar::<hdf5::types::VarLenUnicode>()?
                        .as_str()
                        == stamp,
                    "incompatible chunk during catalogue assembly"
                );
                let x = Data::read(&path)?;
                ensure!(
                    x.rows == b.rows && x.names == b.names,
                    "chunk row identity mismatch"
                );
                for k in 0..x.rows.len() {
                    for p in 0..D {
                        let variance = x.cov[k * D * D + p * D + p];
                        let sigma = x.sigma[k * D + p];
                        ensure!(
                            (variance.is_nan() && sigma.is_nan())
                                || (variance >= 0.
                                    && sigma.is_finite()
                                    && (sigma * sigma - variance).abs()
                                        <= 1e-10 * variance.abs().max(1.)),
                            "uncertainty/covariance mismatch"
                        );
                    }
                    if a.maximum > 0 {
                        println!("PILOT {} flags={} valid={} vg={:.1} +/- {:.1} m/s beta={:.4} +/- {:.4} deg lambda-sun={:.4} +/- {:.4} deg",
                            x.names[k], x.flags[k], x.valid[k],
                            x.nominal[k*D+6], x.sigma[k*D+6],
                            x.nominal[k*D+8], x.sigma[k*D+8],
                            x.nominal[k*D+7], x.sigma[k*D+7]);
                    }
                }
                data.append(x);
            }
            let path = a
                .output
                .join("catalogues")
                .join(format!("maarsy_{month}_wmpl.h5"));
            write(&a, &path, &data, &stamp, "complete")?;
            total += data.rows.len();
            let f = data.flags.iter().filter(|x| **x != 0).count();
            flagged += f;
            reports
                .push(json!({"month":month,"rows":data.rows.len(),"flagged":f,"catalogue":path}));
        }
        ensure!(total == expected, "catalogue row conservation failed");
        std::fs::write(
            a.output.join("completion.json"),
            serde_json::to_vec_pretty(
                &json!({"status":"complete","rows":total,"flagged":flagged,"elapsed_seconds":started.elapsed().as_secs_f64(),"months":reports,"calibration":"unchanged","settings_sha256":stamp}),
            )?,
        )?;
        println!(
            "COMPLETE: {total} rows preserved, {flagged} flagged, {:.1}s elapsed",
            started.elapsed().as_secs_f64()
        );
        Ok(())
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    use mpi::traits::*;
    let universe = mpi::initialize().ok_or_else(|| anyhow::anyhow!("MPI initialization"))?;
    let world = universe.world();
    if let Err(error) = app::run(&world) {
        eprintln!("rank {} fatal error: {error:#}", world.rank());
        world.abort(1);
    }
    Ok(())
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    panic!("enable pipeline")
}
