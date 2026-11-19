//! Correlated-residual nonlinear refits and an unmodified WMPL child process.
#[cfg(feature = "pipeline")]
mod app {
    use anyhow::{ensure, Context, Result};
    use clap::Parser;
    use maarsy_native::study::{
        gcrs::Geometry,
        io,
        radiant::Frames,
        sensitivity::{self, Measurements},
    };
    use mpi::traits::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use std::{
        io::{BufRead, BufReader, Write},
        path::PathBuf,
        process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    };

    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        eop: PathBuf,
        #[arg(long)]
        python: PathBuf,
        #[arg(long)]
        worker: PathBuf,
        #[arg(long)]
        wmpl_root: PathBuf,
        #[arg(long)]
        ephemeris: PathBuf,
        #[arg(long, default_value_t = 128)]
        draws: usize,
        #[arg(long, default_value_t = 10.)]
        block_ms: f64,
        #[arg(long, default_value_t = 5000)]
        maxeval: u32,
        #[arg(long, default_value_t = 0)]
        maximum: usize,
        #[arg(long)]
        event_list: Option<PathBuf>,
        #[arg(long)]
        priority_list: Option<PathBuf>,
        #[arg(long)]
        save_draws: bool,
    }
    struct Worker {
        child: Child,
        input: ChildStdin,
        output: BufReader<ChildStdout>,
    }
    impl Worker {
        fn start(a: &Args) -> Result<Self> {
            let mut child = Command::new(&a.python)
                .arg("-u")
                .arg(&a.worker)
                .arg("--wmpl-root")
                .arg(&a.wmpl_root)
                .arg("--ephemeris")
                .arg(&a.ephemeris)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()?;
            let input = child.stdin.take().unwrap();
            let output = BufReader::new(child.stdout.take().unwrap());
            Ok(Self {
                child,
                input,
                output,
            })
        }
        fn orbits(&mut self, epoch: f64, states: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
            serde_json::to_writer(&mut self.input, &json!({"epoch":epoch,"states":states}))?;
            self.input.write_all(b"\n")?;
            self.input.flush()?;
            let mut line = String::new();
            ensure!(self.output.read_line(&mut line)? > 0, "WMPL child exited");
            let response: Value = serde_json::from_str(&line).context("WMPL pipe response")?;
            let rows = response["rows"]
                .as_array()
                .context(format!("WMPL response {response}"))?;
            ensure!(rows.len() == states.len(), "WMPL dropped a state");
            Ok(rows
                .iter()
                .map(|r| (0..16).map(|i| r[i].as_f64().unwrap_or(f64::NAN)).collect())
                .collect())
        }
    }
    impl Drop for Worker {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
    fn read(h: &hdf5::Group, key: &str) -> Result<Vec<f64>> {
        Ok(h.dataset(key)?.read_raw::<f64>()?)
    }
    fn scalar(h: &hdf5::Group, key: &str) -> Result<f64> {
        Ok(h.dataset(key)?.read_scalar::<f64>()?)
    }
    fn angular(i: usize) -> bool {
        matches!(i, 2 | 3 | 4 | 5 | 7 | 9 | 11)
    }
    fn unwrap(v: f64, center: f64) -> f64 {
        center + (v - center + 180.).rem_euclid(360.) - 180.
    }
    fn quantile(mut v: Vec<f64>, p: f64) -> f64 {
        v.retain(|x| x.is_finite());
        if v.is_empty() {
            return f64::NAN;
        }
        v.sort_by(f64::total_cmp);
        let x = p * (v.len() - 1) as f64;
        let i = x.floor() as usize;
        v[i] + (v[x.ceil() as usize] - v[i]) * (x - i as f64)
    }
    // Pairwise finite samples: hyperbolic orbits have no elliptic mean anomaly.
    fn moments(
        rows: &[Vec<f64>],
        center: &[f64],
        angles: bool,
    ) -> (Vec<f64>, Vec<f64>, Vec<u64>, Vec<f64>) {
        let d = center.len();
        let values: Vec<Vec<f64>> = rows
            .iter()
            .map(|r| {
                (0..d)
                    .map(|i| {
                        if angles && angular(i) {
                            unwrap(r[i], center[i])
                        } else {
                            r[i]
                        }
                    })
                    .collect()
            })
            .collect();
        let mut cov = vec![f64::NAN; d * d];
        let mut count = vec![0; d * d];
        for i in 0..d {
            for j in 0..d {
                let paired: Vec<_> = values
                    .iter()
                    .filter(|r| r[i].is_finite() && r[j].is_finite())
                    .collect();
                let n = paired.len();
                count[i * d + j] = n as u64;
                if n > 1 {
                    let a = paired.iter().map(|r| r[i]).sum::<f64>() / n as f64;
                    let b = paired.iter().map(|r| r[j]).sum::<f64>() / n as f64;
                    cov[i * d + j] = paired.iter().map(|r| (r[i] - a) * (r[j] - b)).sum::<f64>()
                        / (n - 1) as f64;
                }
            }
        }
        let sigma = (0..d)
            .map(|i| {
                let v = cov[i * d + i];
                if v.is_finite() {
                    v.max(0.).sqrt()
                } else {
                    f64::NAN
                }
            })
            .collect();
        let qs = (0..d)
            .flat_map(|i| {
                [0.025, 0.5, 0.975].map(|p| quantile(values.iter().map(|r| r[i]).collect(), p))
            })
            .collect();
        (cov, sigma, count, qs)
    }
    fn process(a: &Args, name: &str, frames: &Frames, worker: &mut Worker) -> Result<[u64; 4]> {
        let source = a.input.join("fits").join(name);
        let h = hdf5::File::open(&source)?;
        let epoch = scalar(&h, "epoch_utc_unix")?;
        let group = h.group("calibrated_gcrs")?;
        let x = read(&group, "xhat")?;
        let nominal_converged = group.dataset("converged")?.read_scalar::<bool>()?;
        let all_t = read(&h, "pulse_time_s")?;
        let mask = h.dataset("pulse_fit_mask")?.read_raw::<bool>()?;
        let indices: Vec<_> = (0..all_t.len()).filter(|i| mask[*i]).collect();
        let n = indices.len();
        ensure!(n >= 5, "too few fit pulses");
        let select = |key| -> Result<Vec<f64>> {
            let r = read(&h, key)?;
            Ok(indices.iter().map(|i| r[*i]).collect())
        };
        let time: Vec<_> = indices.iter().map(|i| all_t[*i]).collect();
        let snr = select("snr_linear")?;
        let phase = select("doppler_phase_rad")?;
        let range = select("range_m")?;
        let dirs = read(&h, "internal_l_m_phase_score")?;
        let mut measured = Vec::new();
        for (j, &i) in indices.iter().enumerate() {
            let l = dirs[3 * i];
            let m = dirs[3 * i + 1];
            measured.extend([
                -l * range[j],
                -m * range[j],
                (1. - l * l - m * m).sqrt() * range[j],
            ]);
        }
        let prediction = read(&group, "predicted")?;
        ensure!(prediction.len() == n * 4, "prediction/mask mismatch");
        let residual: Vec<_> = (0..n * 4)
            .map(|i| {
                if i % 4 == 3 {
                    sensitivity::wrap(phase[i / 4] - prediction[i])
                } else {
                    measured[(i / 4) * 3 + i % 4] - prediction[i]
                }
            })
            .collect();
        let heights = read(&group, "atmosphere_heights_m")?;
        let density = read(&group, "atmosphere_density_kg_m3")?;
        let coeff = read(&h, "height_coefficients")?;
        let gate = scalar(&h, "range_gate_m")?;
        let config = [
            0.001,
            299792458. / 53.5e6,
            gate,
            scalar(&h, "minimum_range_m")?,
            if gate > 290. { 1. } else { 0. },
        ];
        let geometry = Geometry::new(frames, epoch, all_t.iter().copied().fold(0., f64::max))?;
        let width = a.block_ms / 1000.;
        let mut block_weights = std::collections::BTreeMap::<usize, f64>::new();
        for (t, s) in time.iter().zip(&snr) {
            *block_weights
                .entry(((t - time[0]) / width).floor() as usize)
                .or_default() += s.min(100.);
        }
        let blocks = block_weights.len();
        let effective_blocks = block_weights.values().sum::<f64>().powi(2)
            / block_weights.values().map(|v| v * v).sum::<f64>();
        let digest = Sha256::digest(format!("{name}|{}|{}", a.block_ms, a.draws).as_bytes());
        let mut rng = StdRng::from_seed(digest.into());
        let mut states = vec![x.clone()];
        let mut fit_ok = 0u64;
        let mut fit_failed = 0u64;
        if nominal_converged {
            for _ in 0..a.draws {
                let origin = time[0] - rng.gen::<f64>() * width;
                let block_id: Vec<_> = time
                    .iter()
                    .map(|t| ((t - origin) / width).floor() as usize)
                    .collect();
                let signs: Vec<_> = (0..=*block_id.last().unwrap())
                    .map(|_| if rng.gen::<bool>() { 1. } else { -1. })
                    .collect();
                let mut xyz = Vec::with_capacity(3 * n);
                let mut doppler = Vec::with_capacity(n);
                for i in 0..n {
                    let s = signs[block_id[i]];
                    for k in 0..3 {
                        xyz.push(prediction[4 * i + k] + s * residual[4 * i + k]);
                    }
                    doppler.push(sensitivity::wrap(
                        prediction[4 * i + 3] + s * residual[4 * i + 3],
                    ));
                }
                let result = sensitivity::fit_observations(
                    Measurements {
                        time: &time,
                        xyz: &xyz,
                        phase: &doppler,
                        snr: &snr,
                    },
                    &geometry,
                    &coeff,
                    &heights,
                    &density,
                    &config,
                    &x,
                    a.maxeval,
                );
                match result {
                    Ok(fit)
                        if matches!(fit.result[8] as i32, 1..=4)
                            && fit.result[..7].iter().all(|v| v.is_finite()) =>
                    {
                        states.push(fit.result[..7].to_vec());
                        fit_ok += 1;
                    }
                    _ => fit_failed += 1,
                }
            }
        }
        let orbit = worker.orbits(epoch, &states)?;
        let nominal = &orbit[0];
        let replicas = &orbit[1..];
        let valid = replicas
            .iter()
            .filter(|r| r[6..11].iter().all(|v| v.is_finite()))
            .count();
        let (cov, sigma, count, qs) = moments(replicas, nominal, true);
        let (state_cov, state_sigma, _, state_q) = moments(&states[1..], &x, false);
        let mut flags = 0u32;
        if !nominal_converged {
            flags |= 1
        }
        if effective_blocks < 8. {
            flags |= 2
        }
        if fit_ok * 10 < (a.draws as u64) * 9 {
            flags |= 4
        }
        if valid * 10 < a.draws * 9 {
            flags |= 8
        }
        if !nominal[6].is_finite() {
            flags |= 16
        }
        if a.draws == 0 {
            flags |= 32;
        }
        let temp = a.output.join(format!("{name}.partial.h5"));
        let dest = a.output.join(name);
        let out = hdf5::File::create(&temp)?;
        io::text_attr(&out, "schema", "maarsy-wmpl-block-bootstrap-v1")?;
        io::text_attr(&out,"uncertainty","Conditional statistical uncertainty from four-component block-wild residual bootstrap and exact nonlinear refits. Fixed calibration and interferometer branch; absolute calibration, wrong aliases, range-model and atmospheric-model systematics are not quantified. Percentile intervals are empirical, not coverage-validated total uncertainties.")?;
        io::text_attr(
            &out,
            "source_commit",
            option_env!("MAARSY_SOURCE_COMMIT").unwrap_or("unrecorded"),
        )?;
        io::text_attr(&out,"flag_bits","1 nominal fit not converged; 2 fewer than eight SNR-weighted effective occupied time blocks; 4 fewer than 90% converged refits; 8 fewer than 90% valid unbound WMPL draws; 16 nominal has no geocentric asymptote; 32 nominal only, uncertainty pending")?;
        io::text_attr(&out,"column_order_units","a AU,e,i deg,argperi deg,node deg,M deg,Vg m/s,lambda_g-lambda_sun deg,beta_g deg,RA_g deg,Dec_g deg,lambda_sun deg,q AU,1/a AU^-1,v_ground m/s,apparent_radiant_elevation deg")?;
        io::text_attr(&out,"angular_statistics","Angles unwrapped around nominal before covariance and quantiles. Undefined elliptic mean anomaly remains NaN for hyperbolic draws; valid counts provided per covariance entry. Sigma is ensemble standard deviation, not standard error of its mean.")?;
        io::text_attr(&out,"epoch_definition","wmpl_detect_t0 is the radar event voltage reference epoch in Unix UTC seconds; WMPL uses the fitted initial state at this same epoch. first_fit_pulse_utc is separate.")?;
        io::text_attr(
            &out,
            "calibration_sha256",
            h.attr("calibration_sha256")?
                .read_scalar::<hdf5::types::VarLenUnicode>()?
                .as_str(),
        )?;
        io::scalar(&out, "wmpl_detect_t0", &epoch)?;
        io::scalar(&out, "first_fit_pulse_utc", &(epoch + time[0]))?;
        io::scalar(&out, "last_fit_pulse_utc", &(epoch + time[n - 1]))?;
        io::scalar(&out, "pulse_count", &(n as u64))?;
        io::scalar(&out, "block_ms", &a.block_ms)?;
        io::scalar(&out, "time_blocks", &(blocks as u64))?;
        io::scalar(&out, "effective_time_blocks", &effective_blocks)?;
        io::scalar(&out, "draws_requested", &(a.draws as u64))?;
        io::scalar(&out, "refits_converged", &fit_ok)?;
        io::scalar(&out, "refits_failed", &fit_failed)?;
        io::scalar(&out, "wmpl_draws_valid", &(valid as u64))?;
        io::scalar(&out, "uncertainty_flags", &flags)?;
        io::data(&out, "wmpl_parameters", nominal, &[16])?;
        io::data(&out, "wmpl_covariance", &cov, &[16, 16])?;
        io::data(&out, "wmpl_sigma", &sigma, &[16])?;
        io::data(&out, "wmpl_quantiles_025_50_975", &qs, &[16, 3])?;
        io::data(&out, "wmpl_covariance_draw_count", &count, &[16, 16])?;
        io::data(&out, "state_enu", &x, &[7])?;
        io::data(&out, "state_covariance", &state_cov, &[7, 7])?;
        io::data(&out, "state_sigma", &state_sigma, &[7])?;
        let separations: Vec<f64> = replicas
            .iter()
            .filter_map(|r| {
                if !r[7].is_finite() || !r[8].is_finite() {
                    return None;
                }
                let angle = (nominal[8].to_radians().sin() * r[8].to_radians().sin()
                    + nominal[8].to_radians().cos()
                        * r[8].to_radians().cos()
                        * (r[7] - nominal[7]).to_radians().cos())
                .clamp(-1., 1.)
                .acos()
                .to_degrees();
                Some(angle)
            })
            .collect();
        io::data(
            &out,
            "wmpl_radiant_radius_68_95_deg",
            &[
                quantile(separations.clone(), 0.68),
                quantile(separations, 0.95),
            ],
            &[2],
        )?;
        io::data(&out, "state_quantiles_025_50_975", &state_q, &[7, 3])?;
        let weights: Vec<_> = snr.iter().map(|v| v.min(100.)).collect();
        let snr_stats = [
            quantile(snr.clone(), 0.5),
            quantile(snr.clone(), 0.9),
            weights.iter().sum::<f64>().powi(2) / weights.iter().map(|v| v * v).sum::<f64>(),
        ];
        io::data(&out, "snr_median_q90_effective_pulses", &snr_stats, &[3])?;
        if a.save_draws {
            io::data(
                &out,
                "bootstrap_state_enu",
                &states[1..].concat(),
                &[states.len() - 1, 7],
            )?;
            io::data(
                &out,
                "bootstrap_wmpl",
                &replicas.concat(),
                &[replicas.len(), 16],
            )?;
        }
        out.flush()?;
        drop(out);
        std::fs::rename(temp, dest)?;
        Ok([1, fit_ok, valid as u64, flags.ne(&0) as u64])
    }
    pub fn run() -> Result<()> {
        let a = Args::parse();
        ensure!(
            (a.draws == 0 || a.draws >= 16) && a.block_ms > 0.,
            "draws=0 (nominal only) or >=16 and positive block width required"
        );
        let universe = mpi::initialize().context("MPI")?;
        let world = universe.world();
        std::fs::create_dir_all(&a.output)?;
        let manifest = hdf5::File::open(a.input.join("manifest.h5"))?;
        let mut names = io::strings(&manifest.dataset("event_name")?)?;
        drop(manifest);
        if let Some(path) = &a.event_list {
            let h = hdf5::File::open(path)?;
            let admitted: std::collections::HashSet<_> = io::strings(&h.dataset("event_name")?)?
                .into_iter()
                .collect();
            names.retain(|n| admitted.contains(n));
            ensure!(
                names.len() == admitted.len(),
                "requested validation event missing from month fits"
            );
        }
        if let Some(path) = &a.priority_list {
            let h = hdf5::File::open(path)?;
            let priority: std::collections::HashSet<_> = io::strings(&h.dataset("event_name")?)?
                .into_iter()
                .collect();
            ensure!(
                priority.iter().all(|p| names.contains(p)),
                "priority source missing from month"
            );
            names.sort_by_key(|n| !priority.contains(n));
        }
        if a.maximum > 0 {
            let step = (names.len() / a.maximum).max(1);
            names = names.into_iter().step_by(step).take(a.maximum).collect();
        }
        let frames = Frames::load(&a.eop)?;
        let mut worker = Worker::start(&a)?;
        let mut totals = [0u64; 4];
        for (i, name) in names
            .iter()
            .enumerate()
            .skip(world.rank() as usize)
            .step_by(world.size() as usize)
        {
            if a.output.join(name).exists() {
                let existing = hdf5::File::open(a.output.join(name))?;
                ensure!(
                    existing.dataset("draws_requested")?.read_scalar::<u64>()? == a.draws as u64
                        && (existing.dataset("block_ms")?.read_scalar::<f64>()? - a.block_ms).abs()
                            < 1e-12,
                    "refusing to reuse {name} with different bootstrap settings"
                );
                continue;
            }
            match process(&a, name, &frames, &mut worker) {
                Ok(c) => {
                    for k in 0..4 {
                        totals[k] += c[k]
                    }
                }
                Err(e) => {
                    std::fs::write(a.output.join(format!("{name}.error.txt")), format!("{e:#}"))?;
                    eprintln!("rank {} {name}: {e:#}", world.rank());
                }
            }
            if i % 100 == 0 {
                println!(
                    "rank {} {}/{} complete/refits/WMPL/flagged {:?}",
                    world.rank(),
                    i + 1,
                    names.len(),
                    totals
                );
            }
        }
        let mut total = [0u64; 4];
        world.all_reduce_into(
            &totals[..],
            &mut total[..],
            mpi::collective::SystemOperation::sum(),
        );
        if world.rank() == 0 {
            println!("Complete events/refits/WMPL/flagged {:?}", total);
            let h = hdf5::File::create(a.output.join("audit.h5"))?;
            io::data(&h, "events_refits_wmpl_flagged", &total, &[4])?;
        }
        Ok(())
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn circular_uncertainty_crossing_wrap() {
            let mut a = vec![0.; 16];
            let mut b = a.clone();
            a[7] = 179.;
            b[7] = -179.;
            let mut center = vec![0.; 16];
            center[7] = 180.;
            let (_, s, n, q) = moments(&[a, b], &center, true);
            assert!((s[7] - 2f64.sqrt()).abs() < 1e-12);
            assert_eq!(n[7 * 16 + 7], 2);
            assert!((q[7 * 3 + 1] - 180.).abs() < 1e-12);
        }
        #[test]
        fn undefined_mean_anomaly_does_not_discard_other_parameters() {
            let a = vec![1.; 16];
            let mut b = a.clone();
            b[5] = f64::NAN;
            b[6] = 3.;
            let (_, s, n, _) = moments(&[a.clone(), b], &a, true);
            assert!(s[5].is_nan());
            assert_eq!(n[5 * 16 + 5], 1);
            assert_eq!(n[6 * 16 + 6], 2);
            assert!((s[6] - 2f64.sqrt()).abs() < 1e-12);
        }
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    app::run()
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    eprintln!("Build with --features pipeline");
    std::process::exit(2);
}
