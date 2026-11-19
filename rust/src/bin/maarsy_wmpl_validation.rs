//! Residual-block-length sensitivity; empirical diagnostics, not coverage proof.
#[cfg(feature = "pipeline")]
mod app {
    use anyhow::{ensure, Result};
    use clap::Parser;
    use maarsy_native::study::io;
    use std::path::PathBuf;
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        run: PathBuf,
    }
    fn q(mut v: Vec<f64>, p: f64) -> f64 {
        v.retain(|x| x.is_finite());
        if v.is_empty() {
            return f64::NAN;
        }
        v.sort_by(f64::total_cmp);
        let at = p * (v.len() - 1) as f64;
        let i = at.floor() as usize;
        v[i] + (v[at.ceil() as usize] - v[i]) * (at - i as f64)
    }
    pub fn run() -> Result<()> {
        let a = Args::parse();
        let mut names: Vec<_> = std::fs::read_dir(a.run.join("validation_5ms"))?
            .filter_map(|x| x.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
            .filter(|n| n.ends_with("_event.ud3.h5"))
            .collect();
        names.sort();
        ensure!(!names.is_empty(), "no validation samples");
        let mut values = Vec::new();
        for name in &names {
            for folder in ["validation_5ms", "bootstrap128", "validation_20ms"] {
                let h = hdf5::File::open(a.run.join(folder).join(name))?;
                let sigma = h.dataset("wmpl_sigma")?.read_raw::<f64>()?;
                let radius = h
                    .dataset("wmpl_radiant_radius_68_95_deg")?
                    .read_raw::<f64>()?;
                let valid = h.dataset("wmpl_draws_valid")?.read_scalar::<u64>()?;
                let requested = h.dataset("draws_requested")?.read_scalar::<u64>()?;
                let effective = if h.link_exists("effective_time_blocks") {
                    h.dataset("effective_time_blocks")?.read_scalar::<f64>()?
                } else {
                    let fit = hdf5::File::open(a.run.join("fits").join(name))?;
                    let time = fit.dataset("pulse_time_s")?.read_raw::<f64>()?;
                    let snr = fit.dataset("snr_linear")?.read_raw::<f64>()?;
                    let keep = fit.dataset("pulse_fit_mask")?.read_raw::<bool>()?;
                    let t0 = time.iter().zip(&keep).find(|(_, k)| **k).unwrap().0;
                    let width = h.dataset("block_ms")?.read_scalar::<f64>()? / 1000.;
                    let mut weights = std::collections::BTreeMap::<usize, f64>::new();
                    for i in 0..time.len() {
                        if keep[i] {
                            *weights
                                .entry(((time[i] - t0) / width).floor() as usize)
                                .or_default() += snr[i].min(100.);
                        }
                    }
                    weights.values().sum::<f64>().powi(2)
                        / weights.values().map(|v| v * v).sum::<f64>()
                };
                values.extend([
                    sigma[7],
                    sigma[8],
                    sigma[6],
                    radius[0],
                    effective,
                    valid as f64 / requested as f64,
                ]);
            }
        }
        let mut ratios = Vec::new();
        for i in 0..names.len() {
            for k in [0, 2] {
                for col in 0..4 {
                    ratios.push(values[i * 18 + k * 6 + col] / values[i * 18 + 6 + col]);
                }
            }
        }
        let temp = a.run.join("wmpl_block_validation.partial.h5");
        let out = hdf5::File::create(&temp)?;
        io::text_data(&out, "event_name", &names)?;
        io::data(&out, "block_width_ms", &[5., 10., 20.], &[3])?;
        io::data(
            &out,
            "sigma_longitude_beta_vg_r68_effective_blocks_valid_fraction",
            &values,
            &[names.len(), 3, 6],
        )?;
        io::data(
            &out,
            "ratio_5_and_20_ms_to_10_ms",
            &ratios,
            &[names.len(), 2, 4],
        )?;
        let mut summary = Vec::new();
        for block in 0..2 {
            for col in 0..4 {
                let x: Vec<_> = (0..names.len())
                    .map(|i| ratios[i * 8 + block * 4 + col])
                    .collect();
                for p in [0.025, 0.5, 0.975] {
                    summary.push(q(x.clone(), p));
                }
            }
        }
        io::data(&out, "ratio_quantiles_025_50_975", &summary, &[2, 4, 3])?;
        io::text_attr(&out,"interpretation","Same frozen 64 Geminids, independent block-wild draws and full nonlinear refits at each width. This diagnoses sensitivity to assumed correlation length; it does not validate absolute calibration, alias correctness or total-uncertainty coverage. Sigma units are degrees, degrees, m/s; r68 degrees.")?;
        out.flush()?;
        drop(out);
        std::fs::rename(temp, a.run.join("wmpl_block_validation.h5"))?;
        println!("{} paired block-length checks; ratios q025/median/q975 [5ms,20ms] x [longitude,beta,Vg,r68]: {:?}",names.len(),summary);
        Ok(())
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    app::run()
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    std::process::exit(2);
}
