//! Hourly beta diagnostics from already-derived receiver-corrected radiants.
#[cfg(feature = "pipeline")]
mod app {
    use anyhow::{ensure, Result};
    use clap::Parser;
    use maarsy_native::study::io;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use serde_json::json;
    use std::path::PathBuf;
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        reference: PathBuf,
        #[arg(long)]
        output: PathBuf,
    }
    fn q(v: &[f64], p: f64) -> f64 {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        let t = p * (v.len() - 1) as f64;
        v[t.floor() as usize] + t.fract() * (v[t.ceil() as usize] - v[t.floor() as usize])
    }
    fn bins(hour: &[f64], beta: &[f64]) -> Vec<[f64; 5]> {
        let mut rng = StdRng::seed_from_u64(20261119);
        (0..24)
            .filter_map(|h| {
                let y: Vec<_> = hour
                    .iter()
                    .zip(beta)
                    .filter(|(x, _)| **x >= h as f64 && **x < (h + 1) as f64)
                    .map(|(_, y)| *y)
                    .collect();
                if y.len() < 5 {
                    return None;
                }
                let draws: Vec<_> = (0..1000)
                    .map(|_| {
                        q(
                            &(0..y.len())
                                .map(|_| y[rng.gen_range(0..y.len())])
                                .collect::<Vec<_>>(),
                            0.5,
                        )
                    })
                    .collect();
                Some([
                    h as f64 + 0.5,
                    q(&y, 0.5),
                    q(&draws, 0.025),
                    q(&draws, 0.975),
                    y.len() as f64,
                ])
            })
            .collect()
    }
    pub fn run() -> Result<()> {
        let a = Args::parse();
        std::fs::create_dir_all(&a.output)?;
        let h = hdf5::File::open(&a.input)?;
        let names = io::strings(&h.dataset("event_name")?)?;
        let epochs = h.dataset("epoch_utc_unix")?.read_raw::<f64>()?;
        let before = h.dataset("baseline_radiant")?.read_raw::<f64>()?;
        let after = h.dataset("corrected_radiant")?.read_raw::<f64>()?;
        let offset = h
            .dataset("fixed_east_north_offset_deg")?
            .read_raw::<f64>()?;
        ensure!(
            epochs.len() == names.len()
                && before.len() == 6 * names.len()
                && after.len() == before.len(),
            "diurnal input dimensions"
        );
        let hour: Vec<_> = epochs
            .iter()
            .map(|t| (t / 3600. + 16.04139069818655 / 15.).rem_euclid(24.))
            .collect();
        let reference = hdf5::File::open(&a.reference)?
            .dataset("solar_longitude_sce_longitude_beta_vg_dispersion")?
            .read_raw::<f64>()?;
        let gmn = reference
            .chunks_exact(5)
            .find(|r| (r[0] - 262.).abs() < 1e-6)
            .ok_or_else(|| anyhow::anyhow!("GMN reference at 262 degrees missing"))?[2];
        let out = hdf5::File::create(a.output.join("diurnal_beta.h5"))?;
        io::text_data(&out, "event_name", &names)?;
        io::data(&out, "epoch_utc_unix", &epochs, &[names.len()])?;
        io::data(&out, "local_mean_solar_hour", &hour, &[names.len()])?;
        let mut cases = Vec::new();
        for (name, r) in [
            ("Archived calibration", before),
            ("Adopted calibration", after),
        ] {
            let beta: Vec<_> = r.chunks_exact(6).map(|r| r[4]).collect();
            let b = bins(&hour, &beta);
            let span = b.iter().map(|b| b[1]).fold(f64::NEG_INFINITY, f64::max)
                - b.iter().map(|b| b[1]).fold(f64::INFINITY, f64::min);
            let group = out.create_group(if name.starts_with("Archived") {
                "baseline"
            } else {
                "adopted"
            })?;
            io::data(&group, "beta_deg", &beta, &[names.len()])?;
            io::data(
                &group,
                "hour_median_lower_upper_count",
                &b.iter().flatten().copied().collect::<Vec<_>>(),
                &[b.len(), 5],
            )?;
            io::scalar(&group, "hourly_median_span_deg", &span)?;
            println!(
                "{name}: {} meteors, {} populated hours, hourly-median beta span {span:.4} deg",
                names.len(),
                b.len()
            );
            cases.push(json!({"label":name,"beta":beta,"bins":b,"median_span_deg":span}));
        }
        io::text_attr(&out,"method","Same fixed 2022 Geminid sample before/after the adopted pooled receiver correction. Actual beta, not median-centered. Local mean solar time at MAARSY longitude 16.04139069818655 degrees east. One-hour medians, >=5 events, 1000 event-bootstrap draws for 95% intervals. No refitting or offset search.")?;
        let spec = json!({"kind":"diurnal_beta","events":names.len(),"year":2022,"offset_deg":offset,"gmn_beta_deg":gmn,"cases":cases});
        std::fs::write(
            a.output.join("plot_spec.json"),
            serde_json::to_vec_pretty(&spec)?,
        )?;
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
