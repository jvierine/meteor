//! Apply a fixed receiver direction-cosine correction to existing fitted states.
#[cfg(feature = "pipeline")]
mod app {
    use anyhow::{ensure, Result};
    use clap::Parser;
    use maarsy_native::study::{io, radiant::Frames};
    use serde_json::json;
    use std::path::PathBuf;
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        summary: PathBuf,
        #[arg(long)]
        fits: PathBuf,
        #[arg(long)]
        eop: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 0.5)]
        east_deg: f64,
        #[arg(long,default_value_t=-0.3,allow_hyphen_values=true)]
        north_deg: f64,
    }
    fn corrected(x: &[f64], east: f64, north: f64) -> Result<[f64; 7]> {
        ensure!(x.len() == 7, "state shape");
        let r = x[..3].iter().map(|v| v * v).sum::<f64>().sqrt();
        let rate = (0..3).map(|i| x[i] * x[i + 3]).sum::<f64>() / r;
        let de = east.to_radians().sin();
        let dn = north.to_radians().sin();
        let e = x[0] + r * de;
        let n = x[1] + r * dn;
        ensure!(r * r > e * e + n * n, "corrected direction below horizon");
        let u = (r * r - e * e - n * n).sqrt();
        let ve = x[3] + rate * de;
        let vn = x[4] + rate * dn;
        let vu = (r * rate - e * ve - n * vn) / u;
        Ok([e, n, u, ve, vn, vu, x[6]])
    }
    fn q(v: &[f64]) -> f64 {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        let n = v.len();
        if n % 2 == 0 {
            (v[n / 2 - 1] + v[n / 2]) / 2.
        } else {
            v[n / 2]
        }
    }
    fn axes(elevation: &[f64], r: &[f64]) -> serde_json::Value {
        json!((0..2)
            .map(|axis| {
                let raw: Vec<_> = r.chunks_exact(6).map(|p| p[axis + 3]).collect();
                let bins: Vec<_> = (0..9)
                    .filter_map(|b| {
                        let ids: Vec<_> = (0..elevation.len())
                            .filter(|i| {
                                elevation[*i] >= b as f64 * 10.
                                    && elevation[*i] < (b + 1) as f64 * 10.
                            })
                            .collect();
                        (ids.len() >= 5).then(|| {
                            [
                                q(&ids.iter().map(|i| elevation[*i]).collect::<Vec<_>>()),
                                q(&ids.iter().map(|i| raw[*i]).collect::<Vec<_>>()),
                                ids.len() as f64,
                            ]
                        })
                    })
                    .collect();
                json!({"raw":raw,"bins":bins})
            })
            .collect::<Vec<_>>())
    }
    pub fn run() -> Result<()> {
        let a = Args::parse();
        std::fs::create_dir_all(&a.output)?;
        let frames = Frames::load(&a.eop)?;
        let h = hdf5::File::open(&a.summary)?;
        let names = io::strings(&h.dataset("event_name")?)?;
        let epochs = h.dataset("epoch_utc_unix")?.read_raw::<f64>()?;
        let stored = h.dataset("calibrated_gcrs/radiant")?.read_raw::<f64>()?;
        let mut before = Vec::new();
        let mut after = Vec::new();
        let mut states = Vec::new();
        let mut elevation = Vec::new();
        let mut max_error = 0_f64;
        for (i, name) in names.iter().enumerate() {
            let f = hdf5::File::open(a.fits.join(name))?;
            let x = f.dataset("calibrated_gcrs/xhat")?.read_raw::<f64>()?;
            let original = f.dataset("original_gcrs/xhat")?.read_raw::<f64>()?;
            let speed = original[3..6].iter().map(|v| v * v).sum::<f64>().sqrt();
            elevation.push((-original[5] / speed).clamp(-1., 1.).asin().to_degrees());
            let r = frames.radiant(&x, epochs[i])?;
            for k in [3, 4] {
                max_error = max_error.max((r[k] - stored[6 * i + k]).abs());
            }
            let x = corrected(&x, a.east_deg, a.north_deg)?;
            before.extend(r);
            after.extend(frames.radiant(&x, epochs[i])?);
            states.extend(x);
        }
        ensure!(max_error < 1e-6, "baseline radiant mismatch {max_error}");
        let out = hdf5::File::create(a.output.join("receiver_corrected_radiants.h5"))?;
        io::text_data(&out, "event_name", &names)?;
        io::data(&out, "epoch_utc_unix", &epochs, &[names.len()])?;
        io::data(
            &out,
            "apparent_radiant_elevation_deg",
            &elevation,
            &[names.len()],
        )?;
        io::data(&out, "baseline_radiant", &before, &[names.len(), 6])?;
        io::data(&out, "corrected_radiant", &after, &[names.len(), 6])?;
        io::data(&out, "corrected_enu_state", &states, &[names.len(), 7])?;
        io::data(
            &out,
            "fixed_east_north_offset_deg",
            &[a.east_deg, a.north_deg],
            &[2],
        )?;
        io::scalar(&out, "maximum_baseline_radiant_error_deg", &max_error)?;
        io::text_attr(&out,"method","Fixed receiver calibration offset applied to existing fitted ENU position and its time derivative. Exact differential of u_E'=u_E+sin(delta_E), u_N'=u_N+sin(delta_N), upward unit normalization. Preserves range and radial speed. Earth rotation and geocentric incoming asymptote recomputed from corrected state. All fixed Geminid members retained; no uncertainty cut, optimization, re-imaging or refitting. Transmit beam unchanged.")?;
        let spec = json!({"kind":"fixed_receiver_correction","events":names.len(),"predictor":elevation,"cases":[{"case":"zero","offset_deg":[0.,0.],"axes":axes(&elevation,&before)},{"case":"beta_minimum","offset_deg":[a.east_deg,a.north_deg],"axes":axes(&elevation,&after)}]});
        std::fs::write(
            a.output.join("plot_spec.json"),
            serde_json::to_vec_pretty(&spec)?,
        )?;
        println!("{} radiants recomputed, no uncertainty cut, no optimization or refitting; baseline maximum error {} deg",names.len(),max_error);
        Ok(())
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn correction_preserves_range_and_rate() {
            let x = [3000., -4000., 100000., 6000., 12000., -30000., 0.1];
            let y = corrected(&x, 0.5, -0.3).unwrap();
            let radius = |x: &[f64]| x[..3].iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!((radius(&x) - radius(&y)).abs() < 1e-8);
            assert!(
                ((0..3)
                    .map(|i| x[i] * x[i + 3] - y[i] * y[i + 3])
                    .sum::<f64>())
                .abs()
                    < 1e-5
            );
            let dt = 1e-5;
            let mut p = x;
            for i in 0..3 {
                p[i] += dt * x[i + 3];
            }
            let p = corrected(&p, 0.5, -0.3).unwrap();
            for i in 0..3 {
                assert!(((p[i] - y[i]) / dt - y[i + 3]).abs() < 0.01);
            }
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
