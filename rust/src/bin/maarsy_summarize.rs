//! Native monthly histograms and held-out Geminid harmonic comparison.
use anyhow::{ensure, Result};
use clap::Parser;
use hdf5::File;
use maarsy_native::study::{
    io,
    radiant::{geminid, Frames},
};
use nalgebra::{DMatrix, DVector};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde_json::{json, Value};
use std::{collections::BTreeSet, path::PathBuf};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    eop: PathBuf,
}
#[derive(Clone)]
struct Meteor {
    epoch: f64,
    year: i32,
    before: [f64; 6],
    after: [f64; 6],
}
fn quantile(v: &[f64], p: f64) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    let at = p * (v.len() - 1) as f64;
    let a = at.floor() as usize;
    let b = at.ceil() as usize;
    v[a] + (v[b] - v[a]) * (at - a as f64)
}
fn robust(design: &DMatrix<f64>, values: &DVector<f64>) -> Result<DVector<f64>> {
    let mut q = design
        .clone()
        .svd(true, true)
        .solve(values, 1e-10)
        .map_err(|e| anyhow::anyhow!(e))?;
    for _ in 0..30 {
        let r = design * &q - values;
        let w = r.map(|v| (1. + (v / 0.3).powi(2)).powf(-0.25));
        let a = DMatrix::from_fn(design.nrows(), design.ncols(), |i, j| design[(i, j)] * w[i]);
        let b = values.component_mul(&w);
        let next = a
            .svd(true, true)
            .solve(&b, 1e-10)
            .map_err(|e| anyhow::anyhow!(e))?;
        let difference = (&q - &next).norm();
        q = next;
        if difference < 1e-9 {
            break;
        }
    }
    Ok(q)
}
fn harmonic(meteors: &[Meteor], axis: usize, after: bool) -> Result<Value> {
    ensure!(
        meteors.len() >= 30,
        "too few held-out Geminids for harmonic fit"
    );
    let years: Vec<_> = meteors
        .iter()
        .map(|m| m.year)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let nf = years.len() + 3;
    let n = meteors.len();
    let solar: Vec<_> = meteors
        .iter()
        .map(|m| if after { m.after[5] } else { m.before[5] })
        .collect();
    let center = quantile(&solar, 0.5);
    let hours: Vec<_> = meteors
        .iter()
        .map(|m| (m.epoch / 3600. + 16.04139069818655 / 15.).rem_euclid(24.))
        .collect();
    let design = DMatrix::from_fn(n, nf, |i, j| {
        if j < years.len() {
            f64::from(meteors[i].year == years[j])
        } else if j == years.len() {
            solar[i] - center
        } else if j == years.len() + 1 {
            (std::f64::consts::TAU * hours[i] / 24.).cos()
        } else {
            (std::f64::consts::TAU * hours[i] / 24.).sin()
        }
    });
    let values = DVector::from_iterator(
        n,
        meteors
            .iter()
            .map(|m| if after { m.after[axis] } else { m.before[axis] }),
    );
    let q = robust(&design, &values)?;
    let residual: Vec<_> = (0..n)
        .map(|i| values[i] - (0..nf - 2).map(|j| design[(i, j)] * q[j]).sum::<f64>())
        .collect();
    let mut rng = StdRng::seed_from_u64(20261118);
    let mut draws = Vec::new();
    for _ in 0..200 {
        let mut sample = Vec::new();
        for year in &years {
            let rows: Vec<_> = (0..n).filter(|i| meteors[*i].year == *year).collect();
            for _ in 0..rows.len() {
                sample.push(rows[rng.gen_range(0..rows.len())]);
            }
        }
        let a = DMatrix::from_fn(sample.len(), nf, |i, j| design[(sample[i], j)]);
        let b = DVector::from_iterator(sample.len(), sample.iter().map(|i| values[*i]));
        let qb = robust(&a, &b)?;
        draws.push(qb[nf - 2].hypot(qb[nf - 1]));
    }
    let mut bins = Vec::new();
    for hour in 0..24 {
        let values: Vec<_> = (0..n)
            .filter(|i| hours[*i] >= hour as f64 && hours[*i] < (hour + 1) as f64)
            .map(|i| residual[i])
            .collect();
        if values.len() < 5 {
            continue;
        }
        let mut samples = Vec::new();
        for _ in 0..200 {
            let s: Vec<_> = (0..values.len())
                .map(|_| values[rng.gen_range(0..values.len())])
                .collect();
            samples.push(quantile(&s, 0.5));
        }
        bins.push(json!([
            hour as f64 + 0.5,
            quantile(&values, 0.5),
            quantile(&samples, 0.025),
            quantile(&samples, 0.975),
            values.len()
        ]));
    }
    Ok(
        json!({"amplitude":q[nf-2].hypot(q[nf-1]),"interval":[quantile(&draws,0.025),quantile(&draws,0.975)],"coefficients":q.as_slice(),"bins":bins,"n":n,"hours":hours,"residual":residual}),
    )
}
fn native_json_data(g: &hdf5::Group, key: &str, value: &Value) -> Result<()> {
    if let Some(v) = value.as_f64() {
        return io::scalar(g, key, &v);
    }
    if let Some(array) = value.as_array() {
        if array.is_empty() {
            return io::data::<f64>(g, key, &[], &[0]);
        }
        if array[0].is_array() {
            let width = array[0].as_array().unwrap().len();
            let v: Vec<f64> = array
                .iter()
                .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
                .collect();
            return io::data(g, key, &v, &[array.len(), width]);
        }
        let v: Vec<f64> = array.iter().map(|x| x.as_f64().unwrap()).collect();
        return io::data(g, key, &v, &[v.len()]);
    }
    Ok(())
}
fn main() -> Result<()> {
    let args = Args::parse();
    std::fs::create_dir_all(&args.output)?;
    let frames = Frames::load(&args.eop)?;
    let mut files: Vec<_> = std::fs::read_dir(&args.input)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let name = p.file_name().unwrap().to_string_lossy();
            (name.starts_with("monthly_") || name.starts_with("geminids_"))
                && name.ends_with(".h5")
                && !name.contains("partial")
        })
        .collect();
    files.sort();
    let out = File::create(args.output.join("summary.h5"))?;
    io::text_attr(
        &out,
        "processing_backend",
        "Rust HDF5, SOFA frames with IERS C04, native regression/bootstrap; no Python runtime",
    )?;
    io::text_attr(&out,"histogram_definition","all finite-cross-correlation pulses from accepted meteors; linear per-pulse SNR weights; no subsampling")?;
    io::attr(&out, "complete_daily_products", &(files.len() as u64))?;
    let mut monthly = Vec::new();
    let mut meteors = Vec::new();
    for path in &files {
        let h = File::open(path)?;
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        let day = name.split('_').next_back().unwrap().to_string();
        let snr = h.dataset("snr")?.read_raw::<f64>()?;
        let eid = h.dataset("event_index")?.read_raw::<i64>()?;
        let train = h.dataset("train")?.read_raw::<bool>()?;
        let before = h.dataset("anemone/before")?.read_raw::<f64>()?;
        let after = h.dataset("anemone/after")?.read_raw::<f64>()?;
        let total = snr.iter().sum::<f64>();
        ensure!(
            before.len() == snr.len() * 3 && after.len() == before.len(),
            "histogram array mismatch"
        );
        let mut hist = [vec![0.; 61 * 61], vec![0.; 61 * 61]];
        let mut centroid = [[0.; 2]; 2];
        let mut coherence = [0.; 2];
        let mut test_weight = 0.;
        let edges: Vec<_> = (0..=61).map(|i| -6.1 + 12.2 * i as f64 / 61.).collect();
        for i in 0..snr.len() {
            for (j, d) in [&before, &after].iter().enumerate() {
                let x = (-d[3 * i]).asin().to_degrees();
                let y = (-d[3 * i + 1]).asin().to_degrees();
                let ix = ((x + 6.1) / 12.2 * 61.).floor() as isize;
                let iy = ((y + 6.1) / 12.2 * 61.).floor() as isize;
                if x.is_finite() && y.is_finite() && (0..61).contains(&ix) && (0..61).contains(&iy)
                {
                    hist[j][iy as usize * 61 + ix as usize] += snr[i] / total;
                }
                if !train[eid[i] as usize] {
                    centroid[j][0] += snr[i] * x;
                    centroid[j][1] += snr[i] * y;
                    coherence[j] += snr[i] * d[3 * i + 2];
                }
            }
            if !train[eid[i] as usize] {
                test_weight += snr[i];
            }
        }
        for j in 0..2 {
            for k in 0..2 {
                centroid[j][k] /= test_weight;
            }
            coherence[j] /= test_weight;
        }
        let a = h.dataset("anemone/phase")?.read_raw::<f64>()?;
        let b = h.dataset("hexagon/phase")?.read_raw::<f64>()?;
        let phase: Vec<_> = a.iter().zip(b).map(|(a, b)| (a + b).to_degrees()).collect();
        let row = json!({"day":day,"events":train.len(),"pulses":snr.len(),"hist_before":hist[0],"hist_after":hist[1],"edges":edges,"phase_deg":phase,
            "heldout_events":train.iter().filter(|v|!**v).count(),"coherence":coherence,"centroid":centroid});
        let group = out.create_group(&name)?;
        for (key, value) in row.as_object().unwrap() {
            if key == "day" {
                io::text_attr(&group, "day", value.as_str().unwrap())?;
            } else {
                native_json_data(&group, key, value)?;
            }
        }
        if name.starts_with("monthly_") {
            monthly.push(row);
            continue;
        }
        let epochs = h.dataset("t0")?.read_raw::<f64>()?;
        let original = h.dataset("original_state")?.read_raw::<f64>()?;
        let mut members = vec![false; train.len()];
        let mut radiant_before = vec![f64::NAN; train.len() * 6];
        let mut radiant_after = radiant_before.clone();
        for i in 0..train.len() {
            if train[i] {
                continue;
            }
            let read = |label: &str| -> Result<Vec<f64>> {
                let g = h.group(&format!("native_drag_{label}/{i}"))?;
                ensure!(
                    g.dataset("converged")?.read_scalar::<bool>()?,
                    "fit not converged"
                );
                Ok(g.dataset("xhat")?.read_raw::<f64>()?)
            };
            let candidate = (|| -> Result<([f64; 6], [f64; 6])> {
                let reference = frames.radiant(&original[6 * i..6 * i + 6], epochs[i])?;
                ensure!(geminid(&reference), "not a reference-selected Geminid");
                Ok((
                    frames.radiant(&read("before")?, epochs[i])?,
                    frames.radiant(&read("after")?, epochs[i])?,
                ))
            })();
            if let Ok((before, after)) = candidate {
                members[i] = true;
                radiant_before[6 * i..6 * i + 6].copy_from_slice(&before);
                radiant_after[6 * i..6 * i + 6].copy_from_slice(&after);
                meteors.push(Meteor {
                    epoch: epochs[i],
                    year: day[..4].parse()?,
                    before,
                    after,
                });
            }
        }
        io::data(&group, "geminid_member", &members, &[members.len()])?;
        io::data(
            &group,
            "radiant_before",
            &radiant_before,
            &[members.len(), 6],
        )?;
        io::data(&group, "radiant_after", &radiant_after, &[members.len(), 6])?;
    }
    let mut gem_json = json!({});
    if meteors.len() >= 30 {
        let harmonics = out.create_group("geminid_harmonics")?;
        for (axis, name) in [(3, "longitude"), (4, "latitude")] {
            let group = harmonics.create_group(name)?;
            for (after, label) in [(false, "before"), (true, "after")] {
                let value = harmonic(&meteors, axis, after)?;
                let g = group.create_group(label)?;
                for (key, value) in value.as_object().unwrap() {
                    native_json_data(&g, key, value)?;
                }
                println!(
                    "{name} {label}: amplitude={} CI={} n={}",
                    value["amplitude"], value["interval"], value["n"]
                );
                gem_json[name][label] = value;
            }
        }
    }
    let plot = json!({"months":monthly,"geminids":gem_json});
    std::fs::write(
        args.output.join("plot_spec.json"),
        serde_json::to_vec(&plot)?,
    )?;
    io::attr(&out, "heldout_geminids", &(meteors.len() as u64))?;
    out.flush()?;
    println!(
        "Native summary: {} days; {} monthly all-pulse histograms; {} held-out Geminids",
        files.len(),
        plot["months"].as_array().unwrap().len(),
        meteors.len()
    );
    Ok(())
}
