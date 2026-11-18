//! Plan bounded two-day calibration windows; HDF5 is the persistent manifest.
use anyhow::{ensure, Context, Result};
use clap::Parser;
use maarsy_native::study::io;
use std::{collections::BTreeMap, path::PathBuf};
#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "/mnt/data/juha/maarsy")]
    root: PathBuf,
    #[arg(long,num_args=1..)]
    months: Vec<String>,
    #[arg(long)]
    output: PathBuf,
}
fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !args.months.is_empty() && args.months.len() <= 6,
        "choose 1--6 months for the next bounded batch"
    );
    let mut pairs = Vec::new();
    let mut counts = Vec::new();
    for month in &args.months {
        ensure!(
            month.len() == 6 && month.bytes().all(|b| b.is_ascii_digit()),
            "invalid month"
        );
        let folder = args.root.join(&month[..4]).join(&month[4..]);
        let h = hdf5::File::open(folder.join("kep_collect.h5")).with_context(|| month.clone())?;
        let mut days = BTreeMap::<String, usize>::new();
        for name in io::strings(&h.dataset("fn")?)? {
            let name = std::path::Path::new(&name)
                .file_name()
                .context("filename")?
                .to_string_lossy();
            if name.len() >= 8 && name.starts_with(month) {
                *days.entry(name[..8].into()).or_default() += 1;
            }
        }
        let mut candidates = Vec::new();
        for (day, &count) in &days {
            let date = chrono::NaiveDate::parse_from_str(day, "%Y%m%d")?;
            let next = date
                .succ_opt()
                .context("date overflow")?
                .format("%Y%m%d")
                .to_string();
            if let Some(&other) = days.get(&next) {
                if count >= 100 && other >= 100 {
                    candidates.push((
                        (day[6..].parse::<i32>()? - 15).abs(),
                        day.clone(),
                        next,
                        count,
                        other,
                    ));
                }
            }
        }
        candidates.sort();
        let (_, a, b, na, nb) = candidates.into_iter().next().with_context(|| {
            format!("{month}: no consecutive days with at least 100 catalogue entries each")
        })?;
        pairs.extend([a, b]);
        counts.extend([na as u64, nb as u64]);
    }
    if let Some(p) = args.output.parent() {
        std::fs::create_dir_all(p)?;
    }
    let h = hdf5::File::create(&args.output)?;
    io::text_data(&h, "days", &pairs)?;
    io::data(&h, "catalogue_events", &counts, &[args.months.len(), 2])?;
    io::text_data(&h, "months", &args.months)?;
    io::text_attr(&h,"selection","pair starting closest to the 15th, within month; >=100 catalogue entries each day; raw stage independently enforces current acceptance")?;
    h.flush()?;
    for pair in pairs.chunks_exact(2) {
        println!("{} {}", pair[0], pair[1]);
    }
    Ok(())
}
