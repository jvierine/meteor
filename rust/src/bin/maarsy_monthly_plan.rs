//! Four calendar-spaced observing dates per available archive month.
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    use anyhow::{ensure, Context};
    use chrono::Datelike;
    use clap::Parser;
    use maarsy_native::study::io;
    use std::{collections::BTreeMap, path::PathBuf};
    #[derive(Parser)]
    struct Args {
        #[arg(long)] root: PathBuf,
        #[arg(long)] output: PathBuf,
    }
    let args = Args::parse();
    let mut folders = BTreeMap::new();
    for year in std::fs::read_dir(&args.root)? {
        let year = year?.path();
        let name = year.file_name().unwrap().to_string_lossy();
        if name.len() != 4 || !name.bytes().all(|c| c.is_ascii_digit()) || !year.is_dir() { continue; }
        for month in std::fs::read_dir(&year)? {
            let month = month?.path();
            let m = month.file_name().unwrap().to_string_lossy();
            if m.len() == 2 && m.bytes().all(|c| c.is_ascii_digit()) && month.join("kep_collect.h5").is_file() {
                folders.insert(format!("{name}{m}"), month.clone());
            }
        }
    }
    let mut months = Vec::new();
    let mut dates = Vec::new();
    let mut counts = Vec::new();
    let mut offsets = vec![0_u64];
    for (month, folder) in folders {
        let h = hdf5::File::open(folder.join("kep_collect.h5"))?;
        let mut days = BTreeMap::<String, u64>::new();
        for name in io::strings(&h.dataset("fn")?)? {
            let name = std::path::Path::new(&name).file_name().context("event name")?.to_string_lossy();
            if name.len() >= 8 && name.starts_with(&month) { *days.entry(name[..8].into()).or_default() += 1; }
        }
        if days.is_empty() { eprintln!("{month}: empty catalogue, no calibration possible"); continue; }
        let first = chrono::NaiveDate::parse_from_str(&format!("{month}01"), "%Y%m%d")?;
        let mut last = first;
        while last.succ_opt().unwrap().month() == first.month() { last = last.succ_opt().unwrap(); }
        let mut chosen: Vec<String> = Vec::new();
        for i in 0..4 {
            let target = ((i as f64 + 0.5) * last.day() as f64 / 4.).floor() as i32 + 1;
            let candidate = days.iter().filter(|(d, _)| !chosen.contains(*d)).min_by_key(|(d, n)| {
                let day = d[6..].parse::<i32>().unwrap();
                ((day - target).abs(), std::cmp::Reverse(**n), (*d).clone())
            });
            if let Some((day, _)) = candidate { chosen.push(day.clone()); }
        }
        chosen.sort();
        ensure!(!chosen.is_empty(), "empty month selection");
        println!("{} {}", month, chosen.join(" "));
        for day in chosen { counts.push(days[&day]); dates.push(day); }
        offsets.push(dates.len() as u64);
        months.push(month);
    }
    if let Some(parent) = args.output.parent() { std::fs::create_dir_all(parent)?; }
    let h = hdf5::File::create(&args.output)?;
    io::text_data(&h, "months", &months)?;
    io::text_data(&h, "days", &dates)?;
    io::data(&h, "day_offset", &offsets, &[offsets.len()])?;
    io::data(&h, "catalogue_events", &counts, &[counts.len()])?;
    io::text_attr(&h, "selection", "distinct available dates nearest the four calendar-quarter midpoints; all catalogue meteors; months with fewer than four dates retain all available dates; empty months cannot be calibrated")?;
    h.flush()?;
    Ok(())
}
#[cfg(not(feature = "pipeline"))]
fn main() { eprintln!("Build with --features pipeline"); std::process::exit(2); }
