//! Recover homogeneous full-array samples without relaxing the UD3 mode guard.
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    use anyhow::{ensure, Context};
    use clap::Parser;
    use maarsy_native::study::io;
    use std::{
        collections::{BTreeMap, BTreeSet},
        io::{BufRead, BufReader, Read},
        path::{Path, PathBuf},
    };

    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        source_root: PathBuf,
        #[arg(long)]
        processed_root: PathBuf,
        #[arg(long)]
        plan: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, num_args=1..)]
        months: Vec<String>,
    }
    fn header(path: &Path) -> anyhow::Result<BTreeMap<String, String>> {
        let path = if path.exists() {
            path.to_path_buf()
        } else {
            path.with_extension("ud3.bz2")
        };
        let file =
            std::fs::File::open(&path).with_context(|| format!("raw header {}", path.display()))?;
        let input: Box<dyn Read> = if path.extension().is_some_and(|e| e == "bz2") {
            Box::new(bzip2::read::MultiBzDecoder::new(file))
        } else {
            Box::new(file)
        };
        let mut fields = BTreeMap::new();
        for line in BufReader::new(input).lines().take(512) {
            let line = line?;
            let mut words = line.split_whitespace();
            let key = words.next().unwrap_or("");
            if key == "DATA" {
                return Ok(fields);
            }
            fields.insert(key.into(), words.collect::<Vec<_>>().join(" "));
        }
        anyhow::bail!("missing DATA marker in raw header")
    }
    let args = Args::parse();
    ensure!(
        !args.output.exists(),
        "recovery output already exists; choose a new directory"
    );
    let plan = hdf5::File::open(&args.plan)?;
    let months = io::strings(&plan.dataset("months")?)?;
    let days = io::strings(&plan.dataset("days")?)?;
    let offsets = plan.dataset("day_offset")?.read_raw::<u64>()?;
    let mut new_months = Vec::new();
    let mut new_days = Vec::new();
    let mut new_offsets = vec![0_u64];
    let mut new_counts = Vec::new();
    let mut jobs = Vec::new();
    for month in &args.months {
        let index = months
            .iter()
            .position(|m| m == month)
            .context("month absent from original plan")?;
        let selected = &days[offsets[index] as usize..offsets[index + 1] as usize];
        let source = args.source_root.join(&month[..4]).join(&month[4..]);
        let processed = args.processed_root.join(&month[..4]).join(&month[4..]);
        let h = hdf5::File::open(source.join("kep_collect.h5"))?;
        let mut kept = BTreeSet::new();
        let mut excluded = Vec::new();
        let mut modes = Vec::new();
        let mut comments = Vec::new();
        let mut reasons = Vec::new();
        let mut source_count = 0_u64;
        for path in io::strings(&h.dataset("fn")?)? {
            let name = Path::new(&path)
                .file_name()
                .context("event filename")?
                .to_string_lossy()
                .to_string();
            if !selected.iter().any(|d| name.starts_with(d)) {
                continue;
            }
            let original = hdf5::File::open(source.join(&name))?;
            if !original.dataset("do_orbit")?.read_scalar::<bool>()? {
                continue;
            }
            source_count += 1;
            let product = processed.join(&name);
            if product.is_file() {
                let product = hdf5::File::open(&product)?;
                ensure!(
                    product.dataset("do_orbit")?.read_scalar::<bool>()?,
                    "processed event is not accepted"
                );
                ensure!(
                    product.dataset("pairs")?.shape() == [27, 2],
                    "processed event lacks common-reference baselines"
                );
                kept.insert(name);
            } else {
                let fields =
                    header(&source.join(name.strip_suffix(".h5").context("event suffix")?))?;
                let mode = fields.get("EXPTAG").context("missing EXPTAG")?;
                ensure!(
                    mode != "meso017",
                    "missing standard-mode measurement {name}; must reprocess rather than exclude"
                );
                excluded.push(name);
                modes.push(mode.clone());
                comments.push(fields.get("COMMENT").cloned().unwrap_or_default());
                reasons.push("non-meso017 experiment; incompatible with the full-array zenith beam calibration".to_string());
            }
        }
        ensure!(kept.len() >= 20, "too few standard-mode events for {month}");
        let folder = args.output.join("raw").join(&month[..4]).join(&month[4..]);
        std::fs::create_dir_all(&folder)?;
        let mut names = Vec::new();
        for name in &kept {
            let dest = folder.join(name);
            if std::fs::hard_link(processed.join(name), &dest).is_err() {
                std::fs::copy(processed.join(name), &dest)?;
            }
            names.push(dest.canonicalize()?.to_string_lossy().to_string());
        }
        let dates: Vec<_> = kept
            .iter()
            .map(|n| n[..8].to_string())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let catalogue = hdf5::File::create(folder.join("kep_collect.h5"))?;
        io::text_data(&catalogue, "fn", &names)?;
        io::text_data(&catalogue, "requested_observation_days", selected)?;
        io::text_data(&catalogue, "observation_days", &dates)?;
        io::text_data(&catalogue, "excluded_event_name", &excluded)?;
        io::text_data(&catalogue, "excluded_experiment_tag", &modes)?;
        io::text_data(&catalogue, "excluded_experiment_comment", &comments)?;
        io::text_data(&catalogue, "excluded_reason", &reasons)?;
        io::scalar(&catalogue, "accepted_source_events", &source_count)?;
        io::scalar(&catalogue, "excluded_events", &(excluded.len() as u64))?;
        io::text_attr(&catalogue,"selection","original accepted catalogue events on the original calendar dates; retain all successfully regenerated meso017 common-reference measurements; exclude only explicitly identified other experiment tags; no changes to pulse masks or numerical processing")?;
        catalogue.flush()?;
        jobs.push(format!("{month} {}", dates.join(" ")));
        new_months.push(month.clone());
        for date in dates {
            new_counts.push(kept.iter().filter(|n| n.starts_with(&date)).count() as u64);
            new_days.push(date);
        }
        new_offsets.push(new_days.len() as u64);
        println!(
            "{}",
            serde_json::json!({"month":month,"source_events":source_count,"retained_events":kept.len(),"excluded_events":excluded,"excluded_modes":modes,"sample_dates":&new_days[*new_offsets.get(new_offsets.len()-2).unwrap() as usize..]})
        );
    }
    ensure!(
        new_months.len() == args.months.len(),
        "incomplete month recovery"
    );
    let h = hdf5::File::create(args.output.join("monthly_plan.h5"))?;
    io::text_data(&h, "months", &new_months)?;
    io::text_data(&h, "days", &new_days)?;
    io::data(&h, "day_offset", &new_offsets, &[new_offsets.len()])?;
    io::data(&h, "catalogue_events", &new_counts, &[new_counts.len()])?;
    h.flush()?;
    std::fs::write(args.output.join("monthly.jobs"), jobs.join("\n") + "\n")?;
    for month in new_months {
        std::fs::write(args.output.join("raw").join(format!("{month}.ready")), b"")?;
    }
    Ok(())
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    eprintln!("Build with --features pipeline");
    std::process::exit(2);
}
