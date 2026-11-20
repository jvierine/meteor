//! Preserve every column of Daniel's earlier catalogue in the new WMPL export.
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    use anyhow::{ensure, Context, Result};
    use clap::Parser;
    use hdf5::{types::VarLenUnicode, File};
    use maarsy_native::study::io;
    use sha2::{Digest, Sha256};
    use std::{
        collections::{BTreeSet, HashMap},
        io::Read,
        path::{Path, PathBuf},
        str::FromStr,
    };
    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        legacy: PathBuf,
        #[arg(long)]
        output: PathBuf,
    }
    fn id(s: &str) -> String {
        Path::new(s)
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned()
    }
    fn text(ds: &hdf5::Dataset, key: &str, value: &str) -> Result<()> {
        ds.new_attr::<VarLenUnicode>()
            .shape(())
            .create(key)?
            .write_scalar(&VarLenUnicode::from_str(value)?)?;
        Ok(())
    }
    fn same(a: f64, b: f64) -> bool {
        a == b || (a.is_nan() && b.is_nan())
    }
    let a = Args::parse();
    ensure!(
        !a.output.exists(),
        "refusing to overwrite an existing delivery"
    );
    let partial = a.output.with_extension("partial.h5");
    ensure!(!partial.exists(), "partial delivery already exists");
    let current = File::open(&a.input)?;
    ensure!(
        current
            .attr("status")?
            .read_scalar::<VarLenUnicode>()?
            .as_str()
            == "complete"
    );
    let new_ids = io::strings(&current.dataset("event_id")?)?;
    let legacy = File::open(&a.legacy)?;
    let keys: BTreeSet<_> = legacy.member_names()?.into_iter().collect();
    let expected: BTreeSet<_> = [
        "event_id",
        "kepler",
        "kepler_std",
        "kepler_epoch_unix_second",
        "mass_to_area_kg_per_m2",
    ]
    .map(str::to_owned)
    .into_iter()
    .collect();
    ensure!(
        keys == expected,
        "legacy schema changed; do not omit its extra columns"
    );
    let old_ids = io::strings(&legacy.dataset("event_id")?)?;
    let mut index = HashMap::new();
    for (row, name) in old_ids.iter().enumerate() {
        ensure!(
            index.insert(id(name), row).is_none(),
            "duplicate legacy event ID"
        );
    }
    let rows: Vec<_> = new_ids
        .iter()
        .map(|name| index.get(&id(name)).map(|&r| r as i64).unwrap_or(-1))
        .collect();
    let n = rows.len();
    let matched = rows.iter().filter(|&&r| r >= 0).count();
    ensure!(matched > 0, "no legacy events match");
    let mut digest = Sha256::new();
    let mut source = std::io::BufReader::new(std::fs::File::open(&a.legacy)?);
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let len = source.read(&mut buf)?;
        if len == 0 {
            break;
        }
        digest.update(&buf[..len]);
    }
    let hash = format!("{:x}", digest.finalize());
    drop(current);
    std::fs::copy(&a.input, &partial).context("copy derived WMPL product for atomic packaging")?;
    let out = File::open_rw(&partial)?;
    let g = out.create_group("legacy_catalogue")?;
    io::data(&g, "source_row", &rows, &[n])?;
    let present: Vec<u8> = rows.iter().map(|&r| u8::from(r >= 0)).collect();
    io::data(&g, "present", &present, &[n])?;
    let original_ids: Vec<_> = rows
        .iter()
        .map(|&r| {
            if r < 0 {
                String::new()
            } else {
                old_ids[r as usize].clone()
            }
        })
        .collect();
    io::text_data(&g, "event_id", &original_ids)?;
    for key in [
        "kepler",
        "kepler_std",
        "kepler_epoch_unix_second",
        "mass_to_area_kg_per_m2",
    ] {
        let ds = legacy.dataset(key)?;
        let mut shape = ds.shape();
        ensure!(shape[0] == old_ids.len());
        let width: usize = shape[1..].iter().product();
        let all = ds.read_raw::<f64>()?;
        let mut values = vec![f64::NAN; n * width];
        for (i, &r) in rows.iter().enumerate() {
            if r >= 0 {
                values[i * width..(i + 1) * width]
                    .copy_from_slice(&all[r as usize * width..(r as usize + 1) * width]);
            }
        }
        shape[0] = n;
        io::data(&g, key, &values, &shape)?;
        ensure!(
            g.dataset(key)?
                .read_raw::<f64>()?
                .iter()
                .zip(&values)
                .all(|(&x, &y)| same(x, y)),
            "legacy round-trip mismatch: {key}"
        );
        out.link_hard(&format!("legacy_catalogue/{key}"), key)?;
    }
    out.link_hard("legacy_catalogue/event_id", "legacy_event_id")?;
    out.link_hard("legacy_catalogue/present", "legacy_catalogue_present")?;
    text(&g.dataset("kepler")?,"definition","Unchanged earlier catalogue: [a_AU,e,i_deg,argperi_deg,node_deg,true_anomaly_deg]; at legacy kepler_epoch_unix_second, NOT the new WMPL detection epoch. Use wmpl_kep for detection-reference elements.")?;
    text(&g.dataset("kepler_std")?,"definition","Unchanged marginal standard deviations from the legacy export; not a full orbital covariance; do not substitute for new WMPL uncertainties.")?;
    text(&g.dataset("kepler_epoch_unix_second")?,"definition","Unchanged legacy orbital epoch, Unix UTC seconds; may precede radar detection. New detection epoch is wmpl_detection_time_unix.")?;
    text(&g.dataset("mass_to_area_kg_per_m2")?,"definition","Original export value retained unchanged. Earlier exporter wrote rho_m*r under this label; spherical m/A is (4/3)*rho_m*r. The separate new mass_to_area_kg_m2 comes from the current archived fit, not necessarily the same fit revision as this older release.")?;
    io::text_attr(&g, "source_file", &a.legacy.to_string_lossy())?;
    io::text_attr(&g, "source_sha256", &hash)?;
    io::text_attr(&g,"publication","https://zenodo.org/records/17139689; sent to Daniel Kastinen 2026-01-14, Sent Items UID 45977")?;
    io::text_attr(&g,"alignment","Rows align with the new root event_id using exact filename IDs. present=0 and source_row=-1 mean absent from old catalogue; numeric fields NaN and original event_id empty. No current events discarded. Legacy full paths are retained in this group's event_id.")?;
    io::scalar(&g, "matched_event_count", &(matched as u64))?;
    io::scalar(&g, "missing_event_count", &((n - matched) as u64))?;
    io::text_attr(&out,"legacy_note","All five columns of Daniel's earlier catalogue are preserved in legacy_catalogue, aligned to the current November/December sample. Four original numerical names are also root hard-link aliases. Legacy epochs and definitions are not replaced by WMPL results. New calculations use the archived detection-reference ECEF state; legacy orbital fields do not change that state.")?;
    let output_ids = io::strings(&out.dataset("event_id")?)?;
    ensure!(output_ids == new_ids && out.dataset("state_ecef")?.shape() == vec![n, 6]);
    out.flush()?;
    drop(out);
    std::fs::rename(partial, &a.output)?;
    let check = File::open(&a.output)?;
    fn list(g: &hdf5::Group, prefix: &str, lines: &mut Vec<String>) -> Result<()> {
        for key in g.member_names()? {
            if let Ok(ds) = g.dataset(&key) {
                lines.push(format!("{prefix}{key} {:?}", ds.shape()));
            } else {
                list(&g.group(&key)?, &format!("{prefix}{key}/"), lines)?;
            }
        }
        Ok(())
    }
    let mut lines = vec![];
    list(&check, "", &mut lines)?;
    std::fs::write(
        a.output.with_extension("keys.txt"),
        format!("{}\n", lines.join("\n")),
    )?;
    println!("COMPLETE {}: {n} current events; {matched} matched legacy records; {} absent from legacy; all original columns preserved; legacy SHA256 {hash}",a.output.display(),n-matched);
    Ok(())
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    panic!("enable pipeline");
}
