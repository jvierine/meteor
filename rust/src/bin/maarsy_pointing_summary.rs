//! Native HDF5 monthly summary for later calibration-drift work.
use anyhow::{ensure, Result};
use maarsy_native::study::io;
use serde_json::Value;
fn main() -> Result<()> {
    let root = std::path::PathBuf::from(std::env::args().nth(1).expect("results folder"));
    let mut folders: Vec<_> = std::fs::read_dir(&root)?
        .filter_map(|e| e.ok().map(|v| v.path()))
        .filter(|p| p.join("complete.json").is_file())
        .collect();
    folders.sort();
    let mut days = Vec::new();
    let mut counts = Vec::new();
    let mut pulses = Vec::new();
    let mut phase = Vec::new();
    let mut pointing = Vec::new();
    let mut residual = Vec::new();
    let mut changes = Vec::new();
    for p in folders {
        let c: Value = serde_json::from_slice(&std::fs::read(p.join("complete.json"))?)?;
        let s: Value = serde_json::from_slice(&std::fs::read(p.join("plot_spec.json"))?)?;
        days.push(c["day"].as_str().unwrap().to_string());
        counts.push(c["events"].as_u64().unwrap());
        pulses.push(c["pulses"].as_u64().unwrap());
        changes.push(c["branch_changes_after_recalibration"].as_u64().unwrap());
        for (key, dest) in [
            ("phase_deg", &mut phase),
            ("pointing_correction_deg", &mut pointing),
            ("residual_center_deg", &mut residual),
        ] {
            dest.extend(
                s[key]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap()),
            );
        }
    }
    let manifest = hdf5::File::open(root.join("manifest.h5"))?;
    let expected = io::strings(&manifest.dataset("day")?)?;
    ensure!(days == expected, "completed day list differs from manifest");
    let tmp = root.join("monthly_summary.partial.h5");
    let h = hdf5::File::create(&tmp)?;
    io::text_data(&h, "day", &days)?;
    io::data(&h, "accepted_events", &counts, &[days.len()])?;
    io::data(&h, "valid_pulses", &pulses, &[days.len()])?;
    io::data(&h, "phase_correction_deg", &phase, &[days.len(), 16])?;
    io::data(
        &h,
        "pointing_correction_east_north_deg",
        &pointing,
        &[days.len(), 2],
    )?;
    io::data(
        &h,
        "residual_center_east_north_deg",
        &residual,
        &[days.len(), 2],
    )?;
    io::data(
        &h,
        "branch_changes_after_recalibration",
        &changes,
        &[days.len()],
    )?;
    io::text_attr(&h,"scope","pointing-gradient calibration only; not unrestricted independent channel phase solutions; original baseline phase calibration retained")?;
    h.flush()?;
    drop(h);
    std::fs::rename(tmp, root.join("monthly_summary.h5"))?;
    println!(
        "{}",
        serde_json::json!({"days":days.len(),"first":days.first(),"last":days.last(),"events":counts.iter().sum::<u64>(),"pulses":pulses.iter().sum::<u64>(),"branch_changes_after_recalibration":changes.iter().sum::<u64>()})
    );
    Ok(())
}
