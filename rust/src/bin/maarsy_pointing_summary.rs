//! Native HDF5 monthly summary for later calibration-drift work.
use anyhow::{ensure, Result};
use maarsy_native::study::io;
use serde_json::Value;
fn main() -> Result<()> {
    let root = std::path::PathBuf::from(std::env::args().nth(1).expect("results folder"));
    let windows = root.join("window_plan.h5").is_file();
    let mut expected = if windows {
        let h = hdf5::File::open(root.join("window_plan.h5"))?;
        let days = io::strings(&h.dataset("days")?)?;
        ensure!(days.len() % 2 == 0, "incomplete window plan");
        days.chunks_exact(2)
            .map(|d| format!("{}_{}", d[0], d[1]))
            .collect::<Vec<_>>()
    } else {
        let h = hdf5::File::open(root.join("manifest.h5"))?;
        io::strings(&h.dataset("day")?)?
    };
    expected.sort();
    let mut folders: Vec<_> = if windows {
        expected
            .iter()
            .map(|key| root.join(key).join("calibration").join(key))
            .collect()
    } else {
        std::fs::read_dir(&root)?
            .filter_map(|e| e.ok().map(|v| v.path()))
            .filter(|p| p.join("complete.json").is_file())
            .collect()
    };
    folders.sort();
    let mut days = Vec::new();
    let mut counts = Vec::new();
    let mut pulses = Vec::new();
    let mut phase = Vec::new();
    let mut pointing = Vec::new();
    let mut residual = Vec::new();
    let mut changes = Vec::new();
    let mut image_coherence = Vec::new();
    let mut phase_coherence = Vec::new();
    for p in folders {
        if windows {
            let h = hdf5::File::open(p.join("positions.h5"))?;
            ensure!(
                h.dataset("phase_reference_channel")?.read_scalar::<i32>()? == 3,
                "window must use common reference C"
            );
        }
        let c: Value = serde_json::from_slice(&std::fs::read(p.join("complete.json"))?)?;
        let s: Value = serde_json::from_slice(&std::fs::read(p.join("plot_spec.json"))?)?;
        days.push(c["day"].as_str().unwrap().to_string());
        counts.push(c["events"].as_u64().unwrap());
        pulses.push(c["pulses"].as_u64().unwrap());
        changes.push(c["branch_changes_after_recalibration"].as_u64().unwrap());
        for (key, dest) in [
            ("mean_imaging_coherence_before_after", &mut image_coherence),
            ("mean_phase_cosine_before_after", &mut phase_coherence),
        ] {
            for i in 0..2 {
                dest.push(c[key][i].as_f64().unwrap_or(f64::NAN));
            }
        }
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
    ensure!(days == expected, "completed day list differs from manifest");
    let name = if windows {
        "window_summary"
    } else {
        "monthly_summary"
    };
    let tmp = root.join(format!("{name}.partial.h5"));
    let h = hdf5::File::create(&tmp)?;
    io::text_data(&h, "day", &days)?;
    io::data(&h, "accepted_events", &counts, &[days.len()])?;
    io::data(&h, "valid_pulses", &pulses, &[days.len()])?;
    io::data(&h, "phase_correction_deg", &phase, &[days.len(), 16])?;
    io::data(
        &h,
        "mean_imaging_coherence_before_after",
        &image_coherence,
        &[days.len(), 2],
    )?;
    io::data(
        &h,
        "mean_phase_cosine_before_after",
        &phase_coherence,
        &[days.len(), 2],
    )?;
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
    io::text_attr(
        &h,
        "scope",
        if windows {
            "independent antenna phase calibration of consecutive-day windows; sole reference C; connected cross-array baselines; zenith beam constraint"
        } else {
            "pointing-gradient calibration only; not unrestricted independent channel phase solutions; original baseline phase calibration retained"
        },
    )?;
    h.flush()?;
    drop(h);
    std::fs::rename(tmp, root.join(format!("{name}.h5")))?;
    println!(
        "{}",
        serde_json::json!({"days":days.len(),"first":days.first(),"last":days.last(),"events":counts.iter().sum::<u64>(),"pulses":pulses.iter().sum::<u64>(),"branch_changes_after_recalibration":changes.iter().sum::<u64>()})
    );
    Ok(())
}
