//! Publish a compact monthly calibration using native HDF5 only.
#[cfg(feature = "pipeline")]
mod pipeline {
    use anyhow::{ensure, Context, Result};
    use clap::Parser;
    use maarsy_native::study::io;
    use std::path::{Path, PathBuf};

    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        root: PathBuf,
    }

    pub fn publish(input: &Path, root: &Path) -> Result<PathBuf> {
        let source = hdf5::File::open(input)?;
        ensure!(source.dataset("calibration_accepted")?.read_scalar::<bool>()?, "refusing to publish a rejected calibration");
        let reference = source.dataset("phase_reference_channel")?.read_scalar::<i32>()?;
        ensure!(reference == 3, "calibration must have the sole common reference C");
        let days = io::strings(&source.dataset("observation_days")?)?;
        ensure!(!days.is_empty(), "missing observation dates");
        for day in &days {
            ensure!(day.len() == 8 && day.bytes().all(|c| c.is_ascii_digit()), "invalid observation date");
            chrono::NaiveDate::parse_from_str(day, "%Y%m%d")?;
            ensure!(day[..6] == days[0][..6], "a monthly calibration cannot mix months");
        }
        let phase = source.dataset("phase_correction_rad")?.read_raw::<f64>()?;
        let original = source.dataset("reference_phase_deg")?.read_raw::<f64>()?;
        let updated = source.dataset("updated_phase_deg")?.read_raw::<f64>()?;
        ensure!([&phase, &original, &updated].iter().all(|p| p.len() == 16 && p.iter().all(|v| v.is_finite())), "invalid channel phases");
        ensure!(phase[3].abs() < 1e-12, "reference C has a nonzero correction");
        ensure!(phase.iter().zip(&original).zip(&updated).all(|((d, o), u)| (o + d.to_degrees() - u).abs() < 1e-8), "inconsistent phase units or applied corrections");
        let commit = source.attr("source_commit")?.read_scalar::<hdf5::types::VarLenUnicode>()?.as_str().to_owned();
        ensure!(commit.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-'), "invalid source version");
        let folder = root.join(&days[0][..4]).join(&days[0][4..6]);
        std::fs::create_dir_all(&folder)?;
        let filename = format!("phase_calibration_{}_{}.h5", days.join("_"), &commit[..commit.len().min(8)]);
        let version = folder.join(filename);
        let current = folder.join("phase_calibration.h5");
        ensure!(!version.exists() && !current.exists(), "monthly calibration already exists; refusing to overwrite {}", current.display());
        let temp = folder.join(format!(".phase_calibration_{}.partial.h5", std::process::id()));
        let h = hdf5::File::create(&temp)?;
        io::text_attr(&h, "schema", "maarsy-monthly-phase-calibration-v1")?;
        io::text_attr(&h, "source_result", &input.canonicalize()?.to_string_lossy())?;
        io::text_attr(&h, "source_commit", &commit)?;
        io::text_attr(&h, "created_utc", &chrono::Utc::now().to_rfc3339())?;
        io::text_attr(&h, "phase_convention", "raw cross phase = arg(z_a*conj(z_b)); corrected phase = raw phase + updated_phase_b - updated_phase_a")?;
        io::text_attr(&h, "unfitted_channels", "only fitted_channel_indices have new independent estimates; C is fixed to zero correction; all other channels retain the original reference table")?;
        io::scalar(&h, "calibration_accepted", &true)?;
        io::calibration_exclusions(&source, &h)?;
        io::scalar(&h, "phase_reference_channel", &reference)?;
        io::text_data(&h, "observation_days", &days)?;
        io::data(&h, "channel_index", &(0_i32..16).collect::<Vec<_>>(), &[16])?;
        io::data(&h, "active_channel_indices", &[1_i32, 2, 3, 4, 5, 6, 7, 9, 10, 15], &[10])?;
        io::data(&h, "fitted_channel_indices", &[1_i32, 2, 4, 5, 6, 7, 9, 10, 15], &[9])?;
        io::data(&h, "phase_correction_rad", &phase, &[16])?;
        io::data(&h, "phase_correction_deg", &phase.iter().map(|v| v.to_degrees()).collect::<Vec<_>>(), &[16])?;
        io::data(&h, "reference_phase_deg", &original, &[16])?;
        io::data(&h, "updated_phase_deg", &updated, &[16])?;
        for name in ["mean_main_lobe_coherence_snr_weighted_before_after", "mean_main_lobe_coherence_unweighted_before_after", "mean_anemone_imaging_coherence_before_after", "complex_phase_cost_before_after", "template_center_before_internal_lm", "template_center_after_internal_lm", "main_lobe_gain_cutoff_db", "search_extent_per_axis_deg"] {
            let dataset = source.dataset(name)?;
            if dataset.shape().is_empty() {
                io::scalar(&h, name, &dataset.read_scalar::<f64>()?)?;
            } else {
                io::data(&h, name, &dataset.read_raw::<f64>()?, &dataset.shape())?;
            }
        }
        for name in ["calibration", "acceptance_rule", "main_lobe_coherence_definition", "axis_convention"] {
            let text = source.attr(name)?.read_scalar::<hdf5::types::VarLenUnicode>()?;
            io::text_attr(&h, name, text.as_str())?;
        }
        let events = io::strings(&source.dataset("event_name")?)?;
        let counts: Vec<_> = days.iter().map(|day| events.iter().filter(|e| e.starts_with(day)).count() as u64).collect();
        io::data(&h, "accepted_events_per_date", &counts, &[counts.len()])?;
        io::scalar(&h, "accepted_events", &(events.len() as u64))?;
        io::scalar(&h, "valid_pulses", &(source.dataset("snr_linear")?.size() as u64))?;
        io::scalar(&h, "calibration_pulses", &source.dataset("calibration_pulses")?.read_scalar::<u64>()?)?;
        h.flush()?;
        drop(h);
        // Exclusive hard links publish complete files without replacing an older calibration.
        std::fs::hard_link(&temp, &version)?;
        std::fs::remove_file(&temp)?;
        std::fs::hard_link(&version, &current)?;
        Ok(current)
    }

    pub fn run() -> Result<()> {
        let args = Args::parse();
        let path = publish(&args.input, &args.root).context("monthly calibration publication")?;
        let h = hdf5::File::open(&path)?;
        println!("Published {} ({} events, common reference C)", path.display(), h.dataset("accepted_events")?.read_scalar::<u64>()?);
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn rejected_calibration_is_not_published() {
            let dir = std::env::temp_dir().join(format!("maarsy-publish-rejected-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let input = dir.join("input.h5");
            {
                let h = hdf5::File::create(&input).unwrap();
                io::scalar(&h, "calibration_accepted", &false).unwrap();
            }
            assert!(publish(&input, &dir.join("archive")).is_err());
            assert!(!dir.join("archive").exists());
            std::fs::remove_dir_all(dir).unwrap();
        }
    }
}

#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> { pipeline::run() }

#[cfg(not(feature = "pipeline"))]
fn main() { eprintln!("Build with --features pipeline"); std::process::exit(2); }
