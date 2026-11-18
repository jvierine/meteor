//! Sidecar validation with native HDF5, including legacy-reference comparisons.
use anyhow::{ensure, Result};
use clap::Parser;
use num_complex::Complex64 as C;
use std::path::PathBuf;
#[derive(Parser)]
struct Args {
    file: PathBuf,
    #[arg(long)]
    compare: Option<PathBuf>,
}
fn main() -> Result<()> {
    let args = Args::parse();
    let h = hdf5::File::open(&args.file)?;
    let raw = h.dataset("raw_cross_correlation")?.read_raw::<C>()?;
    let phase = h.dataset("cross_phase_rad")?.read_raw::<f64>()?;
    let valid = h.dataset("baseline_valid")?.read_raw::<bool>()?;
    let snr = h.dataset("snr_linear")?.read_raw::<f64>()?;
    let offsets = h.dataset("event_pulse_offset")?.read_raw::<u64>()?;
    let names = maarsy_native::study::io::strings(&h.dataset("event_name")?)?;
    let epochs = h.dataset("event_epoch_unix_s")?.read_raw::<f64>()?;
    let shape = h.dataset("cross_phase_rad")?.shape();
    ensure!(
        shape.len() == 2 && shape[0] == snr.len(),
        "phase/SNR alignment"
    );
    ensure!(
        raw.len() == phase.len() && valid.len() == phase.len(),
        "visibility dimensions"
    );
    ensure!(
        offsets.len() == names.len() + 1
            && epochs.len() == names.len()
            && offsets[0] == 0
            && *offsets.last().unwrap() as usize == snr.len(),
        "event offset alignment"
    );
    ensure!(
        offsets.windows(2).all(|w| w[1] >= w[0]),
        "nonmonotonic offsets"
    );
    ensure!(snr.iter().all(|v| v.is_finite() && *v > 0.), "invalid SNR");
    let mut max_phase_error = 0f64;
    for i in 0..raw.len() {
        if valid[i] {
            max_phase_error = max_phase_error.max((raw[i].arg() - phase[i]).abs());
        } else {
            ensure!(phase[i].is_nan(), "invalid phase must be NaN");
        }
    }
    ensure!(
        max_phase_error < 5e-7,
        "raw phase mismatch {max_phase_error}"
    );
    if let Some(path) = args.compare {
        let previous = hdf5::File::open(&path)?;
        ensure!(
            maarsy_native::study::io::strings(&previous.dataset("event_name")?)? == names,
            "event membership mismatch"
        );
        let a = previous.dataset("raw_cross_correlation")?.read_raw::<C>()?;
        let b = previous.dataset("snr_linear")?.read_raw::<f64>()?;
        ensure!(a == raw && b == snr, "raw cross-correlations/SNR changed");
        for key in [
            "event_pulse_offset",
            "source_row_index",
            "pulse_index",
            "event_index",
        ] {
            ensure!(
                previous.dataset(key)?.read_raw::<i64>()? == h.dataset(key)?.read_raw::<i64>()?,
                "{key} mismatch"
            );
        }
        for key in ["old_imaging_retained", "original_trajectory_retained"] {
            ensure!(
                previous.dataset(key)?.read_raw::<bool>()? == h.dataset(key)?.read_raw::<bool>()?,
                "{key} mismatch"
            );
        }
    }
    println!(
        "{}",
        serde_json::json!({"file":args.file,"events":names.len(),"pulses":snr.len(),"baselines":shape[1],"maximum_phase_error_rad":max_phase_error,"validated":"Rust HDF5 reader, raw phase reconstruction, SNR, event membership and masks"})
    );
    Ok(())
}
