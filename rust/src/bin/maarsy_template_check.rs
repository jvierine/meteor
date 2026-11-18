//! Fast registration check using existing directions, without redoing imaging.
use anyhow::Result;
use maarsy_native::study::calibration::template_peak;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let h = hdf5::File::open(&args[1])?;
    let snr = h.dataset("snr_linear")?.read_raw::<f64>()?;
    let held = h.dataset("heldout_pulse")?.read_raw::<bool>()?;
    for subset in [false, true] {
        let weights: Vec<_> = snr
            .iter()
            .zip(&held)
            .map(|(&w, &v)| if v == subset { w } else { 0. })
            .collect();
        for name in ["before", "after"] {
            let p = h.dataset(name)?.read_raw::<f64>()?;
            let peak = template_peak(&p, &weights, std::path::Path::new(&args[2]))?;
            println!(
                "{}",
                serde_json::json!({"heldout":subset,"variant":name,"east_north_deg":peak.map(|v|(-v).asin().to_degrees())})
            );
        }
    }
    Ok(())
}
