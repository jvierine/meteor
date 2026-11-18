//! Numerical audit of native raw regeneration against stored observables.
use anyhow::{ensure, Result};
use num_complex::Complex64 as C;
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    let old = hdf5::File::open(&a[1])?;
    let new = hdf5::File::open(&a[2])?;
    let os = old.dataset("zxc")?.shape();
    let ns = new.dataset("zxc")?.shape();
    ensure!(os[0] == ns[0], "pulse dimensions changed");
    let oz = old.dataset("zxc")?.read_raw::<C>()?;
    let nz = new.dataset("zxc")?.read_raw::<C>()?;
    let mut phases = Vec::new();
    let mut original_valid = 0;
    let mut native_valid = 0;
    for p in 0..os[0] {
        let ov = oz[p * os[1]..(p + 1) * os[1]]
            .iter()
            .all(|v| v.re.is_finite() && v.im.is_finite());
        let nv = nz[p * ns[1]..(p + 1) * ns[1]]
            .iter()
            .all(|v| v.re.is_finite() && v.im.is_finite());
        original_valid += usize::from(ov);
        native_valid += usize::from(nv);
        if ov && nv {
            for b in 0..os[1] {
                phases.push((oz[p * os[1] + b] * nz[p * ns[1] + b].conj()).arg().abs());
            }
        }
    }
    ensure!(!phases.is_empty(), "no common phase measurements");
    phases.sort_by(f64::total_cmp);
    let osnr = old.dataset("snr")?.read_raw::<f64>()?;
    let nsnr = new.dataset("snr")?.read_raw::<f64>()?;
    let snr_relative = osnr
        .iter()
        .zip(nsnr)
        .map(|(a, b)| (a - b).abs() / a.abs().max(1.))
        .fold(0., f64::max);
    println!(
        "{}",
        serde_json::json!({"old_baselines":os[1],"new_baselines":ns[1],"original_valid_pulses":original_valid,"native_valid_pulses":native_valid,"common_phase_values":phases.len(),"median_phase_difference_rad":phases[phases.len()/2],"maximum_phase_difference_rad":phases.last(),"maximum_snr_relative_difference":snr_relative})
    );
    Ok(())
}
