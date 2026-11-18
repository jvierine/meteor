use super::{
    atmosphere::Atmosphere,
    io::{self, Event},
};
use anyhow::{ensure, Result};
use hdf5::Group;

pub struct Fit {
    pub result: [f64; 11],
    pub covariance: Vec<f64>,
    pub std: [f64; 4],
    pub predicted: Vec<f64>,
    pub mask: Vec<bool>,
    pub heights: Vec<f64>,
    pub density: Vec<f64>,
    pub drivers: [f64; 3],
    pub gcrs_state: Option<[f64; 6]>,
}
pub fn fit(
    e: &Event,
    directions: &[f64],
    coefficients: &[f64],
    atmosphere: &Atmosphere,
    max_starts: usize,
) -> Result<Fit> {
    fit_model(e, directions, coefficients, atmosphere, max_starts, None)
}
pub fn fit_gcrs(e: &Event, directions: &[f64], coefficients: &[f64], atmosphere: &Atmosphere, max_starts: usize, frames: &super::radiant::Frames) -> Result<Fit> {
    let geometry = super::gcrs::Geometry::new(frames, e.epoch, e.time.iter().copied().fold(0., f64::max))?;
    fit_model(e, directions, coefficients, atmosphere, max_starts, Some(&geometry))
}
fn fit_model(e: &Event, directions: &[f64], coefficients: &[f64], atmosphere: &Atmosphere, max_starts: usize, geometry: Option<&super::gcrs::Geometry>) -> Result<Fit> {
    ensure!(
        coefficients.len() == 10 && directions.len() == e.time.len() * 3,
        "invalid fit geometry"
    );
    let indices: Vec<_> = (0..e.time.len()).filter(|i| e.fit_keep[*i]).collect();
    let n = indices.len();
    ensure!(
        n >= 5,
        "fewer than five original trajectory measurements available"
    );
    let t: Vec<_> = indices.iter().map(|i| e.time[*i]).collect();
    let mut xyz = Vec::with_capacity(n * 3);
    for &i in &indices {
        ensure!(
            e.range[i].is_finite() && e.range[i] > 0.,
            "missing measured range for original trajectory pulse {}",
            e.pulse[i]
        );
        let l = directions[3 * i];
        let m = directions[3 * i + 1];
        ensure!(
            l.is_finite() && m.is_finite() && l * l + m * m < 1.,
            "nonfinite fitted direction"
        );
        xyz.extend([
            -l * e.range[i],
            -m * e.range[i],
            (1. - l * l - m * m).sqrt() * e.range[i],
        ]);
    }
    let phase: Vec<_> = indices.iter().map(|i| e.doppler[*i]).collect();
    let snr: Vec<_> = indices.iter().map(|i| e.snr[*i]).collect();
    let mut guess = [0.; 6];
    let weights = vec![1.; n];
    let status = unsafe {
        crate::maarsy_line_fit(
            t.as_ptr(),
            xyz.as_ptr(),
            weights.as_ptr(),
            n,
            guess.as_mut_ptr(),
        )
    };
    ensure!(status == 0, "invalid trajectory starting point");
    let mut starts = vec![e.original];
    let mut linear = [0.; 7];
    linear[..6].copy_from_slice(&guess);
    linear[6] = 0.1;
    starts.push(linear);
    for scale in [0.6, 0.8, 1.2, 1.5] {
        let mut p = linear;
        for j in 3..6 {
            p[j] *= scale;
        }
        starts.push(p);
    }
    for axis in 3..6 {
        for change in [15000., -15000.] {
            let mut p = linear;
            p[axis] += change;
            starts.push(p);
        }
    }
    starts.retain(|p| p.iter().all(|v| v.is_finite()));
    starts.truncate(max_starts.max(1));
    ensure!(!starts.is_empty(), "no valid starting points");
    let starts: Vec<f64> = starts.iter().flatten().copied().collect();
    let (heights, density, drivers) = atmosphere.profile(e.epoch)?;
    let config = [
        0.001,
        299792458. / 53.5e6,
        e.range_gate,
        e.minimum_range,
        if e.range_gate > 290. { 1. } else { 0. },
    ];
    let mut result = [0.; 11];
    let mut covariance = vec![0.; 49];
    let mut std = [0.; 4];
    let mut predicted = vec![0.; n * 4];
    let context = crate::trajectory::Context { t: &t, measured: &xyz, phase: &phase, snr: &snr, coeff: coefficients, heights: &heights, density: &density, config: &config, gcrs: geometry };
    let status = crate::trajectory::fit_context(&context, &starts, 10000, &mut result, &mut covariance, &mut std, &mut predicted);
    ensure!(status == 0, "native drag fit status={status}");
    Ok(Fit {
        result,
        covariance,
        std,
        predicted,
        mask: e.fit_keep.clone(),
        heights,
        density,
        drivers,
        gcrs_state: geometry.map(|g| g.state(&result[..7])),
    })
}
pub fn write(group: &Group, f: &Fit) -> Result<()> {
    io::text_attr(group, "propagation_frame", if f.gcrs_state.is_some() { "GCRS; central Earth gravity and drag relative to the co-rotating atmosphere; moving station at every pulse" } else { "legacy fixed local ENU" })?;
    io::text_attr(group, "parameter_frame", "physical ENU initial position and ground-relative velocity at the event's voltage epoch; seventh parameter is the original drag scale")?;
    if let Some(state) = f.gcrs_state { io::data(group, "initial_gcrs_state_m_mps", &state, &[6])?; }
    io::data(group, "xhat", &f.result[..7], &[7])?;
    io::scalar(group, "cost", &f.result[7])?;
    io::scalar(group, "optimizer_status", &(f.result[8] as i32))?;
    io::scalar(group, "evaluations", &(f.result[9] as u64))?;
    io::scalar(group, "covariance_valid", &(f.result[10] > 0.5))?;
    io::scalar(group, "converged", &matches!(f.result[8] as i32, 1..=4))?;
    io::data(group, "cov", &f.covariance, &[7, 7])?;
    io::data(group, "resid_std", &f.std, &[4])?;
    io::data(
        group,
        "predicted",
        &f.predicted,
        &[f.predicted.len() / 4, 4],
    )?;
    io::data(group, "pulse_mask", &f.mask, &[f.mask.len()])?;
    io::data(
        group,
        "atmosphere_heights_m",
        &f.heights,
        &[f.heights.len()],
    )?;
    io::data(
        group,
        "atmosphere_density_kg_m3",
        &f.density,
        &[f.density.len()],
    )?;
    io::data(group, "atmosphere_f107_f107a_ap", &f.drivers, &[3])?;
    io::text_attr(group,"backend","Rust propagation/objective/optimizer/covariance and native HDF5; rmsis MSIS 2.1 native interface")?;
    io::text_attr(
        group,
        "uncertainty",
        "reference residual-scaled local covariance; excludes total calibration uncertainty",
    )?;
    Ok(())
}
