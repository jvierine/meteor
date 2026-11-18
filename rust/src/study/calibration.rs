//! SNR-weighted all-pulse self-calibration, including its explicit pointing gauge.
use super::io::{Event, PHASE_DEG};
use anyhow::{bail, ensure, Result};
use nlopt::{Algorithm, Nlopt, Target};
use num_complex::Complex64 as C;

pub const K: f64 = std::f64::consts::TAU * 53.5e6 / 299792458.;
pub struct Calibration {
    pub before: Vec<f64>,
    pub after: Vec<f64>,
    pub phase: [f64; 16],
    pub history: Vec<f64>,
    pub history_width: usize,
}
pub fn image(z: &[C], baseline: &[f64], radius: f64) -> Result<Vec<f64>> {
    let nb = baseline.len() / 2;
    ensure!(nb > 0 && z.len() % nb == 0, "invalid imaging arrays");
    let mut output = vec![0.; z.len() / nb * 3];
    let status = unsafe {
        crate::maarsy_image(
            z.as_ptr(),
            z.len() / nb,
            nb,
            baseline.as_ptr(),
            radius,
            31,
            output.as_mut_ptr(),
        )
    };
    ensure!(status == 0, "native imaging status={status}");
    Ok(output)
}
fn median(values: &[f64], weights: &[f64]) -> Result<f64> {
    ensure!(
        values.len() == weights.len() && !values.is_empty(),
        "invalid median arrays"
    );
    ensure!(
        values.iter().chain(weights).all(|v| v.is_finite()),
        "nonfinite calibration values"
    );
    let mut order: Vec<_> = (0..values.len()).collect();
    order.sort_unstable_by(|a, b| values[*a].total_cmp(&values[*b]));
    let half = weights.iter().sum::<f64>() / 2.;
    let mut sum = 0.;
    for i in order {
        sum += weights[i];
        if sum >= half {
            return Ok(values[i]);
        }
    }
    bail!("empty calibration weights")
}
pub fn phase_fit(summed: &[C], design: &[f64], initial: &[f64]) -> Result<Vec<f64>> {
    let nf = initial.len();
    let nb = summed.len();
    ensure!(nf > 0 && design.len() == nf * nb, "invalid phase design");
    let objective = |x: &[f64], gradient: Option<&mut [f64]>, _: &mut ()| {
        let mut cost = 0.;
        let mut g = vec![0.; nf];
        for b in 0..nb {
            let d = &design[b * nf..(b + 1) * nf];
            let angle = d.iter().zip(x).map(|(d, x)| d * x).sum::<f64>();
            let rotation = C::from_polar(1., angle);
            let magnitude = summed[b].norm();
            let q = summed[b] * rotation;
            // Stable near a zero-residual solution (avoid norm - real cancellation).
            cost += magnitude
                * (summed[b] / magnitude.max(1e-30) * rotation - C::new(1., 0.)).norm_sqr();
            for j in 0..nf {
                g[j] += 2. * q.im * d[j];
            }
        }
        if let Some(gradient) = gradient {
            gradient.copy_from_slice(&g);
        }
        cost
    };
    let mut optimizer = Nlopt::new(Algorithm::Lbfgs, nf, objective, Target::Minimize, ());
    optimizer
        .set_ftol_rel(1e-12)
        .map_err(|e| anyhow::anyhow!("phase tolerance: {e:?}"))?;
    optimizer
        .set_xtol_abs(&vec![1e-10; nf])
        .map_err(|e| anyhow::anyhow!("phase tolerance: {e:?}"))?;
    optimizer
        .set_maxeval(500)
        .map_err(|e| anyhow::anyhow!("phase evaluations: {e:?}"))?;
    optimizer
        .set_stopval(1e-18)
        .map_err(|e| anyhow::anyhow!("phase stop value: {e:?}"))?;
    let mut x = initial.to_vec();
    match optimizer.optimize(&mut x) {
        Ok(_) => Ok(x),
        Err((_, _)) => {
            // A near-stationary L-BFGS line search can fail its stringent step
            // test. Refine the same objective from that solution, not a new fit.
            let mut fallback =
                Nlopt::new(Algorithm::Neldermead, nf, objective, Target::Minimize, ());
            fallback
                .set_initial_step(&vec![0.01; nf])
                .map_err(|e| anyhow::anyhow!("phase fallback step: {e:?}"))?;
            fallback
                .set_xtol_abs(&vec![1e-6; nf])
                .map_err(|e| anyhow::anyhow!("phase fallback tolerance: {e:?}"))?;
            fallback
                .set_ftol_rel(1e-9)
                .map_err(|e| anyhow::anyhow!("phase fallback tolerance: {e:?}"))?;
            fallback
                .set_maxeval(3000)
                .map_err(|e| anyhow::anyhow!("phase fallback budget: {e:?}"))?;
            fallback
                .set_stopval(1e-18)
                .map_err(|e| anyhow::anyhow!("phase fallback stop: {e:?}"))?;
            match fallback.optimize(&mut x) {
                Ok((status, _)) if matches!(status as i32, 1..=4) => Ok(x),
                other => bail!("native phase fallback did not converge: {other:?}"),
            }
        }
    }
}
pub fn calibrate(
    events: &[Event],
    selected: &[usize],
    channels: &[usize],
    reference: usize,
    iterations: usize,
    radius: f64,
) -> Result<Calibration> {
    ensure!(
        events.iter().filter(|e| e.train).count() >= 20
            && events.iter().filter(|e| !e.train).count() >= 5,
        "too few training/validation events"
    );
    let first = &events[0];
    let free: Vec<_> = channels
        .iter()
        .copied()
        .filter(|ch| *ch != reference)
        .collect();
    let nf = free.len();
    let nb = selected.len();
    ensure!(
        selected.iter().all(|i| *i < first.pairs.len()),
        "missing baseline group"
    );
    let pairs: Vec<_> = selected.iter().map(|p| first.pairs[*p]).collect();
    let baseline: Vec<_> = pairs
        .iter()
        .flat_map(|[a, b]| {
            [
                K * (first.xy[*b][0] - first.xy[*a][0]),
                K * (first.xy[*b][1] - first.xy[*a][1]),
            ]
        })
        .collect();
    let design: Vec<f64> = pairs
        .iter()
        .flat_map(|[a, b]| {
            free.iter()
                .map(move |ch| i32::from(*b == *ch) as f64 - i32::from(*a == *ch) as f64)
        })
        .collect();
    let mut z = Vec::new();
    let mut train = Vec::new();
    let mut weights = Vec::new();
    for e in events {
        for p in 0..e.time.len() {
            for &[a, b] in &pairs {
                let index = selected[z.len() % nb];
                z.push(
                    e.raw[p * e.pairs.len() + index]
                        * C::from_polar(1., (PHASE_DEG[b] - PHASE_DEG[a]).to_radians()),
                );
            }
            train.push(e.train);
            weights.push(e.snr[p]);
        }
    }
    let n = train.len();
    let mean = weights
        .iter()
        .zip(&train)
        .filter(|(_, t)| **t)
        .map(|(w, _)| w)
        .sum::<f64>()
        / train.iter().filter(|t| **t).count() as f64;
    weights.iter_mut().for_each(|w| *w /= mean);
    let before = image(&z, &baseline, radius)?;
    let mut phase = vec![0.; nf];
    let mut history = Vec::new();
    let apply = |phase: &[f64]| {
        let corrections: Vec<C> = design
            .chunks(nf)
            .map(|d| C::from_polar(1., d.iter().zip(phase).map(|(a, b)| a * b).sum()))
            .collect();
        z.iter()
            .enumerate()
            .map(|(i, v)| *v * corrections[i % nb])
            .collect::<Vec<_>>()
    };
    for _ in 0..iterations {
        let current = image(&apply(&phase), &baseline, radius)?;
        let mut summed = vec![C::new(0., 0.); nb];
        for p in 0..n {
            if train[p] {
                for b in 0..nb {
                    let v = z[p * nb + b];
                    let model =
                        baseline[2 * b] * current[3 * p] + baseline[2 * b + 1] * current[3 * p + 1];
                    summed[b] += weights[p] * v / v.norm().max(1e-30) * C::from_polar(1., -model);
                }
            }
        }
        phase = phase_fit(&summed, &design, &phase)?;
        let current = image(&apply(&phase), &baseline, radius)?;
        let w: Vec<_> = (0..n).filter(|p| train[*p]).map(|p| weights[p]).collect();
        let center: [f64; 2] = std::array::from_fn(|axis| {
            median(
                &(0..n)
                    .filter(|p| train[*p])
                    .map(|p| current[3 * p + axis])
                    .collect::<Vec<_>>(),
                &w,
            )
            .unwrap_or(f64::NAN)
        });
        ensure!(
            center.iter().all(|v| v.is_finite()),
            "invalid beam-centering median"
        );
        for (i, ch) in free.iter().enumerate() {
            phase[i] -= K
                * ((first.xy[*ch][0] - first.xy[reference][0]) * center[0]
                    + (first.xy[*ch][1] - first.xy[reference][1]) * center[1]);
        }
        history.extend_from_slice(&phase);
        history.extend_from_slice(&center);
        history.push(
            (0..n)
                .filter(|p| train[*p])
                .map(|p| current[3 * p + 2])
                .sum::<f64>()
                / train.iter().filter(|v| **v).count() as f64,
        );
    }
    let after = image(&apply(&phase), &baseline, radius)?;
    let mut full = [0.; 16];
    for (i, ch) in free.iter().enumerate() {
        full[*ch] = phase[i].sin().atan2(phase[i].cos());
    }
    Ok(Calibration {
        before,
        after,
        phase: full,
        history,
        history_width: nf + 3,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn receiver_phase_fit_recovers_known_offsets() {
        let d = [-1., 0., 0., -1., -1., 1.];
        let truth = [0.3, -0.4];
        let s: Vec<_> = d
            .chunks(2)
            .map(|v| C::from_polar(25., -v.iter().zip(truth).map(|(a, b)| a * b).sum::<f64>()))
            .collect();
        let p = phase_fit(&s, &d, &[0., 0.]).unwrap();
        assert!((p[0] - truth[0]).abs() < 1e-7 && (p[1] - truth[1]).abs() < 1e-7);
    }
}
