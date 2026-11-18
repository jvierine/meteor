//! Independent receiver phase offsets with a zenith-beam gauge constraint.
use super::{
    alias,
    calibration::{self, K},
    io::{Event, PHASE_DEG},
};
use anyhow::{ensure, Result};
use num_complex::Complex64 as C;
use std::path::Path;
pub struct Solution {
    pub phase: [f64; 16],
    pub after: Vec<f64>,
    pub history: Vec<f64>,
    pub costs: [f64; 2],
}
fn offsets(events: &[Event], positions: &[f64], initial: &[f64; 16]) -> Result<[f64; 16]> {
    let first = &events[0];
    let mut summed = vec![C::new(0., 0.); 24];
    let mut p = 0;
    let sum_w = events.iter().flat_map(|e| &e.snr).sum::<f64>();
    for e in events {
        for i in 0..e.time.len() {
            let l = positions[3 * p];
            let m = positions[3 * p + 1];
            for (b, &[a, c]) in e.pairs.iter().enumerate() {
                let raw = e.raw[i * 24 + b];
                let model = K
                    * ((first.xy[c][0] - first.xy[a][0]) * l
                        + (first.xy[c][1] - first.xy[a][1]) * m);
                summed[b] += e.snr[i] / sum_w * raw / raw.norm().max(1e-30)
                    * C::from_polar(1., (PHASE_DEG[c] - PHASE_DEG[a]).to_radians() - model);
            }
            p += 1;
        }
    }
    let mut result = [0.; 16];
    for (selected, channels, reference) in [
        ((3..24).collect::<Vec<_>>(), (1..8).collect::<Vec<_>>(), 3),
        (vec![0, 1, 2], vec![9, 10, 15], 9),
    ] {
        let free: Vec<_> = channels.into_iter().filter(|v| *v != reference).collect();
        let design: Vec<_> = selected
            .iter()
            .flat_map(|b| {
                let [a, c] = first.pairs[*b];
                free.iter()
                    .map(move |ch| i32::from(*ch == c) as f64 - i32::from(*ch == a) as f64)
            })
            .collect();
        let start: Vec<_> = free.iter().map(|ch| initial[*ch]).collect();
        let fitted = calibration::phase_fit(
            &selected.iter().map(|b| summed[*b]).collect::<Vec<_>>(),
            &design,
            &start,
        )?;
        for (&ch, v) in free.iter().zip(fitted) {
            result[ch] = v;
        }
    }
    Ok(result)
}
pub fn cost(events: &[Event], positions: &[f64], phase: &[f64; 16]) -> f64 {
    let mut total = 0.;
    let mut sum_w = 0.;
    let mut p = 0;
    for e in events {
        for i in 0..e.time.len() {
            for (b, &[a, c]) in e.pairs.iter().enumerate() {
                let z = e.raw[i * 24 + b];
                let model = K
                    * ((e.xy[c][0] - e.xy[a][0]) * positions[3 * p]
                        + (e.xy[c][1] - e.xy[a][1]) * positions[3 * p + 1]);
                let residual = z / z.norm().max(1e-30)
                    * C::from_polar(
                        1.,
                        (PHASE_DEG[c] - PHASE_DEG[a]).to_radians() + phase[c] - phase[a] - model,
                    );
                total += e.snr[i] * (residual - C::new(1., 0.)).norm_sqr();
                sum_w += e.snr[i];
            }
            p += 1;
        }
    }
    total / sum_w
}
pub fn calibrate(
    events: &[Event],
    before: &[f64],
    extent: f64,
    beam: &Path,
    iterations: usize,
) -> Result<Solution> {
    ensure!(
        iterations > 0 && iterations <= 10,
        "use 1--10 bounded calibration iterations"
    );
    let weights: Vec<_> = events.iter().flat_map(|e| e.snr.iter().copied()).collect();
    let mut positions = before.to_vec();
    let mut phase = [0.; 16];
    let mut history = Vec::new();
    let initial_cost = cost(events, before, &phase);
    for _ in 0..iterations {
        phase = offsets(events, &positions, &phase)?;
        positions = alias::image_with_extent(events, &phase, extent)?.0;
        // Coherence cannot identify a common phase plane. Resolve that gauge
        // with the zenith beam, in addition to fitting every channel offset.
        let center = calibration::template_peak(&positions, &weights, beam)?;
        let xy = &events[0].xy;
        for (channels, reference) in [((1..8).collect::<Vec<_>>(), 3), (vec![9, 10, 15], 9)] {
            for ch in channels {
                phase[ch] -= K
                    * ((xy[ch][0] - xy[reference][0]) * center[0]
                        + (xy[ch][1] - xy[reference][1]) * center[1]);
            }
        }
        positions = alias::image_with_extent(events, &phase, extent)?.0;
        history.extend(phase);
        history.push(cost(events, &positions, &phase));
    }
    let final_cost = cost(events, &positions, &phase);
    Ok(Solution {
        phase,
        after: positions,
        history,
        costs: [initial_cost, final_cost],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_offsets_are_not_constrained_to_a_pointing_plane() {
        let xy = vec![
            [0., 0.],
            [0., 28.],
            [24., 14.],
            [24., -14.],
            [0., -28.],
            [-24., -14.],
            [-24., 14.],
            [0., 0.],
            [0., 0.],
            [30., 2.],
            [-20., 31.],
            [0., 0.],
            [0., 0.],
            [0., 0.],
            [0., 0.],
            [9., -37.],
        ];
        let mut pairs = vec![[9, 10], [9, 15], [10, 15]];
        for a in 1..8 {
            for b in a + 1..8 {
                pairs.push([a, b]);
            }
        }
        let mut truth = [0.; 16];
        for (ch, v) in [
            (1, 0.21),
            (2, -0.15),
            (4, 0.33),
            (5, -0.12),
            (6, 0.07),
            (7, -0.27),
            (10, 0.19),
            (15, -0.08),
        ] {
            truth[ch] = v;
        }
        let mut raw = Vec::new();
        let mut positions = Vec::new();
        let n = 30;
        for i in 0..n {
            let l = -0.03 + 0.002 * i as f64;
            let m = 0.02 * (i as f64).sin();
            positions.extend([l, m, 1.]);
            for &[a, b] in &pairs {
                raw.push(C::from_polar(
                    1.,
                    K * ((xy[b][0] - xy[a][0]) * l + (xy[b][1] - xy[a][1]) * m)
                        - (PHASE_DEG[b] - PHASE_DEG[a]).to_radians()
                        - truth[b]
                        + truth[a],
                ));
            }
        }
        let e = Event {
            name: "synthetic".into(),
            path: Path::new("synthetic").into(),
            mtime: 0,
            epoch: 0.,
            train: true,
            pairs,
            xy,
            raw,
            background: vec![],
            std: vec![],
            row: (0..n).collect(),
            pulse: (0..n as i64).collect(),
            time: (0..n).map(|i| i as f64 * 0.001).collect(),
            range: vec![95000.; n],
            snr: vec![20.; n],
            old_keep: vec![true; n],
            fit_keep: vec![true; n],
            doppler: vec![0.; n],
            original: [0.; 7],
            range_gate: 150.,
            minimum_range: 80000.,
        };
        let fitted = offsets(&[e], &positions, &[0.; 16]).unwrap();
        for ch in [1, 2, 4, 5, 6, 7, 10, 15] {
            assert!(
                (fitted[ch] - truth[ch]).abs() < 1e-6,
                "channel {ch}: {}",
                fitted[ch]
            );
        }
    }
}
