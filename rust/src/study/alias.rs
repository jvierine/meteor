//! Anemone precision, hexagon alias selection, strongest-pulse temporal anchor.
use super::{
    calibration::K,
    io::{Event, PHASE_DEG},
};
use anyhow::{ensure, Result};
use num_complex::Complex64 as C;

fn response(z: &[C], baseline: &[f64], lm: [f64; 2], start: usize, end: usize) -> f64 {
    let s = (start..end)
        .map(|b| z[b] * C::from_polar(1., -baseline[2 * b] * lm[0] - baseline[2 * b + 1] * lm[1]))
        .sum::<C>();
    s.norm_sqr() / ((end - start) * (end - start)) as f64
}
fn refine(z: &[C], b: &[f64], mut lm: [f64; 2], radius: f64) -> [f64; 2] {
    for _ in 0..10 {
        let mut s = C::new(0., 0.);
        let mut ds = [C::new(0., 0.); 2];
        let mut dd = [C::new(0., 0.); 3];
        for j in 3..24 {
            let x = b[2 * j];
            let y = b[2 * j + 1];
            let q = z[j] * C::from_polar(1., -x * lm[0] - y * lm[1]);
            s += q;
            ds[0] += q * C::new(0., -x);
            ds[1] += q * C::new(0., -y);
            dd[0] -= q * x * x;
            dd[1] -= q * x * y;
            dd[2] -= q * y * y;
        }
        let g = [2. * (s.conj() * ds[0]).re, 2. * (s.conj() * ds[1]).re];
        let h = [
            2. * (ds[0].norm_sqr() + (s.conj() * dd[0]).re),
            2. * ((ds[0].conj() * ds[1]).re + (s.conj() * dd[1]).re),
            2. * (ds[1].norm_sqr() + (s.conj() * dd[2]).re),
        ];
        let det = h[0] * h[2] - h[1] * h[1];
        if det <= 0. || h[0] >= 0. {
            break;
        }
        let mut delta = [
            (-h[2] * g[0] + h[1] * g[1]) / det,
            (h[1] * g[0] - h[0] * g[1]) / det,
        ];
        let norm = delta[0].hypot(delta[1]);
        if norm < 1e-10 {
            break;
        }
        if norm > 0.004 {
            delta.iter_mut().for_each(|v| *v *= 0.004 / norm);
        }
        let mut improved = false;
        for _ in 0..12 {
            let c = [lm[0] + delta[0], lm[1] + delta[1]];
            if c[0].abs() < radius
                && c[1].abs() < radius
                && response(z, b, c, 3, 24) > response(z, b, lm, 3, 24)
            {
                lm = c;
                improved = true;
                break;
            }
            delta.iter_mut().for_each(|v| *v *= 0.5);
        }
        if !improved {
            break;
        }
    }
    lm
}
pub struct Imager {
    baseline: Vec<f64>,
    coords: Vec<[f64; 2]>,
    steering: Vec<C>,
    radius: f64,
    side: usize,
    step: f64,
}
impl Imager {
    pub fn new(xy: &[[f64; 2]], pairs: &[[usize; 2]]) -> Result<Self> {
        Self::with_extent(xy, pairs, 0.105_f64.asin().to_degrees())
    }
    pub fn with_extent(xy: &[[f64; 2]], pairs: &[[usize; 2]], extent_deg: f64) -> Result<Self> {
        ensure!(
            extent_deg.is_finite() && (1.0..=20.).contains(&extent_deg),
            "imaging extent must be 1--20 degrees per axis"
        );
        ensure!(
            pairs.len() >= 24,
            "expected 3 hexagon and 21 anemone baselines"
        );
        ensure!(
            pairs[..3].iter().flatten().all(|v| [9, 10, 15].contains(v))
                && pairs[3..24].iter().flatten().all(|v| (1..8).contains(v)),
            "unexpected group baseline order"
        );
        let baseline: Vec<_> = pairs[..24]
            .iter()
            .flat_map(|[a, b]| [K * (xy[*b][0] - xy[*a][0]), K * (xy[*b][1] - xy[*a][1])])
            .collect();
        let radius = extent_deg.to_radians().sin();
        let cells = (2. * radius / 0.002625).ceil() as usize;
        let side = cells + 1;
        let step = 2. * radius / cells as f64;
        let mut coords = Vec::new();
        let mut steering = Vec::new();
        for y in 0..side {
            for x in 0..side {
                let c = [-radius + step * x as f64, -radius + step * y as f64];
                {
                    coords.push(c);
                    for b in 0..24 {
                        steering.push(C::from_polar(
                            1.,
                            -baseline[2 * b] * c[0] - baseline[2 * b + 1] * c[1],
                        ));
                    }
                }
            }
        }
        Ok(Self {
            baseline,
            coords,
            steering,
            radius,
            side,
            step,
        })
    }
    pub fn track(
        &self,
        z: &[C],
        times: &[f64],
        snr: &[f64],
        ranges: &[f64],
    ) -> Result<(Vec<f64>, usize)> {
        let n = times.len();
        ensure!(
            n > 0 && z.len() == n * 24 && snr.len() == n && ranges.len() == n,
            "track dimensions"
        );
        ensure!(
            times.windows(2).all(|w| w[1] > w[0]),
            "pulse times must increase"
        );
        let anchor = (0..n).max_by(|&a, &b| snr[a].total_cmp(&snr[b])).unwrap();
        let norm: Vec<_> = z.iter().map(|v| v / v.norm().max(1e-30)).collect();
        let mut output = vec![0.; n * 3];
        let order = std::iter::once(anchor)
            .chain(anchor + 1..n)
            .chain((0..anchor).rev());
        for i in order {
            let parent = if i > anchor {
                Some(i - 1)
            } else if i < anchor {
                Some(i + 1)
            } else {
                None
            };
            let local = parent.map(|p| {
                let range = if ranges[i].is_finite() && ranges[i] > 0. {
                    ranges[i]
                } else {
                    70000.
                };
                // 1 degree noise allowance plus 120 km/s transverse motion;
                // cap below half the anemone alias spacing. Long gaps flagged.
                let limit = (1_f64.to_radians().sin()
                    + 120000. * (times[i] - times[p]).abs() / range)
                    .min(0.045);
                ([output[3 * p], output[3 * p + 1]], limit)
            });
            let row = &norm[i * 24..(i + 1) * 24];
            let mut candidates = Vec::new();
            let mut best = -1.;
            // Only visit the local grid rectangle once anchored. Widening the
            // field must not multiply the cost of every subsequent pulse.
            let bounds = |axis: usize| -> (usize, usize) {
                if let Some((p, r)) = local {
                    let lo = ((p[axis] - r + self.radius) / self.step).ceil().max(0.) as usize;
                    let hi = ((p[axis] + r + self.radius) / self.step).floor().max(0.) as usize;
                    (lo.min(self.side - 1), hi.min(self.side - 1))
                } else {
                    (0, self.side - 1)
                }
            };
            let (x0, x1) = bounds(0);
            let (y0, y1) = bounds(1);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let j = y * self.side + x;
                    let c = &self.coords[j];
                    if local.is_some_and(|(p, r)| (c[0] - p[0]).hypot(c[1] - p[1]) > r) {
                        continue;
                    }
                    let mut a = C::new(0., 0.);
                    let mut h = C::new(0., 0.);
                    for b in 0..24 {
                        let q = row[b] * self.steering[j * 24 + b];
                        if b < 3 {
                            h += q;
                        } else {
                            a += q;
                        }
                    }
                    let ant = a.norm_sqr() / 441.;
                    let hex = h.norm_sqr() / 9.;
                    best = f64::max(best, ant);
                    candidates.push((ant, hex, *c));
                }
            }
            ensure!(
                !candidates.is_empty(),
                "empty continuity search at pulse {i}"
            );
            // Hexagon picks the branch among anemone-compatible candidates;
            // the fine position is then determined by the anemone baselines.
            let seed = candidates
                .iter()
                .filter(|v| v.0 >= best - 0.02)
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap()
                .2;
            let mut lm = refine(row, &self.baseline, seed, self.radius);
            if local.is_some_and(|(p, r)| (lm[0] - p[0]).hypot(lm[1] - p[1]) > r) {
                lm = seed;
            }
            output[3 * i] = lm[0];
            output[3 * i + 1] = lm[1];
            output[3 * i + 2] = response(row, &self.baseline, lm, 3, 24).sqrt();
        }
        Ok((output, anchor))
    }
}
pub fn image(events: &[Event], phase: &[f64; 16]) -> Result<(Vec<f64>, Vec<usize>)> {
    image_with_extent(events, phase, 0.105_f64.asin().to_degrees())
}
pub fn image_with_extent(
    events: &[Event],
    phase: &[f64; 16],
    extent_deg: f64,
) -> Result<(Vec<f64>, Vec<usize>)> {
    ensure!(!events.is_empty(), "no events");
    let imager = Imager::with_extent(&events[0].xy, &events[0].pairs, extent_deg)?;
    let mut result = Vec::new();
    let mut anchors = Vec::new();
    for e in events {
        let z: Vec<_> = e
            .raw
            .chunks_exact(e.pairs.len())
            .flat_map(|row| row[..24].iter())
            .enumerate()
            .map(|(i, v)| {
                let [a, b] = e.pairs[i % 24];
                v * C::from_polar(
                    1.,
                    (PHASE_DEG[b] - PHASE_DEG[a]).to_radians() + phase[b] - phase[a],
                )
            })
            .collect();
        let (p, anchor) = imager.track(&z, &e.time, &e.snr, &e.range)?;
        result.extend(p);
        anchors.push(anchor);
    }
    Ok((result, anchors))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn follows_track_from_interior_snr_peak_using_both_arrays() {
        let mut xy = vec![[0., 0.]; 16];
        for i in 1..7 {
            let a = (15. + 60. * (i - 1) as f64).to_radians();
            xy[i] = [28. * a.sin(), 28. * a.cos()];
        }
        xy[9] = [31., -7.];
        xy[10] = [-13., 27.];
        xy[15] = [8., 40.];
        let mut pairs = vec![[9, 10], [9, 15], [10, 15]];
        for a in 1..8 {
            for b in a + 1..8 {
                pairs.push([a, b]);
            }
        }
        for offset in [[0.025, -0.035], [0.14, -0.13]] {
            let imager = Imager::with_extent(&xy, &pairs, 10.).unwrap();
            let n = 101;
            let times: Vec<_> = (0..n).map(|i| i as f64 * 0.001).collect();
            let mut snr = vec![10.; n];
            snr[57] = 1000.;
            let truth: Vec<_> = (0..n)
                .map(|i| {
                    [
                        offset[0] + 0.0001 * i as f64,
                        offset[1] + 0.00005 * i as f64,
                    ]
                })
                .collect();
            let mut z = Vec::new();
            for (i, c) in truth.iter().enumerate() {
                for b in 0..24 {
                    z.push(C::from_polar(
                        1.,
                        imager.baseline[2 * b] * c[0]
                            + imager.baseline[2 * b + 1] * c[1]
                            + 0.002 * ((i * 13 + b * 7) as f64).sin(),
                    ));
                }
            }
            let (p, anchor) = imager.track(&z, &times, &snr, &vec![95000.; n]).unwrap();
            assert_eq!(anchor, 57);
            for i in 0..n {
                assert!(
                    (p[3 * i] - truth[i][0]).hypot(p[3 * i + 1] - truth[i][1]) < 0.0002,
                    "pulse {i}"
                );
            }
        }
    }
}
