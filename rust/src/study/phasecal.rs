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
    pub mask:Vec<bool>,
    pub initial_mask:Vec<bool>,
    pub initial_center:[f64;2],
    pub robust_weights:Vec<f64>,
}
pub fn acceptable(center:[f64;2],coherence:[f64;2],costs:Option<[f64;2]>)->bool{
    center[0].asin().to_degrees().hypot(center[1].asin().to_degrees())<=0.15
        &&coherence[1]+1e-6>=coherence[0]&&costs.is_none_or(|c|c[1]<=c[0]+1e-12)
}
fn phase_weights(events:&[Event],positions:&[f64],initial:&[f64;16],mask:&[bool])->Vec<f64>{
    let nb=events[0].pairs.len();let mut errors=vec![0.;mask.len()*nb];let mut sample=Vec::new();let mut p=0;
    for e in events{for i in 0..e.time.len(){if mask[p]{for(b,&[a,c])in e.pairs.iter().enumerate(){
        let model=K*((e.xy[c][0]-e.xy[a][0])*positions[3*p]+(e.xy[c][1]-e.xy[a][1])*positions[3*p+1]);
        let error=(e.raw[i*nb+b]*C::from_polar(1.,(PHASE_DEG[c]-PHASE_DEG[a]).to_radians()+initial[c]-initial[a]-model)).arg().abs();errors[p*nb+b]=error;sample.push(error);
    }}p+=1;}}
    sample.sort_by(f64::total_cmp);let scale=(1.4826*sample[sample.len()/2]).max(0.02);let cutoff=1.5*scale;
    errors.iter().enumerate().map(|(i,&e)|if mask[i/nb]{(cutoff/e.max(1e-30)).min(1.)}else{0.}).collect()
}
/// Every meteor contributes unit total weight; SNR only distributes that
/// weight between its retained main-lobe pulses.
pub fn measurement_weights(events:&[Event],mask:&[bool])->Vec<f64>{
    let mut result=Vec::with_capacity(mask.len());let mut offset=0;
    for e in events{let selected=&mask[offset..offset+e.time.len()];let total=e.snr.iter().zip(selected).filter(|(_,m)|**m).map(|(w,_)|w).sum::<f64>();
        result.extend(e.snr.iter().zip(selected).map(|(w,m)|if *m&&total>0.{*w/total}else{0.}));offset+=e.time.len();
    }result
}
fn retain_central(mask: &mut [bool], positions: &[f64]) -> usize {
    let mut removed = 0;
    for (keep, p) in mask.iter_mut().zip(positions.chunks_exact(3)) {
        if *keep && (!p[0].is_finite() || !p[1].is_finite() || p[0].hypot(p[1]) >= 4_f64.to_radians().sin()) { *keep = false; removed += 1; }
    }
    removed
}
fn offsets(events: &[Event], positions: &[f64], initial: &[f64; 16],mask:&[bool]) -> Result<[f64; 16]> {
    let first = &events[0];
    let free = common_reference_channels(&first.pairs)?;
    let nb = first.pairs.len();
    let mut summed = vec![C::new(0., 0.); nb];
    let mut p = 0;
    let weights=phase_weights(events,positions,initial,mask);
    let balanced=measurement_weights(events,mask);let sum_w=balanced.iter().sum::<f64>();
    for e in events {
        for i in 0..e.time.len() {
            if !mask[p]{p+=1;continue;}
            ensure!(positions[3*p].hypot(positions[3*p+1])<4_f64.to_radians().sin(),"a calibration-core pulse moved outside the central guard; inspect alias tracking");
            let l = positions[3 * p];
            let m = positions[3 * p + 1];
            for (b, &[a, c]) in e.pairs.iter().enumerate() {
                let raw = e.raw[i * nb + b];
                let model = K
                    * ((first.xy[c][0] - first.xy[a][0]) * l
                        + (first.xy[c][1] - first.xy[a][1]) * m);
                summed[b] += balanced[p] / sum_w * weights[p*nb+b]*raw / raw.norm().max(1e-30)
                    * C::from_polar(1., (PHASE_DEG[c] - PHASE_DEG[a]).to_radians() - model);
            }
            p += 1;
        }
    }
    let mut result = [0.; 16];
    let design: Vec<_> = first
        .pairs
        .iter()
        .flat_map(|&[a, c]| {
            free.iter()
                .map(move |ch| i32::from(*ch == c) as f64 - i32::from(*ch == a) as f64)
        })
        .collect();
    let start: Vec<_> = free.iter().map(|ch| initial[*ch]).collect();
    let fitted = calibration::phase_fit(&summed, &design, &start)?;
    for (&ch, v) in free.iter().zip(fitted) {
        result[ch] = v;
    }
    Ok(result)
}

/// A single reference is identifiable only if the baseline graph is connected.
pub fn common_reference_channels(pairs: &[[usize; 2]]) -> Result<Vec<usize>> {
    let active = [1, 2, 3, 4, 5, 6, 7, 9, 10, 15];
    let mut reached = [false; 16];
    reached[3] = true;
    ensure!(
        pairs.iter().flatten().all(|ch| active.contains(ch)),
        "unexpected channel in phase-calibration baseline graph"
    );
    for _ in 0..active.len() {
        for &[a, b] in pairs {
            if reached[a] || reached[b] {
                reached[a] = true;
                reached[b] = true;
            }
        }
    }
    ensure!(active.iter().all(|ch|reached[*ch]),"common reference C is not identifiable: no cross-array baseline connects the hexagon to C; regenerate raw correlations including C-B06, C-C02 and C-B08; refusing a second fixed reference");
    Ok(active.into_iter().filter(|ch| *ch != 3).collect())
}
pub fn common_reference_pairs(pairs: &[[usize; 2]]) -> Result<Vec<[usize; 2]>> {
    let mut result = pairs.to_vec();
    for bridge in [[3, 9], [3, 10], [3, 15]] {
        if !result
            .iter()
            .any(|p| *p == bridge || *p == [bridge[1], bridge[0]])
        {
            result.push(bridge);
        }
    }
    common_reference_channels(&result)?;
    Ok(result)
}
pub fn cost(events: &[Event], positions: &[f64], phase: &[f64; 16]) -> f64 {
    cost_masked(events,positions,phase,&vec![true;positions.len()/3])
}
/// Modulus of the mean phase-normalized response across all stored baselines.
pub fn coherence(events:&[Event],positions:&[f64],phase:&[f64;16])->Vec<f64>{
    let mut result=Vec::new();let mut p=0;
    for e in events{let nb=e.pairs.len();for i in 0..e.time.len(){let mut sum=C::new(0.,0.);for (b,&[a,c])in e.pairs.iter().enumerate(){
        let z=e.raw[i*nb+b];let model=K*((e.xy[c][0]-e.xy[a][0])*positions[3*p]+(e.xy[c][1]-e.xy[a][1])*positions[3*p+1]);
        sum+=z/z.norm().max(1e-30)*C::from_polar(1.,(PHASE_DEG[c]-PHASE_DEG[a]).to_radians()+phase[c]-phase[a]-model);
    }result.push(sum.norm()/nb as f64);p+=1;}}result
}
pub fn cost_masked(events:&[Event],positions:&[f64],phase:&[f64;16],mask:&[bool])->f64{
    let balanced=measurement_weights(events,mask);
    let mut total = 0.;
    let mut sum_w = 0.;
    let mut p = 0;
    for e in events {
        for i in 0..e.time.len() {
            if !mask[p]{p+=1;continue;}
            for (b, &[a, c]) in e.pairs.iter().enumerate() {
                let z = e.raw[i * e.pairs.len() + b];
                let model = K
                    * ((e.xy[c][0] - e.xy[a][0]) * positions[3 * p]
                        + (e.xy[c][1] - e.xy[a][1]) * positions[3 * p + 1]);
                let residual = z / z.norm().max(1e-30)
                    * C::from_polar(
                        1.,
                        (PHASE_DEG[c] - PHASE_DEG[a]).to_radians() + phase[c] - phase[a] - model,
                    );
                total += balanced[p] * (residual - C::new(1., 0.)).norm_sqr();
                sum_w += balanced[p];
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
    common_reference_channels(&events[0].pairs)?;
    let weights=vec![1.;before.len()/3];
    let initial_center=calibration::template_peak(before,&weights,beam)?;
    let pattern=calibration::BeamPattern::load(beam)?;let component=pattern.main_lobe_component(-6.);
    let threshold=pattern.sample(0.,0.)*10_f64.powf(-0.6);
    let mut mask:Vec<_>=before.chunks_exact(3).map(|p|{let l=p[0]-initial_center[0];let m=p[1]-initial_center[1];p[0].hypot(p[1])<4_f64.to_radians().sin()&&pattern.in_component(l,m,&component)&&pattern.sample(l,m)>=threshold}).collect();
    ensure!(mask.iter().filter(|v|**v).count()>=100,"fewer than 100 pulses in the connected -6 dB main-lobe core");
    let initial_mask = mask.clone();
    let mut positions = before.to_vec();
    let mut phase = [0.; 16];
    let mut history = Vec::new();
    for _ in 0..iterations {
        phase = offsets(events, &positions, &phase,&mask)?;
        positions = alias::image_with_extent(events, &phase, extent)?.0;
        let removed = retain_central(&mut mask, &positions);
        if removed > 0 { eprintln!("excluded {removed} calibration pulses that moved to outer aliases"); }
        ensure!(mask.iter().filter(|v| **v).count() >= 100, "too few stable main-lobe pulses");
        let weights: Vec<_> = mask.iter().map(|keep| f64::from(*keep)).collect();
        // Coherence cannot identify a common phase plane. Resolve that gauge
        // with the zenith beam, in addition to fitting every channel offset.
        let center = calibration::template_peak(&positions, &weights, beam)?;
        let xy = &events[0].xy;
        for ch in [1, 2, 4, 5, 6, 7, 9, 10, 15] {
            phase[ch] -=
                K * ((xy[ch][0] - xy[3][0]) * center[0] + (xy[ch][1] - xy[3][1]) * center[1]);
        }
        positions = alias::image_with_extent(events, &phase, extent)?.0;
        retain_central(&mut mask, &positions);
        history.extend(phase);
        history.push(cost_masked(events, &positions, &phase,&mask));
    }
    ensure!(mask.iter().filter(|v| **v).count() >= 100, "too few stable main-lobe pulses");
    let final_cost = cost_masked(events, &positions, &phase,&mask);
    let initial_cost = cost_masked(events, before, &[0.;16], &mask);
    let robust_weights=phase_weights(events,&positions,&phase,&mask);
    Ok(Solution {
        phase,
        after: positions,
        history,
        costs: [initial_cost, final_cost],
        mask,initial_mask,initial_center,robust_weights,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn moved_aliases_are_excluded_without_reentering_the_core() {
        let mut mask = vec![true, true, false];
        assert_eq!(retain_central(&mut mask, &[0.,0.,1., 0.17,0.,1., 0.,0.,1.]), 1);
        retain_central(&mut mask, &[0.;9]);
        assert_eq!(mask, [true,false,false]);
    }
    #[test]fn perfect_coherence_does_not_accept_wrong_steering(){
        assert!(!acceptable([1_f64.to_radians().sin(),0.],[0.999,1.],Some([0.01,0.001])));
        assert!(acceptable([0.0001,-0.0001],[0.999,0.9995],Some([0.01,0.001])));
        assert!(!acceptable([0.,0.],[0.999,0.995],Some([0.01,0.001])));
    }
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
        pairs.extend([[3, 9], [3, 10], [3, 15]]);
        let mut truth = [0.; 16];
        for (ch, v) in [
            (1, 0.21),
            (2, -0.15),
            (4, 0.33),
            (5, -0.12),
            (6, 0.07),
            (7, -0.27),
            (9, 0.11),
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
        let mut events=vec![e];
        let fitted = offsets(&events, &positions, &[0.; 16],&vec![true;n]).unwrap();
        for ch in [1, 2, 4, 5, 6, 7, 9, 10, 15] {
            assert!(
                (fitted[ch] - truth[ch]).abs() < 1e-6,
                "channel {ch}: {}",
                fitted[ch]
            );
        }
        let e=&mut events[0];e.time.push(1.);e.snr.push(1e30);e.raw.extend(vec![C::from_polar(1.,2.3);e.pairs.len()]);positions.extend([0.17,-0.17,1.]);
        let mut mask=vec![true;n];mask.push(false);let ignored=offsets(&events,&positions,&[0.;16],&mask).unwrap();
        assert!(fitted.iter().zip(ignored).all(|(a,b)|(*a-b).abs()<1e-10),"an excluded edge pulse changed receiver phases");
        let mut both=vec![events[0].clone(),events[0].clone()];let masks=mask.iter().chain(&mask).copied().collect::<Vec<_>>();
        let first=measurement_weights(&both,&masks);both[1].snr.iter_mut().for_each(|w|*w*=1e12);let second=measurement_weights(&both,&masks);
        assert!(first.iter().zip(second).all(|(a,b)|(*a-b).abs()<1e-12),"multiplying one meteor's SNR changed its calibration leverage");
    }
    #[test]
    fn disconnected_groups_do_not_get_a_silent_second_reference() {
        let mut pairs = vec![[9, 10], [9, 15], [10, 15]];
        for a in 1..8 {
            for b in a + 1..8 {
                pairs.push([a, b]);
            }
        }
        assert!(common_reference_channels(&pairs).is_err());
        pairs.push([3, 9]);
        assert_eq!(common_reference_channels(&pairs).unwrap().len(), 9);
    }
}
