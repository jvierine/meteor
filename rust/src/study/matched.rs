//! Native UD3 decoding, streaming range/Doppler bank and selected correlations.
//! The optional high-resolution gate pass preserves the reference interpolation.
use anyhow::{ensure, Context, Result};
use num_complex::Complex64 as C;
use std::{
    collections::{BTreeMap, VecDeque},
    io::{BufRead, BufReader, Read},
    path::Path,
};

pub struct Voltage {
    pub z: Vec<C>,
    pub pulses: usize,
    pub ranges: usize,
    pub channels: usize,
    pub epoch: f64,
    pub minimum_range: f64,
    pub sampling_rate: f64,
}
pub fn read_ud3(path: &Path) -> Result<Voltage> {
    let actual = if path.exists() {
        path.to_path_buf()
    } else {
        path.with_extension("ud3.bz2")
    };
    let file = std::fs::File::open(&actual)
        .with_context(|| format!("raw voltage {}", actual.display()))?;
    let stream: Box<dyn Read> = if actual.extension().is_some_and(|e| e == "bz2") {
        Box::new(bzip2::read::MultiBzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let mut reader = BufReader::new(stream);
    let mut fields = BTreeMap::new();
    let epoch;
    loop {
        let mut line = String::new();
        ensure!(
            reader.read_line(&mut line)? > 0,
            "UD3 header has no DATA marker"
        );
        let mut words = line.split_whitespace();
        let key = words.next().unwrap_or("");
        if key == "DATA" {
            epoch = words.next().context("missing UD3 epoch")?.parse::<f64>()?;
            break;
        }
        fields.insert(key.to_owned(), words.collect::<Vec<_>>().join(" "));
    }
    ensure!(
        fields.get("EXPTAG").map(String::as_str) == Some("meso017"),
        "unsupported UD3 radar mode"
    );
    let number = |key: &str| {
        fields
            .get(key)
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.)
    };
    let gates = number("GATES") as usize;
    let measured = number("M_GATES") as usize;
    let nr = if measured == 0 || measured > gates {
        gates
    } else {
        measured
    };
    ensure!(nr > 0, "UD3 range count is zero");
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() % (nr * 16 * 4) == 0,
        "UD3 voltage payload dimensions mismatch"
    );
    let z = bytes
        .chunks_exact(4)
        .map(|b| {
            C::new(
                i16::from_le_bytes([b[0], b[1]]) as f64,
                i16::from_le_bytes([b[2], b[3]]) as f64,
            )
        })
        .collect::<Vec<_>>();
    let resolution = if number("M_RESOLUTION") > 0. {
        number("M_RESOLUTION")
    } else {
        number("RESOLUTION")
    };
    ensure!(
        resolution == 150. || resolution == 300.,
        "unsupported UD3 range resolution {resolution}"
    );
    let minimum = number("M_RANGE");
    let minimum = if minimum == 0. {
        number("RANGE")
    } else {
        minimum
    };
    Ok(Voltage {
        pulses: z.len() / nr / 16,
        z,
        ranges: nr,
        channels: 16,
        epoch: epoch + number("M_TIMEOFFSET"),
        minimum_range: minimum,
        sampling_rate: 150000000. / resolution,
    })
}
pub fn codes(interpolation: usize) -> Vec<C> {
    ["1000110110000010", "0100000101001110"]
        .iter()
        .flat_map(|s| {
            s.bytes().flat_map(|b| {
                std::iter::repeat_n(C::new(if b == b'1' { 1. } else { -1. }, 0.), interpolation)
            })
        })
        .collect()
}
fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    let n = v.len();
    let (_, middle, _) = v.select_nth_unstable_by(n / 2, f64::total_cmp);
    let high = *middle;
    if n % 2 == 1 {
        high
    } else {
        (high + v[..n / 2].iter().copied().fold(f64::NEG_INFINITY, f64::max)) / 2.
    }
}
fn bank(z: &[C], nr: usize, code: &[C], nf: usize) -> Result<Vec<C>> {
    let mut out = vec![C::new(0., 0.); nr * nf];
    let status = unsafe {
        crate::maarsy_mf(
            z.as_ptr(),
            1,
            nr,
            1,
            code.as_ptr(),
            code.len() / 2,
            nf,
            out.as_mut_ptr(),
        )
    };
    ensure!(status == 0, "native MF status={status}");
    Ok(out)
}
struct Detection {
    maxima: Vec<f64>,
    ranges: Vec<usize>,
    dopplers: Vec<usize>,
    snr: Vec<f64>,
}
fn detect(v: &Voltage, code: &[C], nf: usize, incoh: usize, swapped: bool) -> Result<Detection> {
    let nt = code.len() / 2;
    let np = v.pulses;
    let nr = v.ranges;
    let n = np - incoh + 1;
    let mut maxima = vec![0.; np * nr];
    let mut ranges = vec![0; n];
    let mut dopplers = vec![0; n];
    let mut peaks = vec![0.; n];
    let mut queue = VecDeque::new();
    let mut total = vec![0.; nr * nf];
    for pulse in 0..np {
        let channel: Vec<C> = (0..nr)
            .map(|r| v.z[(pulse * nr + r) * v.channels])
            .collect();
        let code_order = if (pulse + usize::from(swapped)) % 2 == 0 {
            code.to_vec()
        } else {
            code[nt..].iter().chain(&code[..nt]).copied().collect()
        };
        let frame = bank(&channel, nr, &code_order, nf)?;
        let power: Vec<_> = frame.iter().map(C::norm_sqr).collect();
        for (sum, x) in total.iter_mut().zip(&power) {
            *sum += x;
        }
        queue.push_back(power);
        if queue.len() > incoh {
            for (sum, x) in total.iter_mut().zip(queue.pop_front().unwrap()) {
                *sum -= x;
            }
        }
        if queue.len() == incoh {
            let row = pulse + 1 - incoh;
            let mut peak = -1.;
            for r in 0..nr {
                let mut high = -1.;
                for d in 0..nf {
                    let p = total[r * nf + d].max(0.);
                    if p > high {
                        high = p;
                    }
                    if p > peak {
                        peak = p;
                        ranges[row] = r;
                        dopplers[row] = d;
                    }
                }
                maxima[row * nr + r] = high;
            }
            peaks[row] = peak;
        }
    }
    let noise = median(&maxima);
    ensure!(noise > 0., "matched-filter noise floor is nonpositive");
    let snr = peaks.iter().map(|p| (p - noise) / noise).collect();
    for p in &mut maxima {
        *p = (*p - noise) / noise;
    }
    Ok(Detection {
        maxima,
        ranges,
        dopplers,
        snr,
    })
}
pub struct Measurement {
    pub ranges: Vec<f64>,
    pub range_indices: Vec<i64>,
    pub doppler_indices: Vec<i64>,
    pub snr: Vec<f64>,
    pub snr_array: Vec<f64>,
    pub zxc: Vec<C>,
    pub zpp: Vec<C>,
    pub keep: Vec<i64>,
    pub range_grid: Vec<f64>,
    pub rate_grid: Vec<f64>,
    pub aliased: bool,
    pub interpolation: usize,
}
pub fn measure(
    v: &Voltage,
    pairs: &[[usize; 2]],
    incoh: usize,
    fft_factor: usize,
    interpolation: usize,
) -> Result<Measurement> {
    ensure!(
        v.pulses >= incoh + 5 && incoh > 0 && fft_factor > 0 && interpolation > 0,
        "invalid MF extents"
    );
    let nr = v.ranges;
    let np = v.pulses;
    let ci = (v.sampling_rate * 2e-6).round() as usize;
    let code = codes(ci);
    let nf = 16 * ci * fft_factor;
    let a = detect(v, &code, nf, incoh, false)?;
    let b = detect(v, &code, nf, incoh, true)?;
    let aliased = b.snr.iter().sum::<f64>() > a.snr.iter().sum();
    let result = if aliased { b } else { a };
    let n = result.ranges.len();
    let pair_flat: Vec<_> = pairs.iter().flatten().copied().collect();
    let mut zxc = vec![C::new(0., 0.); n * pairs.len()];
    let mut zpp = vec![C::new(0., 0.); np];
    let code_order = if aliased {
        code[code.len() / 2..]
            .iter()
            .chain(&code[..code.len() / 2])
            .copied()
            .collect::<Vec<_>>()
    } else {
        code.clone()
    };
    let status = unsafe {
        crate::maarsy_correlations(
            v.z.as_ptr(),
            np,
            nr,
            v.channels,
            code_order.as_ptr(),
            code.len() / 2,
            nf,
            result.ranges.as_ptr(),
            result.dopplers.as_ptr(),
            n,
            incoh,
            pair_flat.as_ptr(),
            pairs.len(),
            zxc.as_mut_ptr(),
            zpp.as_mut_ptr(),
        )
    };
    ensure!(status == 0, "native correlation status={status}");
    let keep: Vec<i64> = (0..n)
        .filter(|i| result.snr[*i] >= 3. && zpp[*i].arg().abs() >= 0.25 && *i < np - incoh - 2)
        .map(|i| i as i64)
        .collect();
    let retained: std::collections::BTreeSet<_> = keep.iter().copied().collect();
    for i in 0..n {
        if !retained.contains(&(i as i64)) {
            zxc[i * pairs.len()..(i + 1) * pairs.len()].fill(C::new(f64::NAN, f64::NAN));
        }
    }
    let gate = 299792458. / v.sampling_rate / 2.;
    let range_grid: Vec<_> = (0..nr).map(|r| v.minimum_range + gate * r as f64).collect();
    let rate_grid: Vec<_> = (0..nf)
        .map(|i| {
            let bin = if i < (nf + 1) / 2 {
                i as f64
            } else {
                i as f64 - nf as f64
            };
            299792458. * bin * v.sampling_rate / nf as f64 / 53.5e6 / 2.
        })
        .collect();
    let mut ranges: Vec<_> = result.ranges.iter().map(|r| range_grid[*r]).collect();
    if interpolation > 1 && !aliased {
        ensure!(nr >= 3, "too few gates for reference interpolation");
        let hi_nr = nr * interpolation;
        let hi_codes = codes(ci * interpolation);
        let hi_nf = 16 * ci * interpolation * 2;
        let order: Vec<usize> = std::iter::once(0)
            .chain(2..nr)
            .chain(std::iter::once(1))
            .collect();
        let axis: Vec<f64> = order
            .iter()
            .map(|i| {
                if *i == 0 {
                    0.
                } else if *i == 1 {
                    nr as f64 + 1.
                } else {
                    *i as f64 + 0.5
                }
            })
            .collect();
        let mut hi = vec![C::new(0., 0.); np * hi_nr];
        for p in 0..np {
            for r in 0..hi_nr {
                let t = r as f64 / interpolation as f64 + 0.5 / interpolation as f64;
                let j = axis
                    .partition_point(|x| *x <= t)
                    .saturating_sub(1)
                    .min(nr - 2);
                let f = (t - axis[j]) / (axis[j + 1] - axis[j]);
                let x = v.z[(p * nr + order[j]) * v.channels] * (1. - f)
                    + v.z[(p * nr + order[j + 1]) * v.channels] * f;
                hi[p * hi_nr + r] = C::new(x.re as f32 as f64, x.im as f32 as f64);
            }
        }
        for &i in &keep {
            let i = i as usize;
            let mut total = vec![0.; hi_nr * hi_nf];
            for lag in 0..incoh {
                let p = i + lag;
                let nt = hi_codes.len() / 2;
                let code_order = if p % 2 == 0 {
                    hi_codes.clone()
                } else {
                    hi_codes[nt..]
                        .iter()
                        .chain(&hi_codes[..nt])
                        .copied()
                        .collect()
                };
                let frame = bank(&hi[p * hi_nr..(p + 1) * hi_nr], hi_nr, &code_order, hi_nf)?;
                for (sum, value) in total.iter_mut().zip(frame) {
                    *sum += value.norm_sqr();
                }
            }
            let index = (0..total.len())
                .max_by(|a, b| total[*a].total_cmp(&total[*b]).then_with(|| b.cmp(a)))
                .unwrap();
            ranges[i] = v.minimum_range + gate / interpolation as f64 * (index / hi_nf) as f64;
        }
    }
    Ok(Measurement {
        ranges,
        range_indices: result.ranges.iter().map(|r| *r as i64).collect(),
        doppler_indices: result.dopplers.iter().map(|d| *d as i64).collect(),
        snr: result.snr,
        snr_array: result.maxima,
        zxc,
        zpp,
        keep,
        range_grid,
        rate_grid,
        aliased,
        interpolation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn legacy_plain_resolution_header_is_read_without_guessing() {
        let path =
            std::env::temp_dir().join(format!("maarsy-legacy-header-{}.ud3", std::process::id()));
        let mut bytes =
            b"EXPTAG meso017\nGATES 2\nRESOLUTION 300\nRANGE 90000\nDATA 1000\n".to_vec();
        bytes.extend(vec![0_u8; 10 * 2 * 16 * 4]);
        std::fs::write(&path, bytes).unwrap();
        let v = read_ud3(&path).unwrap();
        assert_eq!(v.sampling_rate, 500000.);
        assert_eq!(v.minimum_range, 90000.);
        assert_eq!(v.pulses, 10);
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn compressed_raw_voltage_replays_without_unpacking_source() {
        use std::io::Write;
        let base = std::env::temp_dir().join(format!("maarsy-raw-{}.ud3", std::process::id()));
        let compressed = base.with_extension("ud3.bz2");
        let file = std::fs::File::create(&compressed).unwrap();
        let mut encoder = bzip2::write::BzEncoder::new(file, bzip2::Compression::default());
        encoder
            .write_all(
                b"EXPTAG meso017\nGATES 2\nM_GATES 2\nM_RESOLUTION 300\nM_RANGE 90000\nDATA 1000\n",
            )
            .unwrap();
        for _ in 0..10 * 2 * 16 {
            encoder.write_all(&[3, 0, 254, 255]).unwrap();
        }
        encoder.finish().unwrap();
        let v = read_ud3(&base).unwrap();
        assert_eq!(v.pulses, 10);
        assert_eq!(v.ranges, 2);
        assert_eq!(v.z[0], C::new(3., -2.));
        std::fs::remove_file(compressed).unwrap();
    }
    #[test]
    fn coded_echo_recovers_gate_and_doppler() {
        let np = 24;
        let nr = 64;
        let nc = 3;
        let code = codes(1);
        let nf = 512;
        let mut z: Vec<C> = (0..np * nr * nc)
            .map(|i| {
                C::new(
                    (i as f64 * 0.73).sin() * 0.01,
                    (i as f64 * 0.41).cos() * 0.01,
                )
            })
            .collect();
        for p in 0..np {
            for j in 0..16 {
                for ch in 0..nc {
                    z[(p * nr + 5 + j) * nc + ch] += 10.
                        * code[(p % 2) * 16 + j]
                        * C::from_polar(
                            1.,
                            std::f64::consts::TAU * 3. * j as f64 / nf as f64
                                + 0.6 * p as f64
                                + 0.2 * ch as f64,
                        );
                }
            }
        }
        let v = Voltage {
            z,
            pulses: np,
            ranges: nr,
            channels: nc,
            epoch: 0.,
            minimum_range: 90000.,
            sampling_rate: 500000.,
        };
        let m = measure(&v, &[[0, 1], [1, 2], [0, 2]], 4, 32, 1).unwrap();
        assert!(!m.aliased);
        assert_eq!(m.range_indices[0], 5);
        assert_eq!(m.doppler_indices[0], 3);
        assert!(!m.keep.is_empty());
        assert!((m.zpp[0].arg() + 0.6).abs() < 0.01);
        assert!((m.zxc[0].arg() + 0.2).abs() < 0.01);
    }
}
