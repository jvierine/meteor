//! Independent hexagon tracks and anemone branch audit, without changing data.
#[cfg(feature = "pipeline")]
mod diagnostic {
    use anyhow::{ensure, Context, Result};
    use clap::{Parser, Subcommand};
    use maarsy_native::study::io;
    use mpi::traits::*;
    use nalgebra::{Matrix2, Vector2};
    use num_complex::Complex64 as C;
    use serde_json::json;
    use std::path::{Path, PathBuf};
    const K: f64 = std::f64::consts::TAU * 53.5e6 / 299792458.;
    #[derive(Parser)]
    struct Args {
        #[command(subcommand)]
        command: Action,
    }
    #[derive(Subcommand)]
    enum Action {
        Table {
            #[arg(long)]
            input: PathBuf,
            #[arg(long)]
            output: PathBuf,
        },
        Analyze {
            #[arg(long)]
            bundle: PathBuf,
            #[arg(long)]
            fits: PathBuf,
            #[arg(long)]
            summary: PathBuf,
            #[arg(long)]
            table: PathBuf,
            #[arg(long)]
            output: PathBuf,
            #[arg(long, default_value_t = 16.)]
            high_beta: f64,
        },
    }
    fn quantile(v: &[f64], q: f64) -> f64 {
        let mut a = v.to_vec();
        a.sort_by(f64::total_cmp);
        let p = q * (a.len() - 1) as f64;
        a[p.floor() as usize] + p.fract() * (a[p.ceil() as usize] - a[p.floor() as usize])
    }
    fn sep(a: [f64; 2], b: [f64; 2]) -> f64 {
        let (a, b) = (a.map(f64::to_radians), b.map(f64::to_radians));
        (a[1].sin() * b[1].sin() + a[1].cos() * b[1].cos() * (a[0] - b[0]).cos())
            .clamp(-1., 1.)
            .acos()
            .to_degrees()
    }
    fn direction_sep(a: [f64; 2], b: [f64; 2]) -> f64 {
        let za = (1. - a[0] * a[0] - a[1] * a[1]).max(0.).sqrt();
        let zb = (1. - b[0] * b[0] - b[1] * b[1]).max(0.).sqrt();
        (a[0] * b[0] + a[1] * b[1] + za * zb)
            .clamp(-1., 1.)
            .acos()
            .to_degrees()
    }
    fn prepare(input: &Path, output: &Path) -> Result<()> {
        let raw = std::fs::read(input)?;
        let rows: Vec<Vec<f64>> = String::from_utf8_lossy(&raw)
            .lines()
            .filter(|l| !l.starts_with('#'))
            .filter_map(|l| {
                let t: Vec<_> = l.split_whitespace().collect();
                if t.last() != Some(&"GEM") {
                    return None;
                }
                Some(t[..5].iter().map(|s| s.parse().unwrap()).collect())
            })
            .collect();
        ensure!(rows.len() > 20, "GEM table missing");
        std::fs::create_dir_all(output.parent().unwrap())?;
        let h = hdf5::File::create(output)?;
        io::data(
            &h,
            "solar_longitude_sce_longitude_beta_vg_dispersion",
            &rows.iter().flatten().copied().collect::<Vec<_>>(),
            &[rows.len(), 5],
        )?;
        io::text_attr(&h,"source","WMPL share/gmn_shower_table_20230518.txt, GEM rows, optical GMN shower reference; no model fitted to MAARSY")?;
        println!("{} time-dependent GEM reference rows", rows.len());
        Ok(())
    }
    fn shower_reference(table: &[f64], solar: f64) -> Result<[f64; 4]> {
        let n = table.len() / 5;
        ensure!(
            solar >= table[0] - 1. && solar <= table[5 * (n - 1)] + 1.,
            "outside GEM reference dates"
        );
        let j = (0..n)
            .take_while(|i| table[5 * i] <= solar)
            .last()
            .unwrap_or(0)
            .min(n - 2);
        let w = ((solar - table[5 * j]) / (table[5 * (j + 1)] - table[5 * j])).clamp(0., 1.);
        Ok(std::array::from_fn(|i| {
            table[5 * j + i + 1] + w * (table[5 * (j + 1) + i + 1] - table[5 * j + i + 1])
        }))
    }
    fn coherence(z: &[C], b: &[[f64; 2]], u: [f64; 2], range: std::ops::Range<usize>) -> f64 {
        let n = range.len();
        range
            .map(|j| z[j] * C::from_polar(1., -b[j][0] * u[0] - b[j][1] * u[1]))
            .sum::<C>()
            .re
            / n as f64
    }
    fn refine(z: &[C], b: &[[f64; 2]], mut u: [f64; 2]) -> [f64; 2] {
        for _ in 0..12 {
            let (mut ds, mut dd) = ([C::new(0., 0.); 2], [C::new(0., 0.); 3]);
            for j in 0..3 {
                let q = z[j] * C::from_polar(1., -b[j][0] * u[0] - b[j][1] * u[1]);
                ds[0] += q * C::new(0., -b[j][0]);
                ds[1] += q * C::new(0., -b[j][1]);
                dd[0] -= q * b[j][0].powi(2);
                dd[1] -= q * b[j][0] * b[j][1];
                dd[2] -= q * b[j][1].powi(2);
            }
            let g = Vector2::new(ds[0].re, ds[1].re);
            let h = Matrix2::new(dd[0].re, dd[1].re, dd[1].re, dd[2].re);
            if h[(0, 0)] >= 0. || h.determinant() <= 0. {
                break;
            }
            let d = -h.try_inverse().unwrap() * g;
            if d.norm() < 1e-10 {
                break;
            }
            let d = d * (0.03 / d.norm()).min(1.);
            let old = coherence(z, b, u, 0..3);
            let mut alpha = 1.;
            let mut found = false;
            for _ in 0..12 {
                let p = [u[0] + alpha * d[0], u[1] + alpha * d[1]];
                if p[0].hypot(p[1]) < 0.9 && coherence(z, b, p, 0..3) > old {
                    u = p;
                    found = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !found {
                break;
            }
        }
        u
    }
    fn hex_seed(z: &[C], b: &[[f64; 2]], inv: &Matrix2<f64>) -> [f64; 2] {
        let v = inv * Vector2::new(z[0].arg(), z[1].arg());
        let pred = b[2][0] * v[0] + b[2][1] * v[1];
        let phases = [
            z[0].arg(),
            z[1].arg(),
            z[2].arg()
                + std::f64::consts::TAU * ((pred - z[2].arg()) / std::f64::consts::TAU).round(),
        ];
        let mut normal = Matrix2::zeros();
        let mut rhs = Vector2::zeros();
        for j in 0..3 {
            let q = Vector2::new(b[j][0], b[j][1]);
            normal += q * q.transpose();
            rhs += q * phases[j];
        }
        let u = normal.try_inverse().unwrap() * rhs;
        refine(z, b, [u[0], u[1]])
    }
    fn aliases(seed: [f64; 2], inv: &Matrix2<f64>, maximum: i32) -> Vec<[f64; 2]> {
        (-maximum..=maximum)
            .flat_map(|i| {
                (-maximum..=maximum).filter_map(move |j| {
                    let a = inv
                        * Vector2::new(
                            std::f64::consts::TAU * i as f64,
                            std::f64::consts::TAU * j as f64,
                        );
                    let p = [seed[0] + a[0], seed[1] + a[1]];
                    (p[0].hypot(p[1]) <= 60_f64.to_radians().sin()).then_some(p)
                })
            })
            .collect()
    }
    fn run_all(
        bundle: &Path,
        fits: &Path,
        summary: &Path,
        table: &Path,
        output: &Path,
        high_beta: f64,
    ) -> Result<()> {
        let universe = mpi::initialize().context("MPI init")?;
        let world = universe.world();
        std::fs::create_dir_all(output.join("events"))?;
        let s = hdf5::File::open(summary)?;
        let names = io::strings(&s.dataset("event_name")?)?;
        let radiants = s.dataset("calibrated_gcrs/radiant")?.read_raw::<f64>()?;
        let beta: Vec<_> = radiants.chunks_exact(6).map(|r| r[4]).collect();
        let mut high: Vec<_> = (0..names.len()).filter(|i| beta[*i] >= high_beta).collect();
        high.sort_by(|a, b| beta[*b].total_cmp(&beta[*a]));
        let mut examples: Vec<_> = high.iter().take(6).copied().collect();
        let moderate: Vec<_> = high.iter().copied().filter(|i| beta[*i] < 20.).collect();
        if !moderate.is_empty() {
            for j in 0..6 {
                let i = moderate[j * (moderate.len() - 1) / 5];
                if !examples.contains(&i) {
                    examples.push(i);
                }
            }
        }
        for bad in examples.clone().iter().take(6) {
            if let Some(control) = (0..names.len())
                .filter(|i| {
                    beta[*i] >= 10. && beta[*i] <= 12. && names[*i][..8] == names[*bad][..8]
                })
                .min_by(|a, b| (beta[*a] - 11.).abs().total_cmp(&(beta[*b] - 11.).abs()))
            {
                if !examples.contains(&control) {
                    examples.push(control);
                }
            }
        }
        let reference = hdf5::File::open(table)?
            .dataset("solar_longitude_sce_longitude_beta_vg_dispersion")?
            .read_raw::<f64>()?;
        let h = hdf5::File::open(bundle)?;
        let old_phase = h.dataset("reference_phase_deg")?.read_raw::<f64>()?;
        let update = h.dataset("phase_correction_rad")?.read_raw::<f64>()?;
        let first = h.group(&names[0])?;
        let pairs = first.dataset("receiver_pairs")?.read_raw::<u64>()?;
        let xy = first.dataset("receiver_xy_m")?.read_raw::<f64>()?;
        let nb = pairs.len() / 2;
        ensure!(nb >= 24, "missing baselines");
        let b: Vec<_> = pairs
            .chunks_exact(2)
            .map(|p| {
                [
                    -K * (xy[2 * p[1] as usize] - xy[2 * p[0] as usize]),
                    -K * (xy[2 * p[1] as usize + 1] - xy[2 * p[0] as usize + 1]),
                ]
            })
            .collect();
        let inv = Matrix2::new(b[0][0], b[0][1], b[1][0], b[1][1])
            .try_inverse()
            .context("hexagons do not span two dimensions")?;
        let maximum = (b[..3].iter().map(|b| b[0].hypot(b[1])).fold(0., f64::max)
            / std::f64::consts::TAU)
            .ceil() as i32
            + 3;
        if world.rank() == 0 {
            println!("{} events, {} high-beta, {} examples; hex lengths m {:?}; anemone lengths m min/max {:?}",names.len(),high.len(),examples.len(),b[..3].iter().map(|b|b[0].hypot(b[1])/K).collect::<Vec<_>>(),[b[3..24].iter().map(|b|b[0].hypot(b[1])/K).fold(f64::INFINITY,f64::min),b[3..24].iter().map(|b|b[0].hypot(b[1])/K).fold(0.,f64::max)]);
        }
        let side = 301;
        let extent = 35_f64.to_radians().sin();
        let grid: Vec<_> = (0..side)
            .flat_map(|y| {
                (0..side).map(move |x| {
                    [
                        -extent + 2. * extent * x as f64 / (side - 1) as f64,
                        -extent + 2. * extent * y as f64 / (side - 1) as f64,
                    ]
                })
            })
            .collect();
        let steering: Vec<_> = grid
            .iter()
            .flat_map(|u| {
                b[..24]
                    .iter()
                    .map(move |b| C::from_polar(1., -b[0] * u[0] - b[1] * u[1]))
            })
            .collect();
        for (index, name) in names
            .iter()
            .enumerate()
            .skip(world.rank() as usize)
            .step_by(world.size() as usize)
        {
            let dest = output.join("events").join(name);
            if dest.exists() {
                continue;
            }
            let g = h.group(name)?;
            let t = g.dataset("relative_time_s")?.read_raw::<f64>()?;
            let range = g.dataset("range_m")?.read_raw::<f64>()?;
            let snr = g.dataset("snr_linear")?.read_raw::<f64>()?;
            let mask = g.dataset("original_fit_mask")?.read_raw::<bool>()?;
            let los = g.dataset("calibrated/unit_los_enu")?.read_raw::<f64>()?;
            let raw = g.dataset("raw_cross_correlation")?.read_raw::<C>()?;
            let n = t.len();
            ensure!(
                raw.len() == n * nb && los.len() == 3 * n,
                "event dimensions"
            );
            let z: Vec<_> = raw
                .iter()
                .enumerate()
                .map(|(i, z)| {
                    let a = pairs[2 * (i % nb)] as usize;
                    let b = pairs[2 * (i % nb) + 1] as usize;
                    z / z.norm().max(1e-30)
                        * C::from_polar(
                            1.,
                            (old_phase[b] - old_phase[a]).to_radians() + update[b] - update[a],
                        )
                })
                .collect();
            let anchor = (0..n).max_by(|a, b| snr[*a].total_cmp(&snr[*b])).unwrap();
            let seeds: Vec<_> = z.chunks_exact(nb).map(|r| hex_seed(r, &b, &inv)).collect();
            let mut hex = vec![[0.; 2]; n];
            let mut near = Vec::new();
            let mut residual = Vec::new();
            let mut coh = Vec::new();
            let order = std::iter::once(anchor)
                .chain(anchor + 1..n)
                .chain((0..anchor).rev());
            for i in order {
                let family = aliases(seeds[i], &inv, maximum);
                ensure!(!family.is_empty(), "no visible hex branch");
                let parent = if i == anchor {
                    [0., 0.]
                } else {
                    // A fixed independent anchor avoids following a noisy
                    // pulse into the next hexagon grating lobe.
                    hex[anchor]
                };
                hex[i] = *family
                    .iter()
                    .min_by(|a, b| {
                        (a[0] - parent[0])
                            .hypot(a[1] - parent[1])
                            .total_cmp(&(b[0] - parent[0]).hypot(b[1] - parent[1]))
                    })
                    .unwrap();
            }
            for i in 0..n {
                let u = [los[3 * i], los[3 * i + 1]];
                let family = aliases(seeds[i], &inv, maximum);
                let best = *family
                    .iter()
                    .min_by(|a, b| {
                        (a[0] - u[0])
                            .hypot(a[1] - u[1])
                            .total_cmp(&(b[0] - u[0]).hypot(b[1] - u[1]))
                    })
                    .unwrap();
                near.extend(best);
                residual.push(direction_sep(best, u));
                coh.extend([
                    coherence(&z[i * nb..(i + 1) * nb], &b, u, 0..3),
                    coherence(&z[i * nb..(i + 1) * nb], &b, hex[i], 0..3),
                    coherence(&z[i * nb..(i + 1) * nb], &b, u, 3..24),
                ]);
            }
            let ref_file = hdf5::File::open(fits.join(name))?;
            let original = ref_file.dataset("reference_radiant")?.read_raw::<f64>()?;
            let predicted = shower_reference(&reference, original[5]);
            let predicted = predicted?;
            let separation = sep([original[3], original[4]], [predicted[0], predicted[1]]);
            let selected = separation <= 5. && original[2] >= 30000. && original[2] <= 40000.;
            let tmp = dest.with_extension("partial.h5");
            let out = hdf5::File::create(&tmp)?;
            io::scalar(
                &out,
                "epoch_utc_unix",
                &g.dataset("epoch_utc_unix")?.read_scalar::<f64>()?,
            )?;
            io::data(&out, "radiant", &radiants[6 * index..6 * index + 6], &[6])?;
            io::data(&out, "reference_radiant", &original, &[6])?;
            io::data(
                &out,
                "gmn_reference_sce_lon_beta_vg_dispersion",
                &predicted,
                &[4],
            )?;
            io::scalar(&out, "time_dependent_member_5deg", &selected)?;
            io::scalar(&out, "time_dependent_separation_deg", &separation)?;
            io::data(&out, "relative_time_s", &t, &[n])?;
            io::data(&out, "snr_linear", &snr, &[n])?;
            io::data(&out, "original_fit_mask", &mask, &[n])?;
            io::data(&out, "range_m", &range, &[n])?;
            let fitted = ref_file
                .dataset("calibrated_gcrs/predicted")?
                .read_raw::<f64>()?;
            io::data(
                &out,
                "trajectory_predicted",
                &fitted,
                &[fitted.len() / 4, 4],
            )?;
            io::data(
                &out,
                "hex_only_unit_east_north",
                &hex.iter().flatten().copied().collect::<Vec<_>>(),
                &[n, 2],
            )?;
            io::data(&out, "nearest_hex_alias_unit_east_north", &near, &[n, 2])?;
            io::data(
                &out,
                "anemone_selected_unit_east_north",
                &los.chunks_exact(3)
                    .flat_map(|p| [p[0], p[1]])
                    .collect::<Vec<_>>(),
                &[n, 2],
            )?;
            io::data(
                &out,
                "hex_anemone_nearest_alias_separation_deg",
                &residual,
                &[n],
            )?;
            io::data(
                &out,
                "hex_at_anemone_hex_max_anemone_coherence",
                &coh,
                &[n, 3],
            )?;
            io::scalar(&out, "anchor_index", &(anchor as u64))?;
            let family = aliases(seeds[anchor], &inv, maximum);
            io::data(
                &out,
                "anchor_hex_alias_unit_east_north",
                &family.iter().flatten().copied().collect::<Vec<_>>(),
                &[family.len(), 2],
            )?;
            if examples.contains(&index) {
                let row = &z[anchor * nb..(anchor + 1) * nb];
                let mut maps = [Vec::new(), Vec::new()];
                for j in 0..grid.len() {
                    let mut hex = C::new(0., 0.);
                    let mut ant = C::new(0., 0.);
                    for k in 0..24 {
                        let v = row[k] * steering[j * 24 + k];
                        if k < 3 {
                            hex += v;
                        } else {
                            ant += v;
                        }
                    }
                    maps[0].push(hex.re / 3.);
                    maps[1].push(ant.re / 21.);
                }
                io::data(&out, "map_hex_coherence", &maps[0], &[side, side])?;
                io::data(&out, "map_anemone_coherence", &maps[1], &[side, side])?;
                io::scalar(&out, "map_direction_cosine_extent", &extent)?;
            }
            io::text_attr(&out,"hex_convention","Hex only: independent 3-baseline phase fit; closest-to-zenith alias at strongest pulse, then closest alias to that fixed hex-only anchor. No anemone guide. Positions outside the central hex cell remain ambiguous. The separate nearest_hex_alias diagnostic picks only the alias family closest to the already published anemone branch and must not be described as independent. All phase agreement values are mean real normalized cross-phase residuals, not probabilities.")?;
            drop(out);
            std::fs::rename(tmp, dest)?;
            if index % 100 == 0 {
                println!("rank {} {}/{}", world.rank(), index + 1, names.len());
            }
        }
        world.barrier();
        if world.rank() != 0 {
            return Ok(());
        }
        let out = hdf5::File::create(output.join("summary.h5"))?;
        io::text_data(&out, "event_name", &names)?;
        let mut rows = Vec::new();
        let mut cases = Vec::new();
        for (index, name) in names.iter().enumerate() {
            let h = hdf5::File::open(output.join("events").join(name))?;
            let mask = h.dataset("original_fit_mask")?.read_raw::<bool>()?;
            let sep = h
                .dataset("hex_anemone_nearest_alias_separation_deg")?
                .read_raw::<f64>()?;
            let vals: Vec<_> = sep
                .iter()
                .zip(&mask)
                .filter_map(|(v, m)| m.then_some(*v))
                .collect();
            let coh = h
                .dataset("hex_at_anemone_hex_max_anemone_coherence")?
                .read_raw::<f64>()?;
            let deficit: Vec<_> = coh
                .chunks_exact(3)
                .zip(&mask)
                .filter_map(|(c, m)| m.then_some(c[1] - c[0]))
                .collect();
            let los = h
                .dataset("anemone_selected_unit_east_north")?
                .read_raw::<f64>()?;
            let zenith: Vec<_> = los
                .chunks_exact(2)
                .zip(&mask)
                .filter_map(|(u, m)| {
                    m.then_some(u[0].hypot(u[1]).clamp(0., 1.).asin().to_degrees())
                })
                .collect();
            let snr = h.dataset("snr_linear")?.read_raw::<f64>()?;
            let snr_cut = quantile(
                &snr.iter()
                    .zip(&mask)
                    .filter_map(|(s, m)| m.then_some(*s))
                    .collect::<Vec<_>>(),
                0.75,
            );
            let strong: Vec<_> = sep
                .iter()
                .zip(&mask)
                .zip(&snr)
                .filter_map(|((v, m), s)| (*m && *s >= snr_cut).then_some(*v))
                .collect();
            let row = [
                h.dataset("epoch_utc_unix")?.read_scalar::<f64>()?,
                beta[index],
                quantile(&vals, 0.5),
                quantile(&vals, 0.95),
                quantile(&deficit, 0.5),
                h.dataset("time_dependent_separation_deg")?
                    .read_scalar::<f64>()?,
                if h.dataset("time_dependent_member_5deg")?
                    .read_scalar::<bool>()?
                {
                    1.
                } else {
                    0.
                },
                quantile(&zenith, 0.5),
                quantile(&strong, 0.5),
                10. * snr.iter().copied().fold(0., f64::max).log10(),
            ];
            rows.extend(row);
            if examples.contains(&index) {
                cases.push(json!({"event":name,"high_beta":beta[index]>=high_beta,"beta_deg":beta[index],"median_hex_anemone_separation_deg":row[2],"q95_hex_anemone_separation_deg":row[3],"hex_coherence_deficit":row[4],"time_dependent_separation_deg":row[5],"moving_member":row[6]>0.}));
            }
        }
        io::data(&out,"epoch_beta_median_hex_sep_p95_hex_sep_phase_deficit_moving_separation_moving_member_zenith_strong_sep_peak_snr",&rows,&[names.len(),10])?;
        io::data(&out, "receiver_xy_m", &xy, &[xy.len() / 2, 2])?;
        io::data(&out, "receiver_pairs", &pairs, &[nb, 2])?;
        io::data(
            &out,
            "hex_alias_basis_direction_cosines",
            &(inv * std::f64::consts::TAU).as_slice(),
            &[2, 2],
        )?;
        io::text_attr(&out,"selection","The broad existing paired sample is retained for diagnosis. High beta means recalibrated beta>=16 deg. Moving membership uses the ORIGINAL catalogue-reference state, a 5-degree cone about interpolated GMN SCE radiant at detection solar longitude, and unchanged 30-40 km/s speed limits. This does not recover events absent from the original broad fit sample.")?;
        let spec = json!({"kind":"hex_diagnostics","events":names.len(),"high_beta_events":high.len(),"cases":cases,"rows":rows.chunks_exact(10).collect::<Vec<_>>()});
        io::text_attr(&out, "summary_json", &serde_json::to_string(&spec)?)?;
        drop(out);
        std::fs::write(
            output.join("plot_spec.json"),
            serde_json::to_vec_pretty(&spec)?,
        )?;
        println!(
            "{} high-beta events; {} moving-reference members of {} existing paired events",
            high.len(),
            rows.chunks_exact(10).filter(|r| r[6] > 0.).count(),
            names.len()
        );
        Ok(())
    }
    pub fn run() -> Result<()> {
        match Args::parse().command {
            Action::Table { input, output } => prepare(&input, &output),
            Action::Analyze {
                bundle,
                fits,
                summary,
                table,
                output,
                high_beta,
            } => run_all(&bundle, &fits, &summary, &table, &output, high_beta),
        }
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn hex_tracks_physical_direction_and_all_aliases() {
            let b = vec![[20., -4.], [3., 25.], [-17., 29.]];
            let inv = Matrix2::new(20., -4., 3., 25.).try_inverse().unwrap();
            let u = [0.03, -0.04];
            let z: Vec<_> = b
                .iter()
                .map(|b| C::from_polar(1., b[0] * u[0] + b[1] * u[1]))
                .collect();
            let p = hex_seed(&z, &b, &inv);
            assert!((p[0] - u[0]).hypot(p[1] - u[1]) < 1e-8);
            for p in aliases(p, &inv, 3) {
                assert!((coherence(&z, &b, p, 0..3) - 1.).abs() < 1e-10);
            }
        }
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    diagnostic::run()
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    panic!("enable pipeline")
}
