//! Elevation-dependent Geminid radiant diagnostics with legacy error estimates.
#[cfg(feature = "pipeline")]
mod pipeline {
    use anyhow::{ensure, Context, Result};
    use clap::Parser;
    use maarsy_native::study::io;
    use nalgebra::{Matrix3, Vector3};
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use serde_json::json;
    use std::{
        collections::HashMap,
        path::{Path, PathBuf},
    };

    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        summary: PathBuf,
        #[arg(long)]
        geometry: PathBuf,
        #[arg(long)]
        legacy: PathBuf,
        #[arg(long)]
        reference: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 1000)]
        bootstrap: usize,
        /// Range applies to max(sigma_longitude, sigma_latitude), in degrees.
        #[arg(long, default_value_t = 0.)]
        sigma_min: f64,
        #[arg(long)]
        sigma_max: Option<f64>,
    }
    fn wrap(x: f64) -> f64 {
        (x + 180.).rem_euclid(360.) - 180.
    }
    fn q(x: &[f64], p: f64) -> f64 {
        let mut x = x.to_vec();
        x.sort_by(f64::total_cmp);
        let t = p * (x.len() - 1) as f64;
        x[t.floor() as usize] + t.fract() * (x[t.ceil() as usize] - x[t.floor() as usize])
    }
    fn expected(t: &[f64], solar: f64) -> Result<[f64; 2]> {
        let n = t.len() / 5;
        ensure!(
            n >= 2 && solar >= t[0] - 1. && solar <= t[5 * (n - 1)] + 1.,
            "outside moving-shower reference"
        );
        let j = (0..n)
            .take_while(|i| t[5 * i] <= solar)
            .last()
            .unwrap_or(0)
            .min(n - 2);
        let w = ((solar - t[5 * j]) / (t[5 * (j + 1)] - t[5 * j])).clamp(0., 1.);
        Ok([
            t[5 * j + 1] + w * wrap(t[5 * (j + 1) + 1] - t[5 * j + 1]),
            t[5 * j + 2] + w * (t[5 * (j + 1) + 2] - t[5 * j + 2]),
        ])
    }
    // Robust inverse-variance fit with an additional scatter term; x is per 10 deg.
    fn fit(x: &[f64], y: &[f64], sigma: &[f64], ids: &[usize]) -> [f64; 4] {
        let mut a = q(&ids.iter().map(|i| y[*i]).collect::<Vec<_>>(), 0.5);
        let mut b = 0.;
        let mut c = 0.;
        let mut extra = 0.;
        for _ in 0..12 {
            let residual: Vec<_> = ids
                .iter()
                .map(|i| {
                    let t = (x[*i] - 45.) / 10.;
                    y[*i] - a - b * t - c * t * t
                })
                .collect();
            let median = q(&residual, 0.5);
            let mad = 1.4826
                * q(
                    &residual
                        .iter()
                        .map(|r| (r - median).abs())
                        .collect::<Vec<_>>(),
                    0.5,
                );
            extra = (mad * mad
                - q(
                    &ids.iter().map(|i| sigma[*i].powi(2)).collect::<Vec<_>>(),
                    0.5,
                ))
            .max(0.);
            let mut normal = Matrix3::zeros();
            let mut rhs = Vector3::zeros();
            for (&i, r) in ids.iter().zip(&residual) {
                let v = (sigma[i] * sigma[i] + extra).max(1e-12);
                let huber = (1.5 * v.sqrt() / r.abs().max(1e-12)).min(1.);
                let w = huber / v;
                let t = (x[i] - 45.) / 10.;
                let basis = Vector3::new(1., t, t * t);
                normal += w * basis * basis.transpose();
                rhs += w * basis * y[i];
            }
            let Some(decomposition) = normal.cholesky() else {
                break;
            };
            let p = decomposition.solve(&rhs);
            a = p[0];
            b = p[1];
            c = p[2];
        }
        [a, b, c, extra.sqrt()]
    }
    fn ranks(x: &[f64]) -> Vec<f64> {
        let mut order: Vec<_> = (0..x.len()).collect();
        order.sort_by(|a, b| x[*a].total_cmp(&x[*b]));
        let mut r = vec![0.; x.len()];
        let mut i = 0;
        while i < x.len() {
            let mut j = i + 1;
            while j < x.len() && x[order[j]] == x[order[i]] {
                j += 1;
            }
            for k in i..j {
                r[order[k]] = (i + j - 1) as f64 / 2.;
            }
            i = j;
        }
        r
    }
    fn spearman(x: &[f64], y: &[f64]) -> f64 {
        let a = ranks(x);
        let b = ranks(y);
        let m = (x.len() - 1) as f64 / 2.;
        let xy = a
            .iter()
            .zip(&b)
            .map(|(a, b)| (a - m) * (b - m))
            .sum::<f64>();
        xy / (a.iter().map(|a| (a - m).powi(2)).sum::<f64>()
            * b.iter().map(|b| (b - m).powi(2)).sum::<f64>())
        .sqrt()
    }
    fn basename(s: &str) -> Result<String> {
        Ok(Path::new(s)
            .file_name()
            .context("missing filename")?
            .to_string_lossy()
            .into_owned())
    }
    pub fn run() -> Result<()> {
        let args = Args::parse();
        ensure!(args.bootstrap >= 100, "use at least 100 bootstrap draws");
        ensure!(
            args.sigma_min >= 0. && args.sigma_max.is_none_or(|v| v > args.sigma_min),
            "invalid uncertainty range"
        );
        ensure!(!args.output.exists(), "choose a new output directory");
        std::fs::create_dir_all(&args.output)?;
        let input = hdf5::File::open(&args.summary)?;
        let geo = hdf5::File::open(&args.geometry)?;
        let old = hdf5::File::open(&args.legacy)?;
        let names = io::strings(&input.dataset("event_name")?)?;
        let epochs = input.dataset("epoch_utc_unix")?.read_raw::<f64>()?;
        let gn = io::strings(&geo.dataset("event_name")?)?;
        let el = geo
            .dataset("apparent_radiant_elevation_deg")?
            .read_raw::<f64>()?;
        ensure!(gn.len() == el.len(), "geometry row mismatch");
        let gm: HashMap<_, _> = gn.iter().enumerate().map(|(i, n)| (n.clone(), i)).collect();
        ensure!(gm.len() == gn.len(), "duplicate geometry IDs");
        let on = io::strings(&old.dataset("fn")?)?;
        let sx = old.dataset("slon_std")?.read_raw::<f64>()?;
        let sy = old.dataset("slat_std")?.read_raw::<f64>()?;
        let old_lon = old.dataset("slon")?.read_raw::<f64>()?;
        ensure!(
            on.len() == sx.len() && on.len() == sy.len() && on.len() == old_lon.len(),
            "legacy row mismatch"
        );
        let mut om = HashMap::new();
        for (i, n) in on.iter().enumerate() {
            ensure!(om.insert(basename(n)?, i).is_none(), "duplicate legacy IDs");
        }
        let cases = ["original_gcrs", "calibrated_gcrs"];
        let radiants: Vec<_> = cases
            .iter()
            .map(|c| input.dataset(&format!("{c}/radiant"))?.read_raw::<f64>())
            .collect::<hdf5::Result<_>>()?;
        ensure!(
            radiants.iter().all(|r| r.len() == 6 * names.len()) && epochs.len() == names.len(),
            "radiant row mismatch"
        );
        let angles: Vec<Vec<Vec<f64>>> = radiants
            .iter()
            .map(|r| {
                (3..5)
                    .map(|a| r.chunks_exact(6).map(|r| r[a]).collect())
                    .collect()
            })
            .collect();
        let reference = hdf5::File::open(&args.reference)?
            .dataset("solar_longitude_sce_longitude_beta_vg_dispersion")?
            .read_raw::<f64>()?;
        ensure!(reference.len() % 5 == 0, "moving reference shape");
        let mut elevation = Vec::new();
        let mut sigma = vec![Vec::new(), Vec::new()];
        let mut matched = Vec::new();
        let mut valid = Vec::new();
        let mut risk = Vec::new();
        let mut old_index = Vec::new();
        let mut predicted = Vec::new();
        let mut residual = vec![vec![Vec::new(), Vec::new()]; 2];
        for (i, name) in names.iter().enumerate() {
            let j = *gm.get(name).context("event missing from geometry")?;
            ensure!(el[j].is_finite(), "invalid radiant elevation");
            elevation.push(el[j]);
            let k = om.get(name).copied();
            matched.push(k.is_some());
            old_index.push(k.map(|k| k as i64).unwrap_or(-1));
            let (a, b) = k.map(|k| (sx[k], sy[k])).unwrap_or((f64::NAN, f64::NAN));
            sigma[0].push(a);
            sigma[1].push(b);
            valid.push(a.is_finite() && a > 0. && b.is_finite() && b > 0.);
            risk.push(k.is_some_and(|k| a.is_finite() && 180. - wrap(old_lon[k]).abs() < 3. * a));
            let model = expected(&reference, radiants[0][6 * i + 5])?;
            predicted.extend(model);
            for c in 0..2 {
                residual[c][0].push(wrap(radiants[c][6 * i + 3] - model[0]));
                residual[c][1].push(radiants[c][6 * i + 4] - model[1]);
            }
        }
        let finite_positive = valid.clone();
        for i in 0..valid.len() {
            let s = sigma[0][i].max(sigma[1][i]);
            valid[i] = valid[i] && s >= args.sigma_min && args.sigma_max.is_none_or(|v| s < v);
        }
        let ids: Vec<_> = (0..names.len()).filter(|i| valid[*i]).collect();
        ensure!(
            ids.len() >= 20,
            "too few matched finite legacy uncertainties"
        );
        let out = hdf5::File::create(args.output.join("radiant_elevation.h5"))?;
        io::text_data(&out, "event_name", &names)?;
        io::data(&out, "epoch_utc_unix", &epochs, &[names.len()])?;
        io::data(
            &out,
            "apparent_radiant_elevation_deg",
            &elevation,
            &[names.len()],
        )?;
        io::data(
            &out,
            "legacy_sigma_longitude_deg",
            &sigma[0],
            &[names.len()],
        )?;
        io::data(&out, "legacy_sigma_latitude_deg", &sigma[1], &[names.len()])?;
        io::data(&out, "legacy_catalogue_row", &old_index, &[names.len()])?;
        io::data(&out, "legacy_match", &matched, &[names.len()])?;
        io::data(
            &out,
            "finite_positive_uncertainty",
            &finite_positive,
            &[names.len()],
        )?;
        io::data(&out, "uncertainty_range_mask", &valid, &[names.len()])?;
        io::data(
            &out,
            "uncertainty_range_min_inclusive_max_exclusive_deg",
            &[args.sigma_min, args.sigma_max.unwrap_or(f64::INFINITY)],
            &[2],
        )?;
        io::text_attr(&out,"uncertainty_selection","max(legacy_sigma_longitude_deg, legacy_sigma_latitude_deg) within the specified interval; no assumption about longitude-latitude covariance; same events in both phase-calibration variants")?;
        io::data(&out, "legacy_longitude_wrap_risk", &risk, &[names.len()])?;
        io::data(
            &out,
            "moving_reference_longitude_latitude_deg",
            &predicted,
            &[names.len(), 2],
        )?;
        io::text_attr(&out,"elevation_definition","apparent radiant elevation arcsin(-v_up/|v_ground|), original GCRS trajectory; fixed across calibration variants; not radar viewing elevation")?;
        io::text_attr(&out,"uncertainty_caveat","legacy 100-draw kepler_cov estimates, in degrees; formal reference-processing proxies, not re-estimated errors of new fits; excludes phase-calibration uncertainty; ordinary longitude std may be inflated by wrapping")?;
        io::text_attr(&out,"test","absolute Sun-centered ecliptic longitude and ecliptic latitude versus apparent radiant elevation, with no mean/reference subtraction; shared valid-error subset; robust inverse-variance quadratic in (elevation-45deg)/10deg with extra scatter and Huber weights; paired event bootstrap gives conditional 95 percent intervals. GMN residuals are retained separately, not plotted. Absolute-angle trends may also contain shower evolution and date-dependent sampling.")?;
        for (k, p) in [
            ("source_summary", &args.summary),
            ("source_geometry", &args.geometry),
            ("source_legacy", &args.legacy),
            ("source_reference", &args.reference),
        ] {
            io::text_attr(&out, k, &p.canonicalize()?.to_string_lossy())?;
        }
        let xv: Vec<_> = ids.iter().map(|i| elevation[*i]).collect();
        let rho: Vec<_> = (0..2)
            .map(|a| spearman(&xv, &ids.iter().map(|i| sigma[a][*i]).collect::<Vec<_>>()))
            .collect();
        io::data(
            &out,
            "sigma_elevation_spearman_longitude_latitude",
            &rho,
            &[2],
        )?;
        let mut rng = StdRng::seed_from_u64(20261119);
        let mut series = Vec::new();
        let mut slopes = vec![vec![Vec::new(), Vec::new()]; 2];
        let mut curvature = vec![vec![Vec::new(), Vec::new()]; 2];
        let mut changes = vec![vec![Vec::new(), Vec::new()]; 2];
        let nominal: Vec<Vec<_>> = (0..2)
            .map(|c| {
                (0..2)
                    .map(|a| fit(&elevation, &angles[c][a], &sigma[a], &ids))
                    .collect()
            })
            .collect();
        for _ in 0..args.bootstrap {
            let sample: Vec<_> = (0..ids.len())
                .map(|_| ids[rng.gen_range(0..ids.len())])
                .collect();
            for c in 0..2 {
                for a in 0..2 {
                    let pars = fit(&elevation, &angles[c][a], &sigma[a], &sample);
                    slopes[c][a].push(pars[1]);
                    curvature[c][a].push(pars[2]);
                    changes[c][a].push(3. * pars[1] - 6. * pars[2]);
                }
            }
        }
        for c in 0..2 {
            let group = out.create_group(cases[c])?;
            let mut axes = Vec::new();
            for a in 0..2 {
                let g = group.create_group(if a == 0 { "longitude" } else { "latitude" })?;
                io::data(
                    &g,
                    "radiant_minus_moving_reference_deg",
                    &residual[c][a],
                    &[names.len()],
                )?;
                io::data(&g, "radiant_angle_deg", &angles[c][a], &[names.len()])?;
                io::data(
                    &g,
                    "robust_fit_intercept_slope_quadratic_extra_scatter",
                    &nominal[c][a],
                    &[4],
                )?;
                let ci = [q(&slopes[c][a], 0.025), q(&slopes[c][a], 0.975)];
                io::data(&g, "slope_ci95_deg_per_10deg", &ci, &[2])?;
                let curve_ci = [q(&curvature[c][a], 0.025), q(&curvature[c][a], 0.975)];
                io::data(&g, "quadratic_ci95_deg_per_100deg2", &curve_ci, &[2])?;
                let change = [
                    3. * nominal[c][a][1] - 6. * nominal[c][a][2],
                    q(&changes[c][a], 0.025),
                    q(&changes[c][a], 0.975),
                ];
                io::data(
                    &g,
                    "angle_change_20_to_50deg_elevation_and_ci95",
                    &change,
                    &[3],
                )?;
                io::text_attr(&g,"fit_basis","1, (elevation_deg-45)/10, ((elevation_deg-45)/10)^2; fourth stored parameter is additional scatter in degrees")?;
                let mut bins = Vec::new();
                for b in -9..9 {
                    let lo = b as f64 * 10.;
                    let bin: Vec<_> = ids
                        .iter()
                        .copied()
                        .filter(|i| elevation[*i] >= lo && elevation[*i] < lo + 10.)
                        .collect();
                    if bin.len() < 5 {
                        continue;
                    }
                    let y: Vec<_> = bin.iter().map(|i| angles[c][a][*i]).collect();
                    let med = q(&y, 0.5);
                    let draws: Vec<_> = (0..args.bootstrap)
                        .map(|_| {
                            q(
                                &(0..bin.len())
                                    .map(|_| y[rng.gen_range(0..bin.len())])
                                    .collect::<Vec<_>>(),
                                0.5,
                            )
                        })
                        .collect();
                    let norm: Vec<_> = bin
                        .iter()
                        .map(|i| residual[c][a][*i] / sigma[a][*i])
                        .collect();
                    let normmed = q(&norm, 0.5);
                    let scatter = 1.4826
                        * q(
                            &norm.iter().map(|v| (v - normmed).abs()).collect::<Vec<_>>(),
                            0.5,
                        );
                    bins.push([
                        q(&bin.iter().map(|i| elevation[*i]).collect::<Vec<_>>(), 0.5),
                        med,
                        q(&draws, 0.025),
                        q(&draws, 0.975),
                        bin.len() as f64,
                        q(&bin.iter().map(|i| sigma[a][*i]).collect::<Vec<_>>(), 0.5),
                        scatter,
                    ]);
                }
                io::data(
                    &g,
                    "elevation_median_low_high_count_sigma_normalized_scatter",
                    &bins.iter().flatten().copied().collect::<Vec<_>>(),
                    &[bins.len(), 7],
                )?;
                println!(
                    "{} {}: slope {:.4} [{:.4},{:.4}] deg/10deg elevation",
                    cases[c],
                    if a == 0 { "longitude" } else { "latitude" },
                    nominal[c][a][1],
                    ci[0],
                    ci[1]
                );
                println!(
                    "  quadratic {:.4} [{:.4},{:.4}] deg/(10deg)^2",
                    nominal[c][a][2], curve_ci[0], curve_ci[1]
                );
                println!(
                    "  angle change 20-50deg: {:.4} [{:.4},{:.4}] deg",
                    change[0], change[1], change[2]
                );
                axes.push(json!({"angle":angles[c][a],"residual":residual[c][a],"fit":nominal[c][a],"slope_ci95":ci,"quadratic_ci95":curve_ci,"angle_change_20_50_ci95":change,"bins":bins}));
            }
            series.push(json!({"case":cases[c],"axes":axes}));
        }
        let delta: Vec<_> = (0..2)
            .map(|a| {
                let v: Vec<_> = slopes[1][a]
                    .iter()
                    .zip(&slopes[0][a])
                    .map(|(b, a)| b - a)
                    .collect();
                [
                    nominal[1][a][1] - nominal[0][a][1],
                    q(&v, 0.025),
                    q(&v, 0.975),
                ]
            })
            .collect();
        io::data(
            &out,
            "calibrated_minus_original_slope_and_ci95",
            &delta.iter().flatten().copied().collect::<Vec<_>>(),
            &[2, 3],
        )?;
        out.flush()?;
        let coverage = [
            ids.iter().filter(|i| elevation[**i] <= 20.).count(),
            ids.iter().filter(|i| elevation[**i] >= 50.).count(),
        ];
        io::data(
            &out,
            "count_at_or_below20_at_or_above50deg_elevation",
            &coverage.map(|v| v as u64),
            &[2],
        )?;
        let spec = json!({"kind":"geminid_elevation","events":names.len(),"matched":matched.iter().filter(|v|**v).count(),"valid":ids.len(),"sigma_min":args.sigma_min,"sigma_max":args.sigma_max,"comparison_endpoint_counts":coverage,"wrap_risk":risk.iter().filter(|v|**v).count(),"elevation":elevation,"sigma":sigma,"valid_mask":valid,"sigma_elevation_spearman":rho,"series":series,"slope_difference":delta});
        std::fs::write(
            args.output.join("plot_spec.json"),
            serde_json::to_vec_pretty(&spec)?,
        )?;
        println!("{} fixed Geminids; {} legacy matches; {} finite-positive pairs; sigma/elevation Spearman {:?}",names.len(),matched.iter().filter(|v|**v).count(),ids.len(),rho);
        Ok(())
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn wrapped_reference_and_linear_elevation_fit() {
            let table = vec![250., 179., 10., 35., 1., 252., -179., 12., 35., 1.];
            let e = expected(&table, 251.).unwrap();
            assert!(wrap(e[0] - 180.).abs() < 1e-12);
            assert_eq!(e[1], 11.);
            let x: Vec<_> = (0..50).map(|i| 10. + i as f64).collect();
            let y: Vec<_> = x.iter().map(|x| 2. + 0.3 * (x - 45.) / 10.).collect();
            let f = fit(&x, &y, &vec![0.5; 50], &(0..50).collect::<Vec<_>>());
            assert!((f[0] - 2.).abs() < 1e-9);
            assert!((f[1] - 0.3).abs() < 1e-9);
            assert!(f[2].abs() < 1e-9);
            let y: Vec<_> = x
                .iter()
                .map(|x| {
                    let t = (x - 45.) / 10.;
                    2. + 0.3 * t - 0.2 * t * t
                })
                .collect();
            let f = fit(&x, &y, &vec![0.5; 50], &(0..50).collect::<Vec<_>>());
            assert!((f[2] + 0.2).abs() < 1e-9);
            assert!((spearman(&x, &x) - 1.).abs() < 1e-12);
        }
    }
}
#[cfg(feature = "pipeline")]
fn main() -> anyhow::Result<()> {
    pipeline::run()
}
#[cfg(not(feature = "pipeline"))]
fn main() {
    eprintln!("Build with --features pipeline");
    std::process::exit(2);
}
