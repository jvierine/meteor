//! Article-sized catalogue/phase diagnostics; scientific provenance stays in code.
use anyhow::Result;
use nalgebra::Vector3;
use rand::{rngs::StdRng, Rng, SeedableRng};
use rustplotlib::*;
use serde_json::Value;
use std::{collections::HashMap, path::Path};
mod pointing;
mod pointing_elevation;
mod refraction;
mod hex;
mod selection;
mod elevation;
mod diurnal_beta;
fn numbers(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}
fn quantile(v: &[f64], q: f64) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    let p = q * (v.len() - 1) as f64;
    v[p.floor() as usize] + (v[p.ceil() as usize] - v[p.floor() as usize]) * p.fract()
}
fn hourly(hour: &[f64], values: &[f64]) -> Vec<[f64; 5]> {
    let mut rng = StdRng::seed_from_u64(20261118);
    (0..24)
        .filter_map(|h| {
            let v: Vec<_> = hour
                .iter()
                .zip(values)
                .filter_map(|(t, v)| (*t >= h as f64 && *t < (h + 1) as f64).then_some(*v))
                .collect();
            if v.len() < 5 {
                return None;
            }
            let draw: Vec<_> = (0..200)
                .map(|_| {
                    quantile(
                        &(0..v.len())
                            .map(|_| v[rng.gen_range(0..v.len())])
                            .collect::<Vec<_>>(),
                        0.5,
                    )
                })
                .collect();
            Some([
                h as f64 + 0.5,
                quantile(&v, 0.5),
                quantile(&draw, 0.025),
                quantile(&draw, 0.975),
                v.len() as f64,
            ])
        })
        .collect()
}
struct Geometry {
    hour: Vec<f64>,
    speed: Vec<Vec<f64>>,
    elevation: Vec<f64>,
    sensitivity: Vec<f64>,
}
fn asymptote(r: Vector3<f64>, v: Vector3<f64>) -> Vector3<f64> {
    let h = r.cross(&v);
    let ecc = v.cross(&h) / 3.986004418e14 - r / r.norm();
    let e = ecc.norm();
    let p = ecc / e;
    let q = h.normalize().cross(&p);
    let nu = -(-1. / e).acos();
    -(-nu.sin() * p + (e + nu.cos()) * q).normalize()
}
fn geometry(input: &Path, summary: &Path, dest: &Path) -> Result<Geometry> {
    let input: Value = serde_json::from_str(&std::fs::read_to_string(input)?)?;
    let h = hdf5::File::open(summary.with_file_name("radiant_history.h5"))?;
    let names: Vec<_> = h
        .dataset("event_name")?
        .read_raw::<hdf5::types::VarLenUnicode>()?
        .iter()
        .map(ToString::to_string)
        .collect();
    let rows: HashMap<_, _> = input["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            (
                (r["event"].as_str().unwrap(), r["case"].as_str().unwrap()),
                r,
            )
        })
        .collect();
    let lat = 69.29836217360676_f64.to_radians();
    let lon = 16.04139069818655_f64.to_radians();
    let up = Vector3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
    let mut g = Geometry {
        hour: Vec::new(),
        speed: vec![Vec::new(); 3],
        elevation: Vec::new(),
        sensitivity: Vec::new(),
    };
    for name in &names {
        for (i, case) in ["original_enu", "original_gcrs", "calibrated_gcrs"]
            .iter()
            .enumerate()
        {
            let r = rows
                .get(&(name.as_str(), *case))
                .ok_or_else(|| anyhow::anyhow!("missing {name} {case}"))?;
            let v = Vector3::from_column_slice(&numbers(&r["velocity_ecef_mps"]));
            g.speed[i].push(v.norm() / 1000.);
            if i == 1 {
                g.hour.push(
                    (r["epoch_utc_unix"].as_f64().unwrap() / 3600. + 16.04139069818655 / 15.)
                        .rem_euclid(24.),
                );
                g.elevation
                    .push((-v.dot(&up) / v.norm()).clamp(-1., 1.).asin().to_degrees());
                let pos = Vector3::from_column_slice(&numbers(&r["position_ecef_m"]));
                let spin = Vector3::new(0., 0., 7.292115e-5).cross(&pos);
                let high = asymptote(pos, v * (1. + 500. / v.norm()) + spin);
                let low = asymptote(pos, v * (1. - 500. / v.norm()) + spin);
                g.sensitivity
                    .push(high.cross(&low).norm().atan2(high.dot(&low)).to_degrees());
            }
        }
    }
    let out = hdf5::File::create(dest.join("radiant_geometry.h5"))?;
    for (key, v) in [
        ("local_mean_solar_hour", &g.hour),
        ("apparent_radiant_elevation_deg", &g.elevation),
        ("radiant_sensitivity_deg_per_km_s", &g.sensitivity),
    ] {
        out.new_dataset_builder().with_data(v).create(key)?;
    }
    for (i, key) in [
        "original_enu_ground_speed_km_s",
        "original_gcrs_ground_speed_km_s",
        "calibrated_gcrs_ground_speed_km_s",
    ]
    .iter()
    .enumerate()
    {
        out.new_dataset_builder()
            .with_data(&g.speed[i])
            .create(*key)?;
    }
    std::fs::write(
        dest.join("geometry_spec.json"),
        serde_json::to_vec(
            &serde_json::json!({"hourly_elevation":hourly(&g.hour,&g.elevation),"apparent_elevation_definition":"arcsin(-v_up/|v_ground|), original GCRS fit; not radar beam elevation","speed_sensitivity":"symmetric +/-500 m/s ground-speed perturbation, same measured direction and position; Earth rotation retained; incoming two-body asymptote angular separation per 1 km/s"}),
        )?,
    )?;
    let names: Vec<hdf5::types::VarLenUnicode> = names
        .iter()
        .map(|s| s.parse())
        .collect::<std::result::Result<_, _>>()?;
    out.new_dataset_builder()
        .with_data(&names)
        .create("event_name")?;
    println!("Apparent elevation median {:.3} deg; speed-only radiant sensitivity median {:.4}, 95% range {:.4}..{:.4} deg/(km/s)",quantile(&g.elevation,0.5),quantile(&g.sensitivity,0.5),quantile(&g.sensitivity,0.025),quantile(&g.sensitivity,0.975));
    Ok(g)
}
fn rgb(style: &LineStyle) -> [f64; 3] {
    [1, 3, 5].map(|i| u8::from_str_radix(&style.color[i..i + 2], 16).unwrap() as f64 / 255.)
}
fn raw_hourly_summary(input: &mut Value) {
    let hours: Vec<_> = numbers(&input["december_utc_day"])
        .iter()
        .map(|d| (d.fract() * 24. + 16.04139069818655 / 15.).rem_euclid(24.))
        .collect();
    for series in input["series"].as_array_mut().unwrap() {
        for axis in series["axes"].as_array_mut().unwrap() {
            let raw = numbers(&axis["raw"]);
            let center = quantile(&raw, 0.5);
            let centered: Vec<_> = raw.iter().map(|v| v - center).collect();
            axis["hourly"] = serde_json::json!(hourly(&hours, &centered));
            axis.as_object_mut()
                .unwrap()
                .remove("daily_peak_to_peak_deg");
            axis.as_object_mut()
                .unwrap()
                .remove("daily_peak_to_peak_ci95_deg");
            axis.as_object_mut().unwrap().remove("solar_slope");
        }
    }
    input["hourly_definition"] = serde_json::json!("Direct hourly medians after subtracting the overall median only; no trend or harmonic model");
}
fn speed_hypothesis(input: &Value, dest: &Path) -> Result<()> {
    let mut f = ArticleLayout::new(179.324, 11.)?.figure(1., 153.)?;
    let variants = &input["variants"].as_array().unwrap()[..2];
    let names = [r"$\mathrm{Original}$", r"$\mathrm{Recalibrated}$"];
    for axis in 0..2 {
        let bounds: Vec<_> = variants
            .iter()
            .flat_map(|v| v["series"].as_array().unwrap())
            .flat_map(|s| s["axes"][axis]["hourly"].as_array().unwrap())
            .flat_map(|b| [b[2].as_f64().unwrap(), b[3].as_f64().unwrap()])
            .collect();
        let lo = bounds.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = bounds.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let pad = (hi - lo) * 0.1;
        for (column, variant) in variants.iter().enumerate() {
            let mut axes = Axes::new(
                [0., 24.],
                [lo - pad, hi + pad],
                r"$\mathrm{Local\ mean\ solar\ time}\;[\mathrm h]$",
                if axis == 0 {
                    r"$\Delta(\lambda-\lambda_\odot)\;[{}^\circ]$"
                } else {
                    r"$\Delta\beta\;[{}^\circ]$"
                },
            );
            axes.xticks = vec![0., 6., 12., 18., 24.];
            let mut p = Panel::new(
                Rect::new(18. + column as f64 * 91., 35. + axis as f64 * 64., 59., 33.),
                axes,
            );
            for (i, s) in variant["series"].as_array().unwrap().iter().enumerate() {
                let bins = s["axes"][axis]["hourly"].as_array().unwrap();
                let points: Vec<_> = bins
                    .iter()
                    .map(|b| [b[0].as_f64().unwrap(), b[1].as_f64().unwrap()])
                    .collect();
                let errors: Vec<_> = bins
                    .iter()
                    .map(|b| [b[2].as_f64().unwrap(), b[3].as_f64().unwrap()])
                    .collect();
                let style = LineStyle::for_series(i);
                p.errorbars(&points, None, Some(&errors), &style.color, 0.6, 1.4, 0.7)?;
                p.push(Layer::Line(style.line(points.clone())));
                p.markers(
                    &mut f,
                    &points,
                    &MarkerStyle {
                        shape: if i == 0 {
                            MarkerShape::Circle
                        } else {
                            MarkerShape::Triangle
                        },
                        size_pt: 2.4,
                        color: rgb(&style),
                    },
                )?;
            }
            if axis == 0 {
                let mut legend = Legend::new(
                    (0..2)
                        .map(|i| LegendEntry::line(names[i], LineStyle::for_series(i).color))
                        .collect(),
                );
                legend.position = LegendPosition::OutsideAboveCenter;
                p.legend = Some(legend);
            }
            f.panels.push(p);
        }
    }
    f.labels
        .push(Label::new(r"$\mathrm{Measured\ speed}$", 47., 8.));
    f.labels.push(Label::new(
        format!(
            r"$\mathrm{{Fixed}}\ {:.2}\;\mathrm{{km\,s^{{-1}}}}$",
            variants[1]["fixed_ground_speed_mps"].as_f64().unwrap() / 1000.
        ),
        138.,
        8.,
    ));
    f.save_for_article(
        dest.join("geminid_fixed_speed.pdf"),
        "figures/geminid_fixed_speed.pdf",
    )?;
    Ok(())
}
fn daily(input: &Value, dest: &Path, geometry: Option<&Geometry>) -> Result<()> {
    if let Some(g) = geometry {
        return elevation::render_latitude(input, &g.elevation, dest);
    }
    let mut f = ArticleLayout::new(179.324, 11.)?.figure(1., 94.)?;
    let labels = [r"$\mathrm{Original}$", r"$\mathrm{Recalibrated}$"];
    let series: Vec<_> = ["original_gcrs", "calibrated_gcrs"]
        .iter()
        .filter_map(|case| {
            input["series"]
                .as_array()
                .unwrap()
                .iter()
                .find(|s| s["case"].as_str() == Some(case))
        })
        .collect();
    anyhow::ensure!(
        series.len() == 2,
        "original and recalibrated GCRS series required"
    );
    for axis in 0..2 {
        let mut bounds = Vec::<f64>::new();
        for s in &series {
            for b in s["axes"][axis]["hourly"].as_array().unwrap() {
                bounds.extend([b[2].as_f64().unwrap(), b[3].as_f64().unwrap()]);
            }
        }
        let lo = bounds.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = bounds.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let pad = (hi - lo) * 0.1;
        let mut axes = Axes::new(
            [0., 24.],
            [lo - pad, hi + pad],
            r"$\mathrm{Local\ mean\ solar\ time}\;[\mathrm h]$",
            if axis == 0 {
                r"$\Delta(\lambda-\lambda_\odot)\;[{}^\circ]$"
            } else {
                r"$\Delta\beta\;[{}^\circ]$"
            },
        );
        axes.xticks = vec![0., 6., 12., 18., 24.];
        if geometry.is_some() {
            axes.secondary_y = Some(SecondaryAxis::new(
                r"$\mathrm{Radiant\ elevation}\;[{}^\circ]$",
                vec![0., 30., 60., 90.],
                |e| lo - pad + e / 90. * (hi - lo + 2. * pad),
            )?);
        }
        let mut p = Panel::new(Rect::new(18. + axis as f64 * 95., 29., 49., 43.), axes);
        if let Some(g) = geometry {
            let mut line = Line::new(
                hourly(&g.hour, &g.elevation)
                    .iter()
                    .map(|b| [b[0], lo - pad + b[1] / 90. * (hi - lo + 2. * pad)])
                    .collect(),
                "#666666",
            );
            line.dash = Some("3 2".into());
            p.push(Layer::Line(line));
        }
        for (i, s) in series.iter().enumerate() {
            let bins = s["axes"][axis]["hourly"].as_array().unwrap();
            let points: Vec<_> = bins
                .iter()
                .map(|b| [b[0].as_f64().unwrap(), b[1].as_f64().unwrap()])
                .collect();
            let errors: Vec<_> = bins
                .iter()
                .map(|b| [b[2].as_f64().unwrap(), b[3].as_f64().unwrap()])
                .collect();
            let style = LineStyle::for_series(i);
            p.errorbars(&points, None, Some(&errors), &style.color, 0.7, 1.5, 0.7)?;
            let mut line = Vec::new();
            for point in &points {
                if line
                    .last()
                    .is_some_and(|v: &[f64; 2]| point[0] - v[0] > 1.5)
                {
                    line.push([f64::NAN; 2]);
                }
                line.push(*point);
            }
            p.push(Layer::Line(style.line(line)));
            p.markers(
                &mut f,
                &points,
                &MarkerStyle {
                    shape: MarkerShape::Circle,
                    size_pt: 2.,
                    color: rgb(&style),
                },
            )?;
        }
        if axis == 0 {
            let mut entries: Vec<_> = (0..2)
                .map(|i| LegendEntry::line(labels[i], LineStyle::for_series(i).color))
                .collect();
            if geometry.is_some() {
                entries.push(LegendEntry::line(
                    r"$\mathrm{Elevation\ (right)}$",
                    "#666666",
                ));
            }
            let mut legend = Legend::new(entries);
            legend.position = LegendPosition::OutsideAboveCenter;
            p.legend = Some(legend);
        }
        f.panels.push(p);
    }
    f.labels.push(Label::new(
        format!(
            r"$N={}\;\mathrm{{paired\ Geminids}}$",
            input["events"].as_u64().unwrap()
        ),
        136.,
        13.,
    ));
    f.save_for_article(
        dest.join("geminid_daily_radiants.pdf"),
        "figures/geminid_daily_radiants.pdf",
    )?;
    Ok(())
}
fn audit(input: &Path, dest: &Path) -> Result<()> {
    let h = hdf5::File::open(input)?;
    let read = |k: &str| -> Result<Vec<f64>> { Ok(h.dataset(k)?.read_raw::<f64>()?) };
    let member = read("reference_geminid")?;
    let take = |v: Vec<f64>| -> Vec<f64> {
        v.into_iter()
            .zip(&member)
            .filter_map(|(v, m)| (*m > 0.).then_some(v))
            .collect()
    };
    let t = take(read("t_detection_unix")?);
    let day: Vec<_> = t.iter().map(|v| (v - 1669852800.) / 86400. + 1.).collect();
    let first = day.iter().copied().fold(f64::INFINITY, f64::min).floor();
    let last = day.iter().copied().fold(f64::NEG_INFINITY, f64::max).ceil();
    let mut f = ArticleLayout::new(179.324, 11.)?.figure(1., 94.)?;
    let mut a = Axes::new(
        [first, last],
        [27., 46.],
        r"$\mathrm{UTC\ day\ in\ December\ 2022}$",
        r"$\mathrm{Speed}\;[\mathrm{km\,s^{-1}}]$",
    );
    a.xticks = (first as i32..=last as i32)
        .step_by(if last - first > 7. { 2 } else { 1 })
        .map(|v| v as f64)
        .collect();
    a.yticks = vec![30., 35., 40., 45.];
    let mut p = Panel::new(Rect::new(24., 29., 143., 43.), a);
    let labels = [r"$v_{\rm ground}(t_0)$", r"$V_{g,\rm orbit}$"];
    for (i, k) in ["vels_km_s", "Vg_orbit_epoch_km_s"].iter().enumerate() {
        let style = LineStyle::for_series(i);
        let points = day
            .iter()
            .copied()
            .zip(take(read(k)?))
            .map(|(x, y)| [x, y])
            .collect::<Vec<_>>();
        p.markers(
            &mut f,
            &points,
            &MarkerStyle {
                shape: if i == 0 {
                    MarkerShape::Circle
                } else {
                    MarkerShape::Square
                },
                size_pt: 1.5,
                color: rgb(&style),
            },
        )?;
    }
    let mut legend = Legend::new(
        (0..2)
            .map(|i| {
                LegendEntry::marker(
                    labels[i],
                    if i == 0 {
                        MarkerShape::Circle
                    } else {
                        MarkerShape::Square
                    },
                    LineStyle::for_series(i).color,
                )
            })
            .collect(),
    );
    legend.position = LegendPosition::OutsideAboveCenter;
    p.legend = Some(legend);
    f.panels.push(p);
    f.save_for_article(
        dest.join("geminid_speed_and_epoch.pdf"),
        "figures/geminid_speed_and_epoch.pdf",
    )?;
    Ok(())
}
fn elevation_bins(elevation: &[f64], values: &[f64]) -> Vec<[f64;5]> {
    let mut rng=StdRng::seed_from_u64(20261119);
    (0..9).filter_map(|b|{
        let ids:Vec<_>=(0..elevation.len()).filter(|i|elevation[*i]>=b as f64*10. && elevation[*i]<(b+1) as f64*10.).collect();
        if ids.len()<5{return None;}
        let y:Vec<_>=ids.iter().map(|i|values[*i]).collect();
        let draws:Vec<_>=(0..1000).map(|_|quantile(&(0..y.len()).map(|_|y[rng.gen_range(0..y.len())]).collect::<Vec<_>>(),0.5)).collect();
        Some([quantile(&ids.iter().map(|i|elevation[*i]).collect::<Vec<_>>(),0.5),quantile(&y,0.5),quantile(&draws,0.025),quantile(&draws,0.975),ids.len() as f64])
    }).collect()
}
fn speeds(g: &Geometry, dest: &Path, compact: bool) -> Result<()> {
    let mut f = ArticleLayout::new(179.324, 11.)?.figure(if compact {0.65} else {1.}, 104.)?;
    let top_y = 29.;
    let selected = [&g.speed[1], &g.speed[2]];
    let bins: Vec<_> = selected.iter().map(|v| elevation_bins(&g.elevation, v)).collect();
    let lo = bins
        .iter()
        .flatten()
        .map(|b| b[2])
        .fold(f64::INFINITY, f64::min);
    let hi = bins
        .iter()
        .flatten()
        .map(|b| b[3])
        .fold(f64::NEG_INFINITY, f64::max);
    let pad = (hi - lo) * 0.12;
    let ylim = [lo - pad, hi + pad];
    let mut axes = Axes::new(
        [0., 60.],
        ylim,
        r"$\mathrm{Radiant\ elevation\ angle}\;[{}^\circ]$",
        r"$v_{\rm ground}(t_0)\;[\mathrm{km\,s^{-1}}]$",
    );
    axes.xticks = vec![0., 20., 40., 60.];
    let mut p = Panel::new(Rect::new(21., top_y, if compact {85.} else {59.}, 48.), axes);
    for (i, bins) in bins.iter().enumerate() {
        let points: Vec<_> = bins.iter().map(|b| [b[0], b[1]]).collect();
        let limits: Vec<_> = bins.iter().map(|b| [b[2], b[3]]).collect();
        let style = LineStyle::for_series(i);
        p.errorbars(&points, None, Some(&limits), &style.color, 0.7, 1.5, 0.7)?;
        p.push(Layer::Line(style.line(points)));
    }
    {
        let entries: Vec<_> = [r"$\mathrm{Original}$", r"$\mathrm{Recalibrated}$"]
            .iter()
            .enumerate()
            .map(|(i, l)| LegendEntry::line(*l, LineStyle::for_series(i).color))
            .collect();
        let mut legend = Legend::new(entries);
        legend.position = LegendPosition::OutsideAboveCenter;
        p.legend = Some(legend);
    }
    f.panels.push(p);
    if compact {
        f.save_for_article(dest.join("geminid_ground_speed_vs_radiant_elevation.pdf"), "figures/geminid_ground_speed_vs_radiant_elevation.pdf")?;
        return Ok(());
    }
    let top = (quantile(&g.sensitivity, 0.995) * 1.1).max(0.2);
    let mut axes = Axes::new(
        [0., 60.],
        [0., top],
        r"$\mathrm{Radiant\ elevation\ angle}\;[{}^\circ]$",
        r"$\mathrm{Radiant\ sensitivity}\;[{}^\circ/(\mathrm{km\,s^{-1}})]$",
    );
    axes.xticks = vec![0., 20., 40., 60.];
    let mut p = Panel::new(Rect::new(111., top_y, 55., 48.), axes);
    let points = elevation_bins(&g.elevation, &g.sensitivity)
        .iter()
        .map(|b| [b[0], b[1]])
        .collect();
    p.push(Layer::Line(LineStyle::for_series(0).line(points)));
    f.panels.push(p);
    let name = if compact {
        "geminid_ground_speed_and_sensitivity_compact.pdf"
    } else {
        "geminid_ground_speed_and_sensitivity.pdf"
    };
    f.save_for_article(dest.join(name), &format!("figures/{name}"))?;
    Ok(())
}
fn wmpl(input: &Path, dest: &Path) -> Result<()> {
    let d: Value = serde_json::from_str(&std::fs::read_to_string(input)?)?;
    let rows = d["rows"].as_array().unwrap();
    let n = rows.len();
    let out = hdf5::File::create(dest.join("wmpl_orbit_comparison.h5"))?;
    for key in [
        "epoch_utc_unix",
        "wmpl_minus_rust_Vg_mps",
        "radiant_separation_arcmin",
        "wmpl_minus_rust_solar_longitude_deg",
    ] {
        let v: Vec<_> = rows.iter().map(|r| r[key].as_f64().unwrap()).collect();
        out.new_dataset_builder().with_data(&v).create(key)?;
    }
    for key in ["rust_radiant", "wmpl_radiant"] {
        let v: Vec<_> = rows.iter().flat_map(|r| numbers(&r[key])).collect();
        out.new_dataset::<f64>()
            .shape([n, 6])
            .create(key)?
            .write_raw(&v)?;
    }
    for key in ["event", "case"] {
        let v: Vec<hdf5::types::VarLenUnicode> = rows
            .iter()
            .map(|r| r[key].as_str().unwrap().parse())
            .collect::<std::result::Result<_, _>>()?;
        out.new_dataset_builder().with_data(&v).create(key)?;
    }
    for key in ["comparison", "wmpl_commit"] {
        let v: hdf5::types::VarLenUnicode = d[key].as_str().unwrap().parse()?;
        out.new_attr::<hdf5::types::VarLenUnicode>()
            .create(key)?
            .write_scalar(&v)?;
    }
    let rows: Vec<_> = rows
        .iter()
        .filter(|r| r["case"].as_str() == Some("calibrated_gcrs"))
        .collect();
    let mut f = ArticleLayout::new(179.324, 11.)?.figure(1., 78.)?;
    let first = rows
        .iter()
        .map(|r| (r["epoch_utc_unix"].as_f64().unwrap() - 1669852800.) / 86400. + 1.)
        .fold(f64::INFINITY, f64::min)
        .floor();
    let last = rows
        .iter()
        .map(|r| (r["epoch_utc_unix"].as_f64().unwrap() - 1669852800.) / 86400. + 1.)
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil();
    for (i, (key, label, factor)) in [
        (
            "wmpl_minus_rust_Vg_mps",
            r"$\Delta V_g\;[\mathrm{m\,s^{-1}}]$",
            1.,
        ),
        (
            "radiant_separation_arcmin",
            r"$\mathrm{Radiant\ separation}\;[\mathrm{arcsec}]$",
            60.,
        ),
    ]
    .iter()
    .enumerate()
    {
        let v: Vec<_> = rows
            .iter()
            .map(|r| r[*key].as_f64().unwrap() * factor)
            .collect();
        let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let pad = (hi - lo) * 0.1;
        let mut axes = Axes::new(
            [first, last],
            [lo - pad, hi + pad],
            r"$\mathrm{UTC\ day\ in\ December\ 2022}$",
            *label,
        );
        axes.xticks = (first as i32..=last as i32)
            .step_by(if last - first > 7. { 2 } else { 1 })
            .map(|v| v as f64)
            .collect();
        let mut p = Panel::new(Rect::new(20. + i as f64 * 86., 8., 61., 45.), axes);
        let points: Vec<_> = rows
            .iter()
            .zip(v)
            .map(|(r, y)| {
                [
                    (r["epoch_utc_unix"].as_f64().unwrap() - 1669852800.) / 86400. + 1.,
                    y,
                ]
            })
            .collect();
        p.markers(
            &mut f,
            &points,
            &MarkerStyle {
                shape: MarkerShape::Circle,
                size_pt: 1.4,
                color: rgb(&LineStyle::for_series(i)),
            },
        )?;
        f.panels.push(p);
    }
    f.save_for_article(
        dest.join("wmpl_orbit_agreement.pdf"),
        "figures/wmpl_orbit_agreement.pdf",
    )?;
    Ok(())
}
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    let output = Path::new(&a[3]);
    std::fs::create_dir_all(output)?;
    let mut summary: Value = serde_json::from_str(&std::fs::read_to_string(&a[2])?)?;
    if a[1]=="--diurnal-beta" {return diurnal_beta::render(&summary,output);}
    if a[1] == "--elevation" {
        return elevation::render(&summary, output);
    }
    if a[1] == "--speed-elevation" {
        let h=hdf5::File::open(&a[4])?;
        let read=|name:&str| -> Result<Vec<f64>> {Ok(h.dataset(name)?.read_raw::<f64>()?)};
        let g=Geometry {
            hour:read("local_mean_solar_hour")?,
            elevation:read("apparent_radiant_elevation_deg")?,
            speed:["original_enu_ground_speed_km_s","original_gcrs_ground_speed_km_s","calibrated_gcrs_ground_speed_km_s"].iter().map(|n|read(n)).collect::<Result<_>>()?,
            sensitivity:read("radiant_sensitivity_deg_per_km_s")?,
        };
        anyhow::ensure!(g.speed.iter().all(|v|v.len()==g.elevation.len()),"speed/elevation shape mismatch");
        return speeds(&g,output,true);
    }
    if a[1] == "--latitude-elevation" {
        let h = hdf5::File::open(&a[4])?;
        let source = hdf5::File::open(Path::new(&a[2]).with_file_name("radiant_history.h5"))?;
        let ids = |f: &hdf5::File| -> Result<Vec<String>> {
            Ok(f.dataset("event_name")?.read_raw::<hdf5::types::VarLenUnicode>()?.iter().map(ToString::to_string).collect())
        };
        anyhow::ensure!(ids(&h)? == ids(&source)?, "radiant/elevation event IDs differ");
        return elevation::render_latitude(&summary, &h.dataset("apparent_radiant_elevation_deg")?.read_raw::<f64>()?, output);
    }
    if a[1] == "--hex" {
        return hex::render(&summary, Path::new(&a[2]).parent().unwrap(), output);
    }
    if a[1] == "--selection" {
        return selection::render(&summary, Path::new(&a[2]).parent().unwrap(), Path::new(&a[4]), output);
    }
    if a[1] == "--speed-hypothesis" {
        return speed_hypothesis(&summary, output);
    }
    if a[1] == "--refraction" {
        return refraction::render(
            &summary,
            &Path::new(&a[2]).with_file_name("refraction.h5"),
            Path::new(&a[4]),
            output,
        );
    }
    if a[1] == "--pointing-elevation" {
        return pointing_elevation::render(&summary, output, Path::new(a.get(4).ok_or_else(|| anyhow::anyhow!("provide GMN reference HDF5 as the fourth argument"))?));
    }
    if a[1] == "--pointing" {
        return pointing::render(
            &summary,
            &Path::new(&a[2]).with_file_name("verification.h5"),
            output,
        );
    }
    raw_hourly_summary(&mut summary);
    std::fs::write(
        output.join("raw_plot_spec.json"),
        serde_json::to_vec(&summary)?,
    )?;
    let g = if let Some(path) = a.get(4) {
        Some(geometry(Path::new(path), Path::new(&a[2]), output)?)
    } else {
        None
    };
    daily(&summary, output, g.as_ref())?;
    audit(Path::new(&a[1]), output)?;
    if let Some(g) = g {
        speeds(&g, output, false)?;
        speeds(&g, output, true)?;
    }
    if let Some(path) = a.get(5) {
        wmpl(Path::new(path), output)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn asymptote_matches_zenith_attraction_formula() {
        let radius = 6.47e6;
        let speed = 36000.;
        let zenith = 60_f64.to_radians();
        let r = Vector3::new(0., 0., radius);
        let v = Vector3::new(-speed * zenith.sin(), 0., -speed * zenith.cos());
        let u = asymptote(r, v);
        let measured = u.x.atan2(u.z);
        let vg = (speed * speed - 2. * 3.986004418e14 / radius).sqrt();
        let expected = zenith + 2. * (((speed - vg) / (speed + vg)) * (zenith / 2.).tan()).atan();
        assert!((measured - expected).abs() < 1e-12);
    }
}
