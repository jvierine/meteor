//! Moving-window membership audit, with matched plotted/selection epochs.
use anyhow::{Result, ensure};
use rustplotlib::*;
use serde_json::{Value, json};
use std::{collections::HashSet, path::Path};
fn names(h: &hdf5::File) -> Result<Vec<String>> {
    Ok(h.dataset("event_name")?
        .read_raw::<hdf5::types::VarLenUnicode>()?
        .iter()
        .map(ToString::to_string)
        .collect())
}
fn raw(h: &hdf5::File, key: &str) -> Result<Vec<f64>> {
    Ok(h.dataset(key)?.read_raw::<f64>()?)
}
fn reference(table: &[f64], solar: f64) -> [f64; 2] {
    let n = table.len() / 5;
    let j = (0..n)
        .take_while(|i| table[5 * i] <= solar)
        .last()
        .unwrap_or(0)
        .min(n - 2);
    let w = ((solar - table[5 * j]) / (table[5 * (j + 1)] - table[5 * j])).clamp(0., 1.);
    std::array::from_fn(|axis| {
        table[5 * j + 1 + axis] + w * (table[5 * (j + 1) + 1 + axis] - table[5 * j + 1 + axis])
    })
}
fn lon(v: f64) -> f64 {
    v - 360. * ((v + 150.) / 360.).round()
}
pub fn render(spec: &Value, core_dir: &Path, broad_path: &Path, dest: &Path) -> Result<()> {
    ensure!(
        spec["selection_state"] == "original_gcrs/radiant",
        "selection must use the same original-phase refit as plotted"
    );
    let core = hdf5::File::open(core_dir.join("radiant_history.h5"))?;
    let broad = hdf5::File::open(broad_path)?;
    let selected: HashSet<_> = names(&core)?.into_iter().collect();
    let run = core_dir.parent().unwrap();
    let oldroot = run.parent().unwrap();
    let old = hdf5::File::open(oldroot.join("dec05_16_moving/radiant_history.h5"))?;
    let old_names: HashSet<_> = names(&old)?.into_iter().collect();
    let oldfull = hdf5::File::open(oldroot.join("dec05_16_full/radiant_history.h5"))?;
    let old_full_names: HashSet<_> = names(&oldfull)?.into_iter().collect();
    let new_count = selected.difference(&old_names).count();
    let recovered = selected.difference(&old_full_names).count();
    let table = raw(
        &hdf5::File::open(run.join("gmn_reference.h5"))?,
        "solar_longitude_sce_longitude_beta_vg_dispersion",
    )?;
    let allnames = names(&broad)?;
    let epochs = raw(&broad, "epoch_utc_unix")?;
    let original = raw(&broad, "original_gcrs/radiant")?;
    let recalibrated = raw(&broad, "calibrated_gcrs/radiant")?;
    let day: Vec<_> = epochs
        .iter()
        .map(|t| (t - 1669852800.) / 86400. + 1.)
        .collect();
    // Ground-relative incoming velocity projected on the station's geodetic
    // vertical: apparent radiant elevation, not radar-beam elevation.
    let states: Value =
        serde_json::from_slice(&std::fs::read(run.join("bundle.wmpl_input.json"))?)?;
    for case in ["original_gcrs", "calibrated_gcrs"] {
        let count = states["rows"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| {
                r["case"].as_str() == Some(case) && selected.contains(r["event"].as_str().unwrap())
            })
            .count();
        ensure!(
            count == selected.len(),
            "incomplete radiant-elevation inputs for {case}: {count}/{}",
            selected.len()
        );
    }
    let lat = 69.29836217360676_f64.to_radians();
    let longitude = 16.04139069818655_f64.to_radians();
    let up = [
        lat.cos() * longitude.cos(),
        lat.cos() * longitude.sin(),
        lat.sin(),
    ];
    let elevations: Vec<Vec<[f64; 2]>> = ["original_gcrs", "calibrated_gcrs"]
        .iter()
        .map(|case| {
            let mut bins = std::collections::BTreeMap::<i64, Vec<f64>>::new();
            for r in states["rows"].as_array().unwrap().iter().filter(|r| {
                r["case"].as_str() == Some(*case) && selected.contains(r["event"].as_str().unwrap())
            }) {
                let v: Vec<_> = r["velocity_ecef_mps"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect();
                let norm = v.iter().map(|v| v * v).sum::<f64>().sqrt();
                let elevation = (-(0..3).map(|j| v[j] * up[j]).sum::<f64>() / norm)
                    .clamp(-1., 1.)
                    .asin()
                    .to_degrees();
                let hour =
                    ((r["epoch_utc_unix"].as_f64().unwrap() - 1669852800.) / 3600.).floor() as i64;
                bins.entry(hour).or_default().push(elevation);
            }
            let mut points = Vec::new();
            for (hour, mut values) in bins {
                values.sort_by(f64::total_cmp);
                let n = values.len();
                let median = if n % 2 == 0 {
                    (values[n / 2 - 1] + values[n / 2]) / 2.
                } else {
                    values[n / 2]
                };
                points.push([1. + (hour as f64 + 0.5) / 24., median]);
            }
            points
        })
        .collect();
    let mut f = ArticleLayout::new(179.324, 11.)?.figure(1., 184.)?;
    for row in 0..2 {
        let radiant = if row == 0 { &original } else { &recalibrated };
        for axis in 0..2 {
            let mut a = Axes::new(
                [5., 17.],
                if axis == 0 {
                    [-169., -134.]
                } else {
                    [-4., 26.]
                },
                if row == 1 {
                    r"$\mathrm{UTC\ day\ in\ December\ 2022}$"
                } else {
                    ""
                },
                if axis == 0 {
                    r"$\lambda-\lambda_\odot\;[{}^\circ]$"
                } else {
                    r"$\beta\;[{}^\circ]$"
                },
            );
            a.xticks = vec![5., 8., 11., 14., 17.];
            let elevation_band = if axis == 0 {
                [-145., -135.]
            } else {
                [18., 22.]
            };
            a.secondary_y = Some(SecondaryAxis::new(
                r"$\mathrm{Radiant\ elevation}\;[{}^\circ]$",
                vec![0., 45., 90.],
                |e| elevation_band[0] + e / 90. * (elevation_band[1] - elevation_band[0]),
            )?);
            let mut p = Panel::new(
                Rect::new(18. + 95. * axis as f64, 22. + 79. * row as f64, 49., 55.),
                a,
            );
            for group in 0..3 {
                let points: Vec<_> = allnames
                    .iter()
                    .enumerate()
                    .filter(|(_, name)| {
                        let member = selected.contains(*name);
                        let new = member && !old_names.contains(*name);
                        match group {
                            0 => !member,
                            1 => member && !new,
                            _ => new,
                        }
                    })
                    .map(|(i, _)| {
                        [
                            day[i],
                            if axis == 0 {
                                lon(radiant[6 * i + 3])
                            } else {
                                radiant[6 * i + 4]
                            },
                        ]
                    })
                    .collect();
                p.markers(
                    &mut f,
                    &points,
                    &MarkerStyle {
                        shape: MarkerShape::Circle,
                        size_pt: if group == 0 { 1.4 } else { 2. },
                        color: match group {
                            0 => [0.75; 3],
                            1 => [0., 0.447, 0.698],
                            _ => [0.835, 0.369, 0.],
                        },
                    },
                )?;
            }
            for boundary in [-1., 0., 1.] {
                let points: Vec<_> = original
                    .chunks_exact(6)
                    .enumerate()
                    .map(|(i, r)| {
                        let center = reference(&table, r[5]);
                        let half = if axis == 0 {
                            (5_f64.to_radians().sin() / center[1].to_radians().cos())
                                .asin()
                                .to_degrees()
                        } else {
                            5.
                        };
                        [
                            day[i],
                            if axis == 0 {
                                lon(center[0]) + boundary * half
                            } else {
                                center[1] + boundary * half
                            },
                        ]
                    })
                    .collect();
                let mut l = Line::new(points, if boundary == 0. { "#111111" } else { "#666666" });
                l.width_pt = if boundary == 0. { 1.1 } else { 0.7 };
                p.push(Layer::Line(l));
            }
            let points = elevations[row]
                .iter()
                .map(|p| {
                    [
                        p[0],
                        elevation_band[0] + p[1] / 90. * (elevation_band[1] - elevation_band[0]),
                    ]
                })
                .collect();
            let mut elevation = Line::new(points, "#228833");
            elevation.width_pt = 1.0;
            p.push(Layer::Line(elevation));
            if row == 0 && axis == 1 {
                let mut legend = Legend::new(vec![LegendEntry::line(
                    r"$\mathrm{Elevation\ (right)}$",
                    "#228833",
                )]);
                legend.position = LegendPosition::OutsideAboveCenter;
                legend.padding_mm = 0.6;
                p.legend = Some(legend);
            }
            if axis == 0 {
                f.labels.push(Label::new(
                    if row == 0 {
                        r"$\mathrm{Original}$"
                    } else {
                        r"$\mathrm{Recalibrated}$"
                    },
                    42.5,
                    if row == 0 { 5. } else { 91. },
                ));
            }
            f.panels.push(p);
        }
    }
    f.labels.push(Label::new(
        format!(r"$N={}\;\mathrm{{paired\ Geminids}}$", selected.len()),
        130.,
        5.,
    ));
    f.save_for_article(
        dest.join("moving_selection_corrected.pdf"),
        "figures/moving_selection_corrected.pdf",
    )?;
    let mut rejected = vec![0_usize; 3]; // early outside cone, speed-only, inside projected longitude but outside cone
    let mut f = ArticleLayout::new(179.324, 11.)?.figure(1., 105.)?;
    for period in 0..2 {
        let mut a = Axes::new(
            [-10., 10.],
            [-10., 10.],
            r"$\mathrm{Longitude\ direction}\;[{}^\circ]$",
            r"$\mathrm{Latitude\ direction}\;[{}^\circ]$",
        );
        a.xticks = vec![-10., -5., 0., 5., 10.];
        a.yticks = vec![-10., -5., 0., 5., 10.];
        let mut p = Panel::new(Rect::new(21. + 88. * period as f64, 22., 59., 59.), a);
        let mut groups = [Vec::new(), Vec::new(), Vec::new()];
        for (i, r) in original.chunks_exact(6).enumerate() {
            if (day[i] < 12.) != (period == 0) {
                continue;
            }
            let c = reference(&table, r[5]);
            let lat = r[4].to_radians();
            let base = c[1].to_radians();
            let dl = (r[3] - c[0]).to_radians();
            let east = lat.cos() * dl.sin();
            let north = base.cos() * lat.sin() - base.sin() * lat.cos() * dl.cos();
            let angle = (base.sin() * lat.sin() + base.cos() * lat.cos() * dl.cos())
                .clamp(-1., 1.)
                .acos();
            let factor = if angle < 1e-12 {
                1.
            } else {
                angle / angle.sin()
            };
            let point = [(east * factor).to_degrees(), (north * factor).to_degrees()];
            let cone = angle.to_degrees() <= 5. + 1e-9;
            let speed = r[2] >= 30000. && r[2] <= 40000.;
            let group = if !cone {
                0
            } else if !speed {
                1
            } else {
                2
            };
            groups[group].push(point);
            if period == 0 {
                if !cone {
                    rejected[0] += 1;
                    if (r[3] - c[0])
                        .to_radians()
                        .sin()
                        .atan2((r[3] - c[0]).to_radians().cos())
                        .to_degrees()
                        .abs()
                        < 5.
                    {
                        rejected[2] += 1;
                    }
                } else if !speed {
                    rejected[1] += 1;
                }
            }
        }
        for k in 0..3 {
            p.markers(
                &mut f,
                &groups[k],
                &MarkerStyle {
                    shape: MarkerShape::Circle,
                    size_pt: if k == 0 { 1.7 } else { 2.5 },
                    color: match k {
                        0 => [0.7; 3],
                        1 => [0.835, 0.369, 0.],
                        _ => [0., 0.447, 0.698],
                    },
                },
            )?;
        }
        let circle = (0..=200)
            .map(|j| {
                let a = j as f64 / 200. * std::f64::consts::TAU;
                [5. * a.cos(), 5. * a.sin()]
            })
            .collect();
        let mut l = Line::new(circle, "#222222");
        l.width_pt = 0.9;
        p.push(Layer::Line(l));
        f.labels.push(Label::new(
            if period == 0 {
                r"$\mathrm{December\ 5\! -\!11}$"
            } else {
                r"$\mathrm{December\ 12\! -\!16}$"
            },
            50. + 88. * period as f64,
            10.,
        ));
        f.panels.push(p);
    }
    f.save_for_article(
        dest.join("moving_selection_cone.pdf"),
        "figures/moving_selection_cone.pdf",
    )?;
    let mut counts = Vec::new();
    let core_epoch = raw(&core, "epoch_utc_unix")?;
    let core_names = names(&core)?;
    for d in 5..=16 {
        let mut total = 0;
        let mut new = 0;
        let mut recovered = 0;
        for (name, t) in core_names.iter().zip(&core_epoch) {
            let day = ((t - 1669852800.) / 86400. + 1.).floor() as i32;
            if day == d {
                total += 1;
                new += (!old_names.contains(name)) as usize;
                recovered += (!old_full_names.contains(name)) as usize;
            }
        }
        counts.push(json!({"day":d,"selected":total,"newly_selected":new,"not_previously_fitted":recovered}));
    }
    let audit = json!({"selected":selected.len(),"newly_selected":new_count,"not_previously_fitted":recovered,"by_day":counts,"dec05_11_rejections_outside_cone_speed_only_inside_longitude_but_outside_cone":rejected});
    println!("{}", serde_json::to_string_pretty(&audit)?);
    // Audit is metadata accompanying native HDF5, never a substitute data table.
    std::fs::write(
        dest.join("selection_audit.json"),
        serde_json::to_vec_pretty(&audit)?,
    )?;
    Ok(())
}
