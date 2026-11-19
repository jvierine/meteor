//! Fixed-sample steering diagnostics, retaining absolute celestial coordinates.
use anyhow::Result;
use rand::{rngs::StdRng, Rng, SeedableRng};
use rustplotlib::*;
use serde_json::Value;
use std::path::Path;
pub fn render(spec: &Value, dest: &Path, reference: &Path) -> Result<()> {
    let table = hdf5::File::open(reference)?
        .dataset("solar_longitude_sce_longitude_beta_vg_dispersion")?
        .read_raw::<f64>()?;
    let beta_gmn = table
        .chunks_exact(5)
        .find(|r| (r[0] - 262.).abs() < 1e-6)
        .ok_or_else(|| anyhow::anyhow!("GMN reference has no solar-longitude 262-degree row"))?[2];
    let cases: Vec<_> = ["zero", "beta_minimum"]
        .iter()
        .map(|name| {
            spec["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["case"] == *name)
                .unwrap()
        })
        .collect();
    let x = super::numbers(&spec["predictor"]);
    let offset = super::numbers(&cases[1]["offset_deg"]);
    let fixed = spec["kind"] == "fixed_receiver_correction";
    if !fixed {
        let scan = hdf5::File::open(dest.parent().unwrap().join("scan.h5"))?;
        let draws = scan
            .dataset("bootstrap_best_offset_east_north_deg")?
            .read_raw::<f64>()?;
        for axis in 0..2 {
            let v: Vec<_> = draws.chunks_exact(2).map(|p| p[axis]).collect();
            println!(
                "Conditional grid-bootstrap axis {axis}: median {}, 95% [{}, {}] deg",
                super::quantile(&v, 0.5),
                super::quantile(&v, 0.025),
                super::quantile(&v, 0.975)
            );
        }
        println!(
            "Bootstrap boundary draws: {}/{}",
            draws
                .chunks_exact(2)
                .filter(|p| p[0].hypot(p[1]) >= 0.975)
                .count(),
            draws.len() / 2
        );
    }
    for latitude_only in if fixed { vec![true] } else { vec![false, true] } {
        let mut rng = StdRng::seed_from_u64(20261119);
        let mut f = ArticleLayout::new(179.324, 11.)?
            .figure(if latitude_only { 0.65 } else { 1. }, 110.)?;
        if latitude_only {
            f.labels.push(Label::new(
                format!(
                    r"${}N={}\quad E={:+.2}^\circ,\ N={:+.2}^\circ$",
                    spec["year"]
                        .as_u64()
                        .map(|y| format!("{y}\\quad "))
                        .unwrap_or_else(|| spec["dataset_label"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .map(|s| format!(r"\mathrm{{{}}}\quad ", s.replace(' ', r"\ ")))
                            .unwrap_or_default()),
                    spec["events"].as_u64().unwrap(),
                    offset[0],
                    offset[1]
                ),
                58.,
                6.,
            ));
        } else {
            f.labels.push(Label::new(format!(r"$N={}\quad E={:+.2}^\circ,\ N={:+.2}^\circ\quad\max(\sigma_\lambda,\sigma_\beta)<0.5^\circ$", spec["events"].as_u64().unwrap(),offset[0],offset[1]),89.,6.));
        }
        for axis in if latitude_only { vec![1] } else { vec![0, 1] } {
            let raw: Vec<_> = cases
                .iter()
                .map(|c| super::numbers(&c["axes"][axis]["raw"]))
                .collect();
            let low = raw.iter().flatten().copied().fold(f64::INFINITY, f64::min);
            let high = raw
                .iter()
                .flatten()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let pad = (high - low) * 0.08;
            let ylim = if axis == 1 {
                spec["latitude_ylim_deg"]
                    .as_array()
                    .map(|v| [v[0].as_f64().unwrap(), v[1].as_f64().unwrap()])
                    .unwrap_or([low - pad, high + pad])
            } else {
                [low - pad, high + pad]
            };
            let mut a = Axes::new(
                [0., 60.],
                ylim,
                r"$\mathrm{Radiant\ elevation\ angle}\;[{}^\circ]$",
                if axis == 0 {
                    r"$\lambda-\lambda_\odot\;[{}^\circ]$"
                } else {
                    r"$\beta\;[{}^\circ]$"
                },
            );
            a.xticks = vec![0., 20., 40., 60.];
            let mut p = Panel::new(
                if latitude_only {
                    Rect::new(20., 36., 86., 48.)
                } else {
                    Rect::new(21. + 86. * axis as f64, 36., 59., 48.)
                },
                a,
            );
            if axis == 1 {
                let mut reference = Line::new(vec![[0., beta_gmn], [60., beta_gmn]], "#222222");
                reference.dash = Some("4 3".into());
                reference.width_pt = 1.;
                p.push(Layer::Line(reference));
            }
            for c in 0..2 {
                let style = LineStyle::for_series(c);
                let rgb = [1, 3, 5]
                    .map(|i| u8::from_str_radix(&style.color[i..i + 2], 16).unwrap() as f64 / 255.);
                let dots: Vec<_> = x.iter().zip(&raw[c]).map(|(x, y)| [*x, *y]).collect();
                p.markers(
                    &mut f,
                    &dots,
                    &MarkerStyle {
                        shape: MarkerShape::Circle,
                        size_pt: 1.2,
                        color: rgb.map(|v| 0.2 + 0.8 * v),
                    },
                )?;
            }
            for c in 0..2 {
                let style = LineStyle::for_series(c);
                let rgb = [1, 3, 5]
                    .map(|i| u8::from_str_radix(&style.color[i..i + 2], 16).unwrap() as f64 / 255.);
                let points: Vec<_> = cases[c]["axes"][axis]["bins"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|b| [b[0].as_f64().unwrap(), b[1].as_f64().unwrap()])
                    .collect();
                let bounds: Vec<_> = points
                    .iter()
                    .map(|p| {
                        let lo = (p[0] / 10.).floor() * 10.;
                        let y: Vec<_> = x
                            .iter()
                            .zip(&raw[c])
                            .filter(|(e, _)| **e >= lo && **e < lo + 10.)
                            .map(|(_, y)| *y)
                            .collect();
                        let medians: Vec<_> = (0..1000)
                            .map(|_| {
                                super::quantile(
                                    &(0..y.len())
                                        .map(|_| y[rng.gen_range(0..y.len())])
                                        .collect::<Vec<_>>(),
                                    0.5,
                                )
                            })
                            .collect();
                        [
                            super::quantile(&medians, 0.025),
                            super::quantile(&medians, 0.975),
                        ]
                    })
                    .collect();
                if x.len() > 2000 {
                    let mut halo = Line::new(points.clone(), "#ffffff");
                    halo.width_pt = 3.;
                    p.push(Layer::Line(halo));
                    p.markers(
                        &mut f,
                        &points,
                        &MarkerStyle {
                            shape: if c == 0 {
                                MarkerShape::Circle
                            } else {
                                MarkerShape::Triangle
                            },
                            size_pt: 6.,
                            color: [1.; 3],
                        },
                    )?;
                }
                p.errorbars(&points, None, Some(&bounds), &style.color, 0.8, 2., 1.)?;
                let mut line = style.line(points.clone());
                line.width_pt = 1.3;
                p.push(Layer::Line(line));
                p.markers(
                    &mut f,
                    &points,
                    &MarkerStyle {
                        shape: if c == 0 {
                            MarkerShape::Circle
                        } else {
                            MarkerShape::Triangle
                        },
                        size_pt: 4.,
                        color: rgb,
                    },
                )?;
            }
            if axis == 0 || latitude_only {
                let mut legend = Legend::new(vec![
                    LegendEntry::line(
                        spec["baseline_label"]
                            .as_str()
                            .unwrap_or("Monthly calibration"),
                        LineStyle::for_series(0).color,
                    ),
                    LegendEntry::line("Adopted calibration", LineStyle::for_series(1).color),
                    LegendEntry::line(
                        format!(r"$\mathrm{{GMN}}:\ \beta={beta_gmn:.2}^\circ$"),
                        "#222222",
                    ),
                ]);
                legend.position = LegendPosition::OutsideAboveCenter;
                p.legend = Some(legend);
            }
            f.panels.push(p);
        }
        let name = if latitude_only && spec["dataset_label"] == "All years" {
            "geminid_pooled_receiver_correction.pdf"
        } else if latitude_only {
            "pointing_elevation_latitude.pdf"
        } else {
            "pointing_elevation_radiants.pdf"
        };
        f.save_for_article(dest.join(name), &format!("figures/{name}"))?;
    }
    if fixed {
        return Ok(());
    }
    let step = spec["step_deg"].as_f64().unwrap();
    let n = (2. / step).round() as usize + 1;
    let grid = spec["offset_grid_deg"].as_array().unwrap();
    let scores = spec["scores"].as_array().unwrap();
    let zero = grid.iter().position(|v| v[0] == 0. && v[1] == 0.).unwrap();
    let base = scores[zero][1].as_f64().unwrap();
    let ratios: Vec<_> = scores
        .iter()
        .map(|s| s[1].as_f64().unwrap() / base)
        .collect();
    let low = ratios.iter().copied().fold(f64::INFINITY, f64::min);
    let high = ratios.iter().copied().fold(0., f64::max);
    let mut f = ArticleLayout::new(179.324, 11.)?.figure(0.6, 116.)?;
    let scale = f.scale(Scale::new(
        [low, high],
        Normalization::Linear,
        ColorMap::plasma(),
    )?);
    let mut values = vec![f64::NAN; n * n];
    for (g, r) in grid.iter().zip(ratios) {
        let ix = ((g[0].as_f64().unwrap() + 1.) / step).round() as usize;
        let iy = ((g[1].as_f64().unwrap() + 1.) / step).round() as usize;
        values[iy * n + ix] = r;
    }
    let edges: Vec<_> = (0..=n).map(|i| -1. - step / 2. + i as f64 * step).collect();
    let mut p = Panel::new(
        Rect::new(21., 12., 67., 67.),
        Axes::new(
            [-1., 1.],
            [-1., 1.],
            r"$\mathrm{East\ offset}\;[{}^\circ]$",
            r"$\mathrm{North\ offset}\;[{}^\circ]$",
        ),
    );
    p.push(Layer::Pcolormesh(Field::new(
        edges.clone(),
        edges,
        values,
        scale,
    )?));
    p.markers(
        &mut f,
        &[[0., 0.]],
        &MarkerStyle {
            shape: MarkerShape::Circle,
            size_pt: 5.,
            color: [1.; 3],
        },
    )?;
    p.markers(
        &mut f,
        &[[offset[0], offset[1]]],
        &MarkerStyle {
            shape: MarkerShape::Triangle,
            size_pt: 6.,
            color: [1.; 3],
        },
    )?;
    f.panels.push(p);
    let mut cb = Colorbar::new(
        Rect::new(21., 97., 67., 2.5),
        scale,
        r"$\mathrm{Latitude\ bin\ RMS\ /\ baseline}$",
        vec![0.25, 1., 2., 4.],
    );
    cb.horizontal = true;
    f.colorbars.push(cb);
    f.save_for_article(
        dest.join("pointing_elevation_objective.pdf"),
        "figures/pointing_elevation_objective.pdf",
    )?;
    Ok(())
}
