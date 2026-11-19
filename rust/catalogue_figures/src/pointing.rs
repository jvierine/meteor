//! Physical-size pointing sensitivity maps and fully refitted hourly radiants.
use super::{hourly, numbers, quantile};
use anyhow::Result;
use rustplotlib::*;
use serde_json::Value;
use std::path::Path;
pub fn render(spec: &Value, data: &Path, dest: &Path) -> Result<()> {
    let step = spec["step_deg"].as_f64().unwrap();
    let n = (2. / step).round() as usize + 1;
    let grid = spec["offset_grid_deg"].as_array().unwrap();
    let scores = spec["scores"].as_array().unwrap();
    let zero = grid
        .iter()
        .position(|g| g[0].as_f64() == Some(0.) && g[1].as_f64() == Some(0.))
        .unwrap();
    let beta = spec["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["case"] == "beta_minimum")
        .unwrap();
    let joint = spec["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["case"] == "joint_minimum")
        .unwrap();
    let edges: Vec<_> = (0..=n).map(|i| -1. - step / 2. + i as f64 * step).collect();
    let mut f = ArticleLayout::new(179.324, 11.)?.figure(1., 121.)?;
    let scale = f.scale(Scale::new(
        [0.5, 2.],
        Normalization::Log,
        ColorMap::diverging(),
    )?);
    for axis in 0..2 {
        let mut values = vec![f64::NAN; n * n];
        let base = scores[zero][axis].as_f64().unwrap();
        for (g, s) in grid.iter().zip(scores) {
            let ix = ((g[0].as_f64().unwrap() + 1.) / step).round() as usize;
            let iy = ((g[1].as_f64().unwrap() + 1.) / step).round() as usize;
            values[iy * n + ix] = s[axis].as_f64().unwrap() / base;
        }
        let mut a = Axes::new(
            [-1., 1.],
            [-1., 1.],
            r"$\mathrm{East\ offset}\;[{}^\circ]$",
            r"$\mathrm{North\ offset}\;[{}^\circ]$",
        );
        a.xticks = vec![-1., 0., 1.];
        a.yticks = vec![-1., 0., 1.];
        let x = 19. + axis as f64 * 85.;
        let mut p = Panel::new(Rect::new(x, 22., 61., 61.), a);
        p.push(Layer::Pcolormesh(Field::new(
            edges.clone(),
            edges.clone(),
            values,
            scale,
        )?));
        let circle: Vec<_> = (0..=200)
            .map(|i| {
                let a = i as f64 / 200. * std::f64::consts::TAU;
                [a.cos(), a.sin()]
            })
            .collect();
        let mut l = Line::new(circle, "#555555");
        l.width_pt = 0.6;
        p.push(Layer::Line(l));
        let mut cross = Line::new(
            vec![
                [-0.06, 0.],
                [0.06, 0.],
                [f64::NAN; 2],
                [0., -0.06],
                [0., 0.06],
            ],
            "#111111",
        );
        cross.width_pt = 1.;
        p.push(Layer::Line(cross));
        for (case, shape) in [(beta, MarkerShape::Circle), (joint, MarkerShape::Triangle)] {
            let point = [[
                case["offset_deg"][0].as_f64().unwrap(),
                case["offset_deg"][1].as_f64().unwrap(),
            ]];
            p.markers(
                &mut f,
                &point,
                &MarkerStyle {
                    shape,
                    size_pt: 7.,
                    color: [0.; 3],
                },
            )?;
            p.markers(
                &mut f,
                &point,
                &MarkerStyle {
                    shape,
                    size_pt: 4.8,
                    color: [1.; 3],
                },
            )?;
        }
        f.panels.push(p);
        f.labels.push(Label::new(
            if axis == 0 {
                r"$\mathrm{Longitude\ RMS}$"
            } else {
                r"$\mathrm{Latitude\ RMS}$"
            },
            x + 30.5,
            10.,
        ));
    }
    let mut cb = Colorbar::new(
        Rect::new(19., 101., 146., 2.5),
        scale,
        r"$\mathrm{Hourly\ median\ RMS\ relative\ to\ zero\ offset}$",
        vec![0.5, 1., 2.],
    );
    cb.horizontal = true;
    f.colorbars.push(cb);
    f.save_for_article(dest.join("pointing_scan.pdf"), "figures/pointing_scan.pdf")?;
    let h = hdf5::File::open(data)?;
    let epoch = h.dataset("epoch_utc_unix")?.read_raw::<f64>()?;
    let hour: Vec<_> = epoch
        .iter()
        .map(|t| (t / 3600. + 16.04139069818655 / 15.).rem_euclid(24.))
        .collect();
    let cases: Vec<_> = ["zero", "beta_minimum", "joint_minimum"]
        .iter()
        .map(|name| {
            spec["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["case"].as_str() == Some(name))
                .unwrap()
        })
        .collect();
    let labels = [
        r"$\mathrm{Zenith}$",
        r"$\beta\ \mathrm{minimum}$",
        r"$\mathrm{Joint\ minimum}$",
    ];
    let mut f = ArticleLayout::new(179.324, 11.)?.figure(1., 102.)?;
    for axis in 0..2 {
        let bins: Vec<_> = cases
            .iter()
            .map(|c| {
                let raw = numbers(&c["axes"][axis]["raw"]);
                let center = quantile(&raw, 0.5);
                hourly(&hour, &raw.iter().map(|v| v - center).collect::<Vec<_>>())
            })
            .collect();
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
        let pad = (hi - lo) * 0.1;
        let mut a = Axes::new(
            [0., 24.],
            [lo - pad, hi + pad],
            r"$\mathrm{Local\ mean\ solar\ time}\;[\mathrm h]$",
            if axis == 0 {
                r"$\Delta(\lambda-\lambda_\odot)\;[{}^\circ]$"
            } else {
                r"$\Delta\beta\;[{}^\circ]$"
            },
        );
        a.xticks = vec![0., 6., 12., 18., 24.];
        let mut p = Panel::new(Rect::new(18. + axis as f64 * 91., 35., 59., 43.), a);
        for (i, b) in bins.iter().enumerate() {
            let color = if i == 0 {
                "#333333".to_string()
            } else {
                LineStyle::for_series(i - 1).color
            };
            let points: Vec<_> = b.iter().map(|b| [b[0], b[1]]).collect();
            if i == 0 {
                let errors: Vec<_> = b.iter().map(|b| [b[2], b[3]]).collect();
                p.errorbars(&points, None, Some(&errors), &color, 0.6, 1.5, 0.7)?;
            }
            let mut line = Line::new(points, &color);
            if i == 0 {
                line.dash = Some("3 2".into());
            }
            line.width_pt = 1.2;
            p.push(Layer::Line(line));
        }
        if axis == 0 {
            let mut legend = Legend::new(
                (0..3)
                    .map(|i| {
                        LegendEntry::line(
                            labels[i],
                            if i == 0 {
                                "#333333".to_string()
                            } else {
                                LineStyle::for_series(i - 1).color
                            },
                        )
                    })
                    .collect(),
            );
            legend.position = LegendPosition::OutsideAboveCenter;
            p.legend = Some(legend);
        }
        f.panels.push(p);
    }
    f.labels.push(Label::new(
        format!(
            r"$N={}\;\mathrm{{paired\ Geminids}}$",
            spec["events"].as_u64().unwrap()
        ),
        136.,
        13.,
    ));
    f.save_for_article(
        dest.join("pointing_radiants.pdf"),
        "figures/pointing_radiants.pdf",
    )?;
    Ok(())
}
