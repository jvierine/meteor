use anyhow::Result;
use rustplotlib::*;
use serde_json::Value;
use std::path::Path;

fn values(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap_or(f64::NAN))
        .collect()
}
fn rgb(style: &LineStyle) -> [f64; 3] {
    [1, 3, 5].map(|i| u8::from_str_radix(&style.color[i..i + 2], 16).unwrap() as f64 / 255.)
}
pub fn render(input: &Value, dest: &Path) -> Result<()> {
    let x = values(&input["elevation"]);
    let valid: Vec<_> = input["valid_mask"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_bool().unwrap())
        .collect();
    let lo = (x.iter().copied().fold(f64::INFINITY, f64::min) / 10.).floor() * 10.;
    let hi = (x.iter().copied().fold(f64::NEG_INFINITY, f64::max) / 10.).ceil() * 10.;
    let mut f = ArticleLayout::new(179.324, 11.)?.figure(1., 146.)?;
    let range = match input["sigma_max"].as_f64() {
        Some(hi) => format!(
            r"${:.2}^\circ\leq\max(\sigma_\lambda,\sigma_\beta)<{hi:.2}^\circ\quad N={}$",
            input["sigma_min"].as_f64().unwrap_or(0.),
            input["valid"].as_u64().unwrap()
        ),
        None => format!(
            r"$\max(\sigma_\lambda,\sigma_\beta)\geq{:.2}^\circ\quad N={}$",
            input["sigma_min"].as_f64().unwrap_or(0.),
            input["valid"].as_u64().unwrap()
        ),
    };
    f.labels.push(Label::new(range, 89., 4.));
    for axis in 0..2 {
        let sigma = values(&input["sigma"][axis]);
        let good: Vec<_> = sigma
            .iter()
            .enumerate()
            .filter(|(i, s)| valid[*i] && s.is_finite() && **s > 0.)
            .map(|(_, s)| *s)
            .collect();
        let low = 10_f64.powf(
            good.iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
                .log10()
                .floor(),
        );
        let high = 10_f64.powf(good.iter().copied().fold(0., f64::max).log10().ceil());
        let label = if axis == 0 {
            r"$\sigma_{\lambda-\lambda_\odot}\;[{}^\circ]$"
        } else {
            r"$\sigma_\beta\;[{}^\circ]$"
        };
        let mut axes = Axes::new(
            [lo, hi],
            [low, high],
            r"$\mathrm{Radiant\ elevation}\;[{}^\circ]$",
            label,
        );
        axes.set_yscale(AxisScale::Log10)?;
        axes.xticks = (lo as i32..=hi as i32)
            .filter(|v| v % 20 == 0)
            .map(|v| v as f64)
            .collect();
        let mut p = Panel::new(Rect::new(21. + 86. * axis as f64, 15., 59., 40.), axes);
        let dots: Vec<_> = x
            .iter()
            .zip(&sigma)
            .enumerate()
            .filter(|(i, (_, s))| valid[*i] && s.is_finite() && **s > 0.)
            .map(|(_, (x, s))| [*x, *s])
            .collect();
        p.markers(
            &mut f,
            &dots,
            &MarkerStyle {
                shape: MarkerShape::Circle,
                size_pt: 1.5,
                color: [0.25; 3],
            },
        )?;
        let bins = input["series"][0]["axes"][axis]["bins"].as_array().unwrap();
        let points: Vec<_> = bins
            .iter()
            .map(|b| [b[0].as_f64().unwrap(), b[5].as_f64().unwrap()])
            .collect();
        p.push(Layer::Line(Line::new(points.clone(), "#111111")));
        p.markers(
            &mut f,
            &points,
            &MarkerStyle {
                shape: MarkerShape::Circle,
                size_pt: 3.,
                color: [0.07; 3],
            },
        )?;
        f.panels.push(p);

        let all: Vec<_> = input["series"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|s| {
                values(&s["axes"][axis]["angle"])
                    .into_iter()
                    .enumerate()
                    .filter(|(_, v)| v.is_finite())
                    .map(|(_, v)| v)
            })
            .collect();
        let ymin = all.iter().copied().fold(f64::INFINITY, f64::min).floor();
        let ymax = all.iter().copied().fold(f64::NEG_INFINITY, f64::max).ceil();
        let mut axes = Axes::new(
            [lo, hi],
            [ymin, ymax],
            r"$\mathrm{Radiant\ elevation}\;[{}^\circ]$",
            if axis == 0 {
                r"$\lambda-\lambda_\odot\;[{}^\circ]$"
            } else {
                r"$\beta\;[{}^\circ]$"
            },
        );
        axes.xticks = (lo as i32..=hi as i32)
            .filter(|v| v % 20 == 0)
            .map(|v| v as f64)
            .collect();
        let mut p = Panel::new(Rect::new(21. + 86. * axis as f64, 82., 59., 43.), axes);
        for c in 0..2 {
            let style = LineStyle::for_series(c);
            let row = &input["series"][c]["axes"][axis];
            let raw = values(&row["angle"]);
            let color = rgb(&style).map(|v| 0.2 + 0.8 * v);
            let dots: Vec<_> = x
                .iter()
                .zip(raw)
                .enumerate()
                .filter(|(i, _)| valid[*i])
                .map(|(_, (x, y))| [*x, y])
                .collect();
            p.markers(
                &mut f,
                &dots,
                &MarkerStyle {
                    shape: MarkerShape::Circle,
                    size_pt: 1.2,
                    color,
                },
            )?;
            let bins = row["bins"].as_array().unwrap();
            let points: Vec<_> = bins
                .iter()
                .map(|b| [b[0].as_f64().unwrap(), b[1].as_f64().unwrap()])
                .collect();
            let bounds: Vec<_> = bins
                .iter()
                .map(|b| [b[2].as_f64().unwrap(), b[3].as_f64().unwrap()])
                .collect();
            p.errorbars(&points, None, Some(&bounds), &style.color, 0.9, 2., 1.)?;
            p.markers(
                &mut f,
                &points,
                &MarkerStyle {
                    shape: if c == 0 {
                        MarkerShape::Circle
                    } else {
                        MarkerShape::Triangle
                    },
                    size_pt: 3.5,
                    color: rgb(&style),
                },
            )?;
            let pars = values(&row["fit"]);
            let xmin = x.iter().copied().fold(f64::INFINITY, f64::min);
            let xmax = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut line = style.line(
                (0..100)
                    .map(|k| {
                        let e = xmin + (xmax - xmin) * k as f64 / 99.;
                        let t = (e - 45.) / 10.;
                        [e, pars[0] + pars[1] * t + pars[2] * t * t]
                    })
                    .collect(),
            );
            line.width_pt = 1.;
            p.push(Layer::Line(line));
        }
        if axis == 0 {
            let mut legend = Legend::new(vec![
                LegendEntry::line("Original", LineStyle::for_series(0).color),
                LegendEntry::line("Recalibrated", LineStyle::for_series(1).color),
            ]);
            legend.position = LegendPosition::UpperLeft;
            legend.avoid_data = false;
            p.legend = Some(legend);
        }
        f.panels.push(p);
    }
    f.save_for_article(
        dest.join("geminid_radiant_elevation.pdf"),
        "geminid_radiant_elevation",
    )?;
    Ok(())
}
