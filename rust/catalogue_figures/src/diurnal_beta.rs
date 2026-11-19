//! Actual beta versus local mean solar time for a fixed meteor sample.
use anyhow::Result;
use rustplotlib::*;
use serde_json::Value;
use std::path::Path;
pub fn render(spec: &Value, dest: &Path) -> Result<()> {
    let gmn = spec["gmn_beta_deg"].as_f64().unwrap();
    let cases = spec["cases"].as_array().unwrap();
    let low = cases
        .iter()
        .flat_map(|c| c["bins"].as_array().unwrap())
        .map(|b| b[2].as_f64().unwrap())
        .fold(gmn, f64::min);
    let high = cases
        .iter()
        .flat_map(|c| c["bins"].as_array().unwrap())
        .map(|b| b[3].as_f64().unwrap())
        .fold(gmn, f64::max);
    let pad = (high - low) * 0.1;
    let mut f = ArticleLayout::new(179.324, 11.)?.figure(0.75, 112.)?;
    f.labels.push(Label::new(
        format!(
            r"$2022\quad N={}\quad E={:+.2}^\circ,\ N={:+.2}^\circ$",
            spec["events"].as_u64().unwrap(),
            spec["offset_deg"][0].as_f64().unwrap(),
            spec["offset_deg"][1].as_f64().unwrap()
        ),
        67.,
        6.,
    ));
    let mut a = Axes::new(
        [0., 24.],
        [low - pad, high + pad],
        r"$\mathrm{Local\ mean\ solar\ time}\;[\mathrm h]$",
        r"$\beta\;[{}^\circ]$",
    );
    a.xticks = vec![0., 6., 12., 18., 24.];
    let mut p = Panel::new(Rect::new(20., 36., 104., 50.), a);
    let mut reference = Line::new(vec![[0., gmn], [24., gmn]], "#222222");
    reference.dash = Some("4 3".into());
    reference.width_pt = 0.8;
    p.push(Layer::Line(reference));
    let mut entries = Vec::new();
    for (c, row) in cases.iter().enumerate() {
        let style = LineStyle::for_series(c);
        let rgb = [1, 3, 5]
            .map(|i| u8::from_str_radix(&style.color[i..i + 2], 16).unwrap() as f64 / 255.);
        let bins = row["bins"].as_array().unwrap();
        let points: Vec<_> = bins
            .iter()
            .map(|b| [b[0].as_f64().unwrap(), b[1].as_f64().unwrap()])
            .collect();
        let bounds: Vec<_> = bins
            .iter()
            .map(|b| [b[2].as_f64().unwrap(), b[3].as_f64().unwrap()])
            .collect();
        p.errorbars(&points, None, Some(&bounds), &style.color, 0.8, 2., 1.)?;
        let mut line = Vec::new();
        for point in &points {
            if line
                .last()
                .is_some_and(|p: &[f64; 2]| point[0] - p[0] > 1.5)
            {
                line.push([f64::NAN; 2]);
            }
            line.push(*point);
        }
        let mut l = style.line(line);
        l.width_pt = 1.3;
        p.push(Layer::Line(l));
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
                color: rgb,
            },
        )?;
        entries.push(LegendEntry::line(
            row["label"].as_str().unwrap(),
            style.color,
        ));
    }
    entries.push(LegendEntry::line(
        format!(r"$\mathrm{{GMN}}:\ \beta={gmn:.2}^\circ$"),
        "#222222",
    ));
    let mut legend = Legend::new(entries);
    legend.position = LegendPosition::OutsideAboveCenter;
    p.legend = Some(legend);
    f.panels.push(p);
    f.save_for_article(
        dest.join("geminid_2022_diurnal_beta.pdf"),
        "figures/geminid_2022_diurnal_beta.pdf",
    )?;
    Ok(())
}
