//! Native physical-size figures for the ionospheric sensitivity experiment.
use super::{hourly, numbers, quantile};
use anyhow::Result;
use rustplotlib::*;
use serde_json::Value;
use std::path::Path;
const MODELS: [&str; 3] = ["iri", "aurora_110_1e12", "aurora_95_1e12"];
const LABELS: [&str; 3] = [
    r"$\mathrm{IRI}$",
    r"$\mathrm{Aurora}\;110\;\mathrm{km}$",
    r"$\mathrm{Aurora}\;95\;\mathrm{km}$",
];
fn curve(p: &mut Panel, points: Vec<[f64; 2]>, color: &str, dashed: bool) {
    let mut l = Line::new(points, color);
    l.width_pt = 1.1;
    if dashed {
        l.dash = Some("3 2".into());
    }
    p.push(Layer::Line(l));
}
pub fn render(spec: &Value, results: &Path, profiles: &Path, dest: &Path) -> Result<()> {
    let selected: Vec<_> = MODELS
        .iter()
        .map(|m| {
            spec["models"]
                .as_array()
                .unwrap()
                .iter()
                .find(|s| s["model"].as_str() == Some(m))
                .unwrap()
        })
        .collect();
    let mut f = ArticleLayout::new(179.324, 11.)?.figure(1., 102.)?;
    let h = hdf5::File::open(profiles)?;
    let altitude = h.dataset("altitude_m")?.read_raw::<f64>()?;
    let density = h.dataset("electron_density_m3")?.read_raw::<f64>()?;
    let nz = altitude.len();
    let nt = density.len() / nz;
    let median: Vec<_> = (0..nz)
        .map(|i| {
            quantile(
                &(0..nt).map(|t| density[t * nz + i]).collect::<Vec<_>>(),
                0.5,
            )
        })
        .collect();
    let mut a = Axes::new(
        [1e6, 2e12],
        [65., 140.],
        r"$N_e\;[\mathrm{m^{-3}}]$",
        r"$\mathrm{Altitude}\;[\mathrm{km}]$",
    );
    a.set_xscale(AxisScale::Log10)?;
    a.xticks = vec![1e6, 1e8, 1e10, 1e12];
    a.xticklabels = Some(vec![
        r"$10^6$".into(),
        r"$10^8$".into(),
        r"$10^{10}$".into(),
        r"$10^{12}$".into(),
    ]);
    a.yticks = vec![70., 90., 110., 130.];
    let mut p = Panel::new(Rect::new(19., 35., 61., 44.), a);
    for (i, (peak, center)) in [(0., 110000.), (1e12, 110000.), (1e12, 95000.)]
        .iter()
        .enumerate()
    {
        let points = altitude
            .iter()
            .zip(&median)
            .filter(|(h, _)| **h >= if i == 0 { 80000. } else { 65000. } && **h <= 140000.)
            .map(|(h, n)| {
                [
                    (n + peak * (-0.5 * ((h - center) / 8000.).powi(2)).exp()).max(1e6),
                    h / 1000.,
                ]
            })
            .collect();
        curve(&mut p, points, &LineStyle::for_series(i).color, false);
    }
    let mut legend = Legend::new(
        (0..3)
            .map(|i| LegendEntry::line(LABELS[i], LineStyle::for_series(i).color))
            .collect(),
    );
    legend.position = LegendPosition::OutsideAboveCenter;
    p.legend = Some(legend);
    f.panels.push(p);
    let all: Vec<_> =
        selected
            .iter()
            .flat_map(|s| {
                s["hourly_beta_bias"].as_array().unwrap().iter().map(|b| {
                    b[1].as_f64().unwrap() - s["beta_bias_quantiles_deg"][1].as_f64().unwrap()
                })
            })
            .collect();
    let lo = all.iter().copied().fold(0., f64::min);
    let hi = all.iter().copied().fold(0., f64::max);
    let pad = ((hi - lo) * 0.15).max(0.002);
    let mut a = Axes::new(
        [0., 24.],
        [lo - pad, hi + pad],
        r"$\mathrm{Local\ mean\ solar\ time}\;[\mathrm h]$",
        r"$\Delta\beta_{\rm bias}\;[{}^\circ]$",
    );
    a.xticks = vec![0., 6., 12., 18., 24.];
    let mut p = Panel::new(Rect::new(112., 35., 55., 44.), a);
    for (i, s) in selected.iter().enumerate() {
        let center = s["beta_bias_quantiles_deg"][1].as_f64().unwrap();
        let points = s["hourly_beta_bias"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| [b[0].as_f64().unwrap(), b[1].as_f64().unwrap() - center])
            .collect();
        curve(&mut p, points, &LineStyle::for_series(i).color, i == 0);
    }
    f.panels.push(p);
    f.save_for_article(
        dest.join("refraction_profiles.pdf"),
        "figures/refraction_profiles.pdf",
    )?;
    let h = hdf5::File::open(results)?;
    let epoch = h.dataset("epoch_utc_unix")?.read_raw::<f64>()?;
    let hour: Vec<_> = epoch
        .iter()
        .map(|t| (t / 3600. + 16.04139069818655 / 15.).rem_euclid(24.))
        .collect();
    let mut f = ArticleLayout::new(179.324, 11.)?.figure(1., 106.)?;
    for axis in 0..2 {
        let mut cases = vec![&spec["reference_axes"][axis]];
        cases.extend(selected.iter().map(|s| &s["axes"][axis]));
        let bins: Vec<_> = cases
            .iter()
            .map(|s| {
                let raw = numbers(&s["raw"]);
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
        let mut p = Panel::new(Rect::new(18. + axis as f64 * 91., 41., 59., 41.), a);
        for (i, b) in bins.iter().enumerate() {
            let span = b.iter().map(|b| b[1]).fold(f64::NEG_INFINITY, f64::max)
                - b.iter().map(|b| b[1]).fold(f64::INFINITY, f64::min);
            println!(
                "axis {axis}, {} hourly-median span {span:.6} deg",
                if i == 0 { "measured" } else { MODELS[i - 1] }
            );
            let color = if i == 0 {
                "#222222".to_string()
            } else {
                LineStyle::for_series(i - 1).color
            };
            let points: Vec<_> = b.iter().map(|b| [b[0], b[1]]).collect();
            if i == 0 {
                let errors: Vec<_> = b.iter().map(|b| [b[2], b[3]]).collect();
                p.errorbars(&points, None, Some(&errors), &color, 0.55, 1.5, 0.7)?;
            }
            curve(&mut p, points, &color, i == 0);
        }
        if axis == 0 {
            let mut entries = vec![LegendEntry::line(r"$\mathrm{Measured}$", "#222222")];
            entries.extend(
                (0..3).map(|i| LegendEntry::line(LABELS[i], LineStyle::for_series(i).color)),
            );
            let mut legend = Legend::new(entries);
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
        dest.join("refraction_radiants.pdf"),
        "figures/refraction_radiants.pdf",
    )?;
    for s in &selected {
        let v: Vec<_> = s["hourly_beta_bias"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b[1].as_f64().unwrap())
            .collect();
        println!(
            "{} beta-bias hourly span {:.6} deg",
            s["model"].as_str().unwrap(),
            v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                - v.iter().copied().fold(f64::INFINITY, f64::min)
        );
    }
    Ok(())
}
